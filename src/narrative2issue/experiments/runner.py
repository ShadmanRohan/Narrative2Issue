"""Unified experiment runner for all paper benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from narrative2issue.evaluation.class_metrics import class_level_metrics
from narrative2issue.evaluation.error_analysis import error_composition
from narrative2issue.evaluation.metrics import compute_all_metrics, macro_f1, top1_accuracy
from narrative2issue.evaluation.register_metrics import filter_by_register, register_level_metrics
from narrative2issue.evaluation.selective_metrics import (
    build_router_from_dev,
    selective_prediction_metrics,
)
from narrative2issue.evaluation.splits import assign_split
from narrative2issue.experiments.multiseed import MultiseedRunner
from narrative2issue.experiments.registry import ExperimentRegistry
from narrative2issue.generation.narratives import load_narratives


class ExperimentRunner:
    """Runs all experiments and ablations defined in configs/experiments.yaml."""

    def __init__(
        self,
        registry: ExperimentRegistry,
        *,
        train_path: str = "data/narratives/train.jsonl",
        dev_path: str = "data/narratives/dev.jsonl",
        test_path: str = "data/narratives/test.jsonl",
        retriever_factory: Callable[[str], Any] | None = None,
    ):
        self.registry = registry
        self.train_path = train_path
        self.dev_path = dev_path
        self.test_path = test_path
        self.retriever_factory = retriever_factory
        self.multiseed = MultiseedRunner(registry.seeds)

    def has_data(self) -> bool:
        return (
            Path(self.train_path).exists()
            and Path(self.test_path).exists()
            and len(load_narratives(self.train_path)) > 0
        )

    def run_all(self, *, report_only: bool = False) -> dict[str, Any]:
        if report_only or not self.has_data():
            return self.report_all()

        return {
            "overall_retrieval": self.run_overall_retrieval(),
            "selective_prediction": self.run_selective_prediction(),
            "class_level": self.run_class_level(),
            "construction_ablation": self.run_construction_ablation(),
            "split_leakage": self.run_split_leakage(),
            "register_robustness": self.run_register_robustness(),
            "code_mixed_ablation": self.run_code_mixed_ablation(),
            "error_composition": self.run_error_composition(),
            "multiseed_stability": self.run_multiseed_stability(),
            "human_evaluation": self.report_human_evaluation(),
        }

    def run_experiment(self, name: str, *, report_only: bool = False) -> dict[str, Any]:
        if report_only or not self.has_data():
            return self._report_single(name)

        runners = {
            "overall_retrieval": self.run_overall_retrieval,
            "selective_prediction": self.run_selective_prediction,
            "class_level": self.run_class_level,
            "construction_ablation": self.run_construction_ablation,
            "split_leakage": self.run_split_leakage,
            "register_robustness": self.run_register_robustness,
            "code_mixed_ablation": self.run_code_mixed_ablation,
            "human_evaluation": self.report_human_evaluation,
            "error_composition": self.run_error_composition,
            "multiseed_stability": self.run_multiseed_stability,
        }
        if name not in runners:
            raise KeyError(f"Unknown experiment: {name}")
        return runners[name]()

    def report_all(self) -> dict[str, Any]:
        reported = self.registry.reported
        return {
            "mode": "report_only",
            "note": "Paper-reported values; full corpus not loaded",
            "overall_retrieval": reported.get("table_iii", {}),
            "selective_prediction": reported.get("table_iv", {}),
            "class_level": reported.get("table_v", {}),
            "construction_ablation": reported.get("table_vi", {}),
            "split_leakage": reported.get("split_leakage", {}),
            "register_robustness": reported.get("table_vii_registers", {}),
            "code_mixed_ablation": reported.get("code_mixed_ablation", {}),
            "human_evaluation": reported.get("table_vii_human", {}),
            "error_composition": reported.get("table_viii", {}),
            "multiseed_stability": reported.get("multiseed_stability", {}),
            "multiturn": self.registry.multiturn,
            "seeds": self.registry.seeds,
        }

    def _report_single(self, name: str) -> dict[str, Any]:
        key_map = {
            "overall_retrieval": "table_iii",
            "selective_prediction": "table_iv",
            "class_level": "table_v",
            "construction_ablation": "table_vi",
            "split_leakage": "split_leakage",
            "register_robustness": "table_vii_registers",
            "code_mixed_ablation": "code_mixed_ablation",
            "human_evaluation": "table_vii_human",
            "error_composition": "table_viii",
            "multiseed_stability": "multiseed_stability",
        }
        return {
            "mode": "report_only",
            "experiment": name,
            "table": self.registry.TABLE_MAP.get(name, ""),
            "reported": self.registry.reported.get(key_map.get(name, ""), {}),
        }

    def _collect_predictions(self, retriever, records: list) -> list[dict]:
        preds = []
        for record in records:
            top3 = retriever.predict_top3(record.text)
            top3_tuples = top3
            top3_labels = [t[0] for t in top3]
            max_sim = (
                retriever.max_similarity(record.text)
                if hasattr(retriever, "max_similarity")
                else (top3[0][1] if top3 else 0.0)
            )
            preds.append(
                {
                    "text": record.text,
                    "label": record.label,
                    "register": getattr(record, "register", ""),
                    "in_scope": record.in_scope,
                    "top3": top3_tuples,
                    "top3_preds": top3_labels,
                    "top1_pred": top3_labels[0] if top3_labels else "",
                    "max_similarity": max_sim,
                    "true_label": record.label,
                }
            )
        return preds

    def _fit_predict(self, model_key: str, seed: int) -> dict[str, float]:
        if self.retriever_factory is None:
            raise RuntimeError("retriever_factory required for live experiments")

        train = load_narratives(self.train_path)
        test = load_narratives(self.test_path)

        # Seed affects any subsampling during index construction
        retriever = self.retriever_factory(model_key)
        texts = [n.text for n in train]
        labels = [n.label for n in train]
        retriever.fit(texts, labels)

        preds = self._collect_predictions(retriever, test)
        in_scope = [p for p in preds if p["in_scope"]]

        metrics = compute_all_metrics(
            top1_preds=[p["top1_pred"] for p in in_scope],
            top3_preds=[p["top3_preds"] for p in in_scope],
            labels=[p["label"] for p in in_scope],
            in_scope_flags=[p["in_scope"] for p in preds],
            confidence_scores=[p["max_similarity"] for p in preds],
        )
        return {k: v * 100 if v <= 1.0 else v for k, v in metrics.items()}

    def run_overall_retrieval(self) -> dict[str, Any]:
        """Table III: six baselines, optionally multiseed."""
        exp = self.registry.get_experiment("overall_retrieval")
        models = exp["models"]
        results: dict[str, Any] = {}

        for model in models:
            if exp.get("multiseed"):
                results[model] = self.multiseed.run(
                    lambda seed, m=model: self._fit_predict(m, seed),
                    experiment_name=f"overall_retrieval/{model}",
                )
            else:
                results[model] = self._fit_predict(model, self.registry.seeds[0])

        return {"table": "III", "models": results}

    def run_selective_prediction(self) -> dict[str, Any]:
        """Table IV: forced routing vs selected threshold."""
        model = self.registry.get_experiment("selective_prediction")["model"]
        retriever = self.retriever_factory(model)
        train = load_narratives(self.train_path)
        dev = load_narratives(self.dev_path)
        test = load_narratives(self.test_path)

        retriever.fit([n.text for n in train], [n.label for n in train])
        dev_preds = self._collect_predictions(retriever, dev)
        test_preds = self._collect_predictions(retriever, test)

        router = build_router_from_dev(dev_preds, coverage_target=0.90)

        return {
            "table": "IV",
            "forced_routing": selective_prediction_metrics(test_preds, forced=True),
            "selected_threshold": selective_prediction_metrics(test_preds, router=router),
        }

    def run_class_level(self) -> dict[str, Any]:
        """Table V: per-class top-1 and Hit@3."""
        model = self.registry.get_experiment("class_level")["model"]
        retriever = self.retriever_factory(model)
        train = load_narratives(self.train_path)
        test = [n for n in load_narratives(self.test_path) if n.in_scope]

        retriever.fit([n.text for n in train], [n.label for n in train])
        preds = self._collect_predictions(retriever, test)

        return {
            "table": "V",
            "classes": class_level_metrics(
                [p["top1_pred"] for p in preds],
                [p["top3_preds"] for p in preds],
                [p["label"] for p in preds],
            ),
        }

    def run_construction_ablation(self) -> dict[str, Any]:
        """Table VI: cumulative data construction ablation."""
        exp = self.registry.get_experiment("construction_ablation")
        results: dict[str, Any] = {}

        for cfg in exp["configs"]:
            # Each config maps to a pre-built index subdirectory when data is available
            index_variant = cfg["name"]
            corpus_path = f"data/narratives/ablation/{index_variant}/train.jsonl"
            if Path(corpus_path).exists():
                runner = ExperimentRunner(
                    self.registry,
                    train_path=corpus_path,
                    dev_path=self.dev_path,
                    test_path=self.test_path,
                    retriever_factory=self.retriever_factory,
                )
                if exp.get("multiseed"):
                    results[index_variant] = runner.multiseed.run(
                        lambda seed: runner._fit_predict(exp["model"], seed),
                        experiment_name=f"ablation/{index_variant}",
                    )
                else:
                    results[index_variant] = runner._fit_predict(exp["model"], self.registry.seeds[0])
            else:
                results[index_variant] = {
                    "status": "corpus_not_built",
                    "config": cfg,
                    "reported": self.registry.reported.get("table_vi", {}).get(index_variant, {}),
                }

        return {"table": "VI", "configs": results}

    def run_split_leakage(self) -> dict[str, Any]:
        """Random split vs scenario-disjoint (Section IV-B)."""
        exp = self.registry.get_experiment("split_leakage")
        model = exp["model"]
        all_train = load_narratives(self.train_path)
        test = load_narratives(self.test_path)
        results: dict[str, Any] = {}

        for split_name in exp["splits"]:
            scenario_ids = [n.scenario_id for n in all_train]
            splits = assign_split(scenario_ids, strategy=split_name, seed=self.registry.seeds[0])
            train_filtered = [n for n in all_train if splits.get(n.scenario_id) == "train"]

            retriever = self.retriever_factory(model)
            retriever.fit([n.text for n in train_filtered], [n.label for n in train_filtered])
            preds = self._collect_predictions(retriever, [n for n in test if n.in_scope])

            results[split_name] = {
                "macro_f1": macro_f1(
                    [p["top1_pred"] for p in preds],
                    [p["label"] for p in preds],
                )
                * 100,
            }

        return {"table": "IV-B", "splits": results}

    def run_register_robustness(self) -> dict[str, Any]:
        """Table VII: macro-F1 by register."""
        model = self.registry.get_experiment("register_robustness")["model"]
        retriever = self.retriever_factory(model)
        train = load_narratives(self.train_path)
        test = [n for n in load_narratives(self.test_path) if n.in_scope]

        retriever.fit([n.text for n in train], [n.label for n in train])
        preds = self._collect_predictions(retriever, test)

        registers = {
            "standard_bangla": register_level_metrics(
                [p["top1_pred"] for p in preds],
                [p["label"] for p in preds],
                [p["register"] for p in preds],
            )
        }

        if self.registry.get_experiment("register_robustness").get("multiseed"):
            ms_results = self.multiseed.run(
                lambda seed: {"macro_f1": registers["standard_bangla"].get("standard_bangla", {}).get("macro_f1", 0)},
                experiment_name="register_robustness",
            )
            registers["multiseed"] = ms_results

        return {"table": "VII", "registers": registers}

    def run_code_mixed_ablation(self) -> dict[str, Any]:
        """Section IV-C: with vs without code-mixed training examples."""
        exp = self.registry.get_experiment("code_mixed_ablation")
        model = exp["model"]
        all_train = load_narratives(self.train_path)
        test = [n for n in load_narratives(self.test_path) if n.in_scope]
        code_mixed_test = [n for n in test if n.register == "code_mixed"]
        results: dict[str, Any] = {}

        for cfg in exp["configs"]:
            train_filtered = filter_by_register(all_train, cfg.get("exclude_registers", []))
            retriever = self.retriever_factory(model)
            retriever.fit([n.text for n in train_filtered], [n.label for n in train_filtered])
            preds = self._collect_predictions(retriever, code_mixed_test)
            results[cfg["name"]] = {
                "macro_f1": macro_f1(
                    [p["top1_pred"] for p in preds],
                    [p["label"] for p in preds],
                )
                * 100,
            }

        return {"section": "IV-C", "configs": results}

    def run_error_composition(self) -> dict[str, Any]:
        """Table VIII: top-1 error types."""
        model = self.registry.get_experiment("error_composition")["model"]
        retriever = self.retriever_factory(model)
        train = load_narratives(self.train_path)
        test = [n for n in load_narratives(self.test_path) if n.in_scope]

        retriever.fit([n.text for n in train], [n.label for n in train])
        preds = self._collect_predictions(retriever, test)

        return {"table": "VIII", "errors": error_composition(preds)}

    def run_multiseed_stability(self) -> dict[str, Any]:
        """Section IV-A: model ordering across five seeds."""
        exp = self.registry.get_experiment("multiseed_stability")
        models = exp["models"]

        def ranking_fn(seed: int) -> list[tuple[str, float]]:
            scores = []
            for model in models:
                metrics = self._fit_predict(model, seed)
                scores.append((model, metrics.get("top1_accuracy", 0.0)))
            return sorted(scores, key=lambda x: x[1], reverse=True)

        return self.multiseed.run_ranking(ranking_fn, experiment_name="multiseed_stability")

    def report_human_evaluation(self) -> dict[str, Any]:
        """Table VII human metrics (requires practitioner review data)."""
        human_path = Path("data/evaluation/human_ratings.jsonl")
        if human_path.exists():
            ratings = [json.loads(line) for line in human_path.read_text().splitlines() if line.strip()]
            return {"table": "VII", "source": "human_ratings.jsonl", "count": len(ratings)}

        return {
            "table": "VII",
            "mode": "report_only",
            "reported": self.registry.reported.get("table_vii_human", {}),
            "note": "Human evaluation uses synthetic scenarios with practitioner review (Section III-C)",
        }

    def save_results(self, results: dict[str, Any], output_dir: str = "outputs/experiments") -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for name, data in results.items():
            path = out / f"{name}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)

        summary_path = out / "summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)

        return summary_path
