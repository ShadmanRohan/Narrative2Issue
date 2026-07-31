"""Legal source unit representation and loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class SourceUnit:
    """A segmented unit from the legal corpus (542 total, Section III-A)."""

    id: str
    document_id: str
    title: str
    chapter: str
    section_or_rule: str
    effective_date: str
    text: str
    url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def load_source_units(path: str | Path) -> list[SourceUnit]:
    path = Path(path)
    if not path.exists():
        return []

    units: list[SourceUnit] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            units.append(SourceUnit(**record))
    return units


def save_source_units(units: list[SourceUnit], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for unit in units:
            f.write(json.dumps(unit.to_dict(), ensure_ascii=False) + "\n")


def segment_documents(
    raw_dir: str | Path,
    output_path: str | Path,
    manifest: dict,
) -> list[SourceUnit]:
    """Segment downloaded legal documents into source units."""
    from narrative2issue.corpus.segmentation import segment_text

    raw_dir = Path(raw_dir)
    all_units: list[SourceUnit] = []
    unit_counter = 0

    for doc in manifest.get("documents", []):
        doc_path = raw_dir / doc["filename"]
        if not doc_path.exists():
            continue

        text = doc_path.read_text(encoding="utf-8")
        segments = segment_text(text, doc["document_id"])

        for seg in segments:
            unit_counter += 1
            all_units.append(
                SourceUnit(
                    id=f"SU-{unit_counter:04d}",
                    document_id=doc["document_id"],
                    title=seg.get("title", doc.get("title", "")),
                    chapter=seg.get("chapter", ""),
                    section_or_rule=seg.get("section_or_rule", ""),
                    effective_date=doc.get("effective_date", ""),
                    text=seg["text"],
                    url=doc.get("url", ""),
                )
            )

    save_source_units(all_units, output_path)
    return all_units
