"""OpenAI API wrapper for taxonomy generation, narratives, verification, and embeddings."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI


class OpenAIClient:
    """Client for GPT-4.1 mini, GPT-5 mini, and text-embedding-3-large."""

    def __init__(
        self,
        api_key: str | None = None,
        taxonomy_model: str | None = None,
        test_generator_model: str | None = None,
        embedding_model: str | None = None,
        cache_dir: str | Path | None = None,
    ):
        self.client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])
        self.taxonomy_model = taxonomy_model or os.getenv(
            "OPENAI_TAXONOMY_MODEL", "gpt-4.1-mini-2025-04-14"
        )
        self.test_generator_model = test_generator_model or os.getenv(
            "OPENAI_TEST_GENERATOR_MODEL", "gpt-5-mini-2025-08-07"
        )
        self.embedding_model = embedding_model or os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"
        )
        self.cache_dir = Path(cache_dir) if cache_dir else Path("data/cache/openai_embeddings")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def prompt_hash(messages: list[dict[str, str]]) -> str:
        payload = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        response_format: dict | None = None,
    ) -> tuple[str, dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format:
            kwargs["response_format"] = response_format

        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        provenance = {
            "model_snapshot": model,
            "prompt_hash": self.prompt_hash(messages),
            "temperature": temperature,
        }
        return content, provenance

    def propose_taxonomy(
        self,
        source_units: str,
        system_prompt: str,
        user_template: str,
        temperature: float = 0.2,
    ) -> tuple[str, dict[str, Any]]:
        """Three independent runs use GPT-4.1 mini (Section III-A)."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_template.format(source_units=source_units)},
        ]
        return self.chat_completion(
            messages, model=self.taxonomy_model, temperature=temperature
        )

    def critique_taxonomy(
        self,
        proposals: str,
        system_prompt: str,
        temperature: float = 0.2,
    ) -> tuple[str, dict[str, Any]]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": proposals},
        ]
        return self.chat_completion(
            messages, model=self.taxonomy_model, temperature=temperature
        )

    def generate_narrative(
        self,
        prompt: str,
        *,
        partition: str = "train",
        temperature: float = 0.7,
    ) -> tuple[str, dict[str, Any]]:
        """Training uses GPT-4.1 mini; test uses GPT-5 mini (Section III-B)."""
        model = (
            self.test_generator_model if partition == "test" else self.taxonomy_model
        )
        messages = [{"role": "user", "content": prompt}]
        return self.chat_completion(messages, model=model, temperature=temperature)

    def verify_narrative(
        self,
        narrative: str,
        label: str,
        source_units: list[str],
        system_prompt: str,
        temperature: float = 0.0,
    ) -> tuple[str, dict[str, Any]]:
        user_content = json.dumps(
            {"narrative": narrative, "label": label, "source_units": source_units},
            ensure_ascii=False,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        return self.chat_completion(
            messages, model=self.taxonomy_model, temperature=temperature
        )

    def _embedding_cache_key(self, texts: list[str]) -> str:
        payload = json.dumps([self.embedding_model, texts], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def embed(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """text-embedding-3-large with disk caching (Section III-D)."""
        cache_key = self._embedding_cache_key(texts)
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            with open(cache_file, encoding="utf-8") as f:
                return json.load(f)

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch,
            )
            all_embeddings.extend(item.embedding for item in response.data)

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(all_embeddings, f)

        return all_embeddings


def get_openai_client(**kwargs: Any) -> OpenAIClient:
    return OpenAIClient(**kwargs)
