"""Disk cache for LLM generation responses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ResponseCache:
    """File-per-entry SHA-256 JSON cache."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        mode: str,
        model: str,
        prompt_version: str,
        question: str,
        chunk_ids: list[str],
        max_tokens: int,
    ) -> str:
        payload = json.dumps(
            {
                "mode": mode,
                "model": model,
                "prompt_version": prompt_version,
                "question": question.strip(),
                "chunk_ids": list(chunk_ids),
                "max_tokens": max_tokens,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._entry_path(key)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    def count_entries(self) -> int:
        if not self.cache_dir.exists():
            return 0
        return sum(1 for _ in self.cache_dir.glob("*.json"))
