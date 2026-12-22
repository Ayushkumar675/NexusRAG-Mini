"""Application configuration loaded from environment and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _empty_to_none(value: object) -> object:
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant
    qdrant_mode: Literal["server", "local"] = "server"
    qdrant_url: str = "http://127.0.0.1:16333"
    demo_qdrant_http_port: int = 16333
    demo_qdrant_grpc_port: int = 16334
    qdrant_local_path: str = "./data/qdrant_local"
    collection: str = "nexusdemo_chunks"

    # Models (FastEmbed local or NVIDIA NIM for dense; FastEmbed BM25 for sparse; NVIDIA NIM for LLM)
    embed_provider: Literal["nim", "fastembed"] = "fastembed"
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_api_key: str = ""
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    fastembed_cache_path: str = "./.cache/fastembed"

    # Retrieval defaults (fixed before benchmark)
    rrf_k: int = 60
    candidate_depth: int = 20
    top_k: int = 5
    fusion_check: bool = False

    # Generation
    llm_mode: Literal["nim", "extractive", "off"] = "nim"
    generator_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    max_output_tokens: int = 500
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None
    cache_dir: str = "./data/cache"

    # Server
    api_host: str = "127.0.0.1"
    api_port: int = 18000

    @field_validator("price_input_per_mtok", "price_output_per_mtok", mode="before")
    @classmethod
    def _parse_optional_float(cls, v: object) -> object:
        return _empty_to_none(v)

    @field_validator("llm_mode", mode="before")
    @classmethod
    def _normalize_llm_mode(cls, v: object) -> object:
        if isinstance(v, str):
            low = v.strip().lower()
            if low == "claude":
                return "nim"
            return low
        return v

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def manifest_path(self) -> Path:
        return PROJECT_ROOT / "data" / "manifest.jsonl"

    @property
    def chunks_path(self) -> Path:
        return PROJECT_ROOT / "data" / "chunks.jsonl"

    @property
    def ingest_report_path(self) -> Path:
        return PROJECT_ROOT / "data" / "ingest_report.md"

    @property
    def eval_questions_path(self) -> Path:
        return PROJECT_ROOT / "data" / "eval" / "questions.jsonl"

    @property
    def presets_path(self) -> Path:
        return PROJECT_ROOT / "data" / "eval" / "presets.json"

    @property
    def results_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "results"

    @property
    def static_dir(self) -> Path:
        return PROJECT_ROOT / "static"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
