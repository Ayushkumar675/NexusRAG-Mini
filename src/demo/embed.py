"""Dense (FastEmbed local or NVIDIA NIM) and Sparse (FastEmbed BM25) embedders."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable, Protocol

from fastembed import SparseTextEmbedding, TextEmbedding
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

from demo.config import Settings, get_settings


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    model: str
    api_key: str

    def embed(self, texts: Iterable[str], batch_size: int = 32) -> list[list[float]]: ...
    def query_embed(self, query: str) -> list[float]: ...
    def probe_dimension(self) -> int: ...


def _extract_api_detail(exc: APIStatusError) -> str:
    try:
        data = exc.response.json()
        if isinstance(data, dict) and data.get("detail"):
            return f"HTTP {exc.status_code}: {data['detail']}"
    except Exception:
        pass
    return str(exc)


class LocalDenseEmbedder:
    """FastEmbed CPU dense embedder (e.g. BAAI/bge-small-en-v1.5) cached under .cache/fastembed."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.dense_model
        self.api_key = "local"
        cache_dir = str(settings.resolve_path(settings.fastembed_cache_path))
        os.makedirs(cache_dir, exist_ok=True)
        os.environ.setdefault("FASTEMBED_CACHE_PATH", cache_dir)
        self._model = TextEmbedding(model_name=self.model, cache_dir=cache_dir)
        self._dim: int | None = None

    def embed(self, texts: Iterable[str], batch_size: int = 64) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        vecs = [vec.tolist() for vec in self._model.embed(items, batch_size=batch_size)]
        if vecs and self._dim is None:
            self._dim = len(vecs[0])
        return vecs

    def query_embed(self, query: str) -> list[float]:
        vec = next(iter(self._model.query_embed(query))).tolist()
        if self._dim is None:
            self._dim = len(vec)
        return vec

    def probe_dimension(self) -> int:
        if self._dim is None:
            self._dim = len(self.query_embed("dimension probe"))
        return self._dim


class NimDenseEmbedder:
    """Calls NVIDIA NIM OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.dense_model
        self.base_url = settings.nim_base_url
        self.api_key = settings.nvidia_api_key.strip()
        self._dim: int | None = None
        self._client: OpenAI | None = None

    def _require_client(self) -> OpenAI:
        if not self.api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY is not set in .env. Add your NVIDIA NIM API key to generate dense embeddings."
            )
        if self._client is None:
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=60.0,
            )
        return self._client

    def _call_embeddings(self, texts: list[str], input_type: str) -> list[list[float]]:
        client = self._require_client()
        max_attempts = 5
        delay = 1.5
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = client.embeddings.create(
                    model=self.model,
                    input=texts,
                    encoding_format="float",
                    extra_body={"input_type": input_type, "truncate": "END"},
                )
                vectors = [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]
                if vectors and self._dim is None:
                    self._dim = len(vectors[0])
                return vectors
            except (RateLimitError, APIConnectionError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code in (429, 500, 502, 503, 504):
                    last_exc = exc
                else:
                    raise RuntimeError(f"NIM '{self.model}' {_extract_api_detail(exc)}") from exc
            if attempt < max_attempts - 1:
                time.sleep(delay)
                delay = min(delay * 2.0, 20.0)
        raise RuntimeError(f"NVIDIA NIM embedding request failed after {max_attempts} attempts: {last_exc}")

    def embed(self, texts: Iterable[str], batch_size: int = 32) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        out: list[list[float]] = []
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            out.extend(self._call_embeddings(batch, input_type="passage"))
        return out

    def query_embed(self, query: str) -> list[float]:
        vecs = self._call_embeddings([query], input_type="query")
        return vecs[0]

    def probe_dimension(self) -> int:
        if self._dim is None:
            vec = self.query_embed("dimension probe")
            self._dim = len(vec)
        return self._dim


class LocalSparseEmbedder:
    """FastEmbed Qdrant/bm25 sparse embedder cached under project .cache/fastembed."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.sparse_model
        cache_dir = str(settings.resolve_path(settings.fastembed_cache_path))
        os.makedirs(cache_dir, exist_ok=True)
        os.environ.setdefault("FASTEMBED_CACHE_PATH", cache_dir)
        self._model = SparseTextEmbedding(model_name=self.model_name, cache_dir=cache_dir)

    def embed(self, texts: Iterable[str], batch_size: int = 128) -> list[SparseVec]:
        items = list(texts)
        if not items:
            return []
        results: list[SparseVec] = []
        for sp in self._model.embed(items, batch_size=batch_size):
            results.append(SparseVec(indices=sp.indices.tolist(), values=sp.values.tolist()))
        return results

    def query_embed(self, query: str) -> SparseVec:
        sp = next(iter(self._model.query_embed(query)))
        return SparseVec(indices=sp.indices.tolist(), values=sp.values.tolist())


@dataclass
class EmbedderBundle:
    dense: DenseEmbedder
    sparse: LocalSparseEmbedder
    dense_dim: int | None = None

    def warm_up(self) -> int | None:
        self.sparse.query_embed("warm up")
        if self.dense.api_key:
            self.dense_dim = self.dense.probe_dimension()
        return self.dense_dim


_bundle: EmbedderBundle | None = None


def get_embedders(settings: Settings | None = None) -> EmbedderBundle:
    global _bundle
    if _bundle is None:
        cfg = settings or get_settings()
        dense: DenseEmbedder = (
            LocalDenseEmbedder(cfg) if cfg.embed_provider == "fastembed" else NimDenseEmbedder(cfg)
        )
        _bundle = EmbedderBundle(
            dense=dense,
            sparse=LocalSparseEmbedder(cfg),
        )
    return _bundle
