"""Retrieval pipelines for Baseline A (Dense-only) and Baseline B (Hybrid RRF)."""

from __future__ import annotations

import logging
import time
from typing import Any

from qdrant_client import QdrantClient

from demo.config import Settings
from demo.embed import EmbedderBundle
from demo.fusion import FusedItem, reciprocal_rank_fusion
from demo.store import build_filter, query_dense, query_server_rrf, query_sparse

logger = logging.getLogger(__name__)


def _make_snippet(text: str, max_chars: int = 360) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1].rstrip() + "…"


def _hit_to_evidence(hit: dict[str, Any], rank: int, score: float) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": hit["chunk_id"],
        "doc_id": hit["doc_id"],
        "title": hit.get("title", hit["doc_id"]),
        "issuing_body": hit.get("issuing_body", ""),
        "year": hit.get("year"),
        "section_path_str": hit.get("section_path_str", "General"),
        "page_start": hit.get("page_start", 1),
        "page_end": hit.get("page_end", 1),
        "score": round(float(score), 6),
        "snippet": _make_snippet(hit.get("text", "")),
        "text": hit.get("text", ""),
        "is_gold": None,
    }


def _hit_to_trace_entry(hit: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": hit["chunk_id"],
        "doc_id": hit["doc_id"],
        "score": round(float(hit.get("_score", 0.0)), 6),
        "title": hit.get("title", hit["doc_id"]),
        "section_path_str": hit.get("section_path_str", "General"),
        "snippet": _make_snippet(hit.get("text", ""), max_chars=220),
    }


def retrieve_dense_only(
    question: str,
    client: QdrantClient,
    embedders: EmbedderBundle,
    settings: Settings,
    top_k: int | None = None,
    issuing_body: str | None = None,
    year: int | None = None,
) -> dict[str, Any]:
    k = top_k or settings.top_k
    q_filter = build_filter(issuing_body=issuing_body, year=year)

    t0 = time.perf_counter()
    d_vec = embedders.dense.query_embed(question)
    t1 = time.perf_counter()
    hits = query_dense(client, settings.collection, d_vec, limit=k, query_filter=q_filter)
    t2 = time.perf_counter()

    embed_ms = round((t1 - t0) * 1000.0, 2)
    search_ms = round((t2 - t1) * 1000.0, 2)
    total_ms = round((t2 - t0) * 1000.0, 2)

    results = [_hit_to_evidence(h, rank=i, score=h["_score"]) for i, h in enumerate(hits, start=1)]
    return {
        "results": results,
        "timings_ms": {
            "embed": embed_ms,
            "search": search_ms,
            "retrieve_total": total_ms,
        },
        "_dense_vec": d_vec,
    }


def retrieve_hybrid(
    question: str,
    client: QdrantClient,
    embedders: EmbedderBundle,
    settings: Settings,
    top_k: int | None = None,
    candidate_depth: int | None = None,
    rrf_k: int | None = None,
    issuing_body: str | None = None,
    year: int | None = None,
    reuse_dense_vec: list[float] | None = None,
    reuse_dense_embed_ms: float | None = None,
) -> dict[str, Any]:
    k = top_k or settings.top_k
    depth = max(candidate_depth or settings.candidate_depth, k)
    rk = rrf_k or settings.rrf_k
    q_filter = build_filter(issuing_body=issuing_body, year=year)

    t_start = time.perf_counter()
    if reuse_dense_vec is not None and reuse_dense_embed_ms is not None:
        d_vec = reuse_dense_vec
        embed_dense_ms = reuse_dense_embed_ms
    else:
        td0 = time.perf_counter()
        d_vec = embedders.dense.query_embed(question)
        embed_dense_ms = round((time.perf_counter() - td0) * 1000.0, 2)

    ts0 = time.perf_counter()
    s_vec = embedders.sparse.query_embed(question)
    embed_sparse_ms = round((time.perf_counter() - ts0) * 1000.0, 2)

    tsd0 = time.perf_counter()
    dense_hits = query_dense(client, settings.collection, d_vec, limit=depth, query_filter=q_filter)
    search_dense_ms = round((time.perf_counter() - tsd0) * 1000.0, 2)

    tss0 = time.perf_counter()
    sparse_hits = query_sparse(client, settings.collection, s_vec, limit=depth, query_filter=q_filter)
    search_sparse_ms = round((time.perf_counter() - tss0) * 1000.0, 2)

    tf0 = time.perf_counter()
    fused_items, worked_example = reciprocal_rank_fusion(
        dense_hits=dense_hits,
        sparse_hits=sparse_hits,
        rrf_k=rk,
        top_k=k,
    )
    fuse_ms = round((time.perf_counter() - tf0) * 1000.0, 3)

    # Note: if dense embedding was reused from baseline A, add its embed ms to keep fair wall comparison
    retrieve_total_ms = round(
        embed_dense_ms + embed_sparse_ms + search_dense_ms + search_sparse_ms + fuse_ms, 2
    )
    _ = t_start

    if settings.fusion_check:
        try:
            srv_hits = query_server_rrf(
                client,
                settings.collection,
                dense_vec=d_vec,
                sparse_vec=s_vec,
                candidate_depth=depth,
                limit=k,
                rrf_k=rk,
                query_filter=q_filter,
            )
            client_ids = [item.chunk_id for item in fused_items]
            server_ids = [h["chunk_id"] for h in srv_hits]
            if client_ids != server_ids:
                logger.info(
                    "FUSION_CHECK mismatch: client=%s server=%s",
                    client_ids,
                    server_ids,
                )
        except Exception as exc:
            logger.warning("FUSION_CHECK failed: %s", exc)

    results = [
        _hit_to_evidence(item.payload, rank=item.final_rank, score=item.rrf_score)
        for item in fused_items
    ]
    trace = {
        "rrf_k": rk,
        "dense_list": [_hit_to_trace_entry(h, i) for i, h in enumerate(dense_hits[:10], start=1)],
        "sparse_list": [_hit_to_trace_entry(h, i) for i, h in enumerate(sparse_hits[:10], start=1)],
        "fused": [_fused_to_trace(item) for item in fused_items],
        "worked_example": worked_example,
    }
    return {
        "results": results,
        "timings_ms": {
            "embed_dense": embed_dense_ms,
            "embed_sparse": embed_sparse_ms,
            "search_dense": search_dense_ms,
            "search_sparse": search_sparse_ms,
            "fuse": fuse_ms,
            "retrieve_total": retrieve_total_ms,
        },
        "trace": trace,
    }


def _fused_to_trace(item: FusedItem) -> dict[str, Any]:
    return {
        "final_rank": item.final_rank,
        "chunk_id": item.chunk_id,
        "title": item.payload.get("title", item.chunk_id),
        "section_path_str": item.payload.get("section_path_str", "General"),
        "dense_rank": item.dense_rank,
        "sparse_rank": item.sparse_rank,
        "dense_contrib": item.dense_contrib,
        "sparse_contrib": item.sparse_contrib,
        "rrf_score": item.rrf_score,
        "moved_vs_dense": item.moved_vs_dense,
    }
