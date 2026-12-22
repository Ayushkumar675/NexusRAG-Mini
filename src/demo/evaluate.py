"""Benchmark question loader, async runner, and result persistence."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from qdrant_client import QdrantClient

from demo.config import Settings
from demo.embed import EmbedderBundle
from demo.metrics import compute_full_summary, rank_of_first_hit
from demo.retrieval import retrieve_dense_only, retrieve_hybrid
from demo.store import get_collection_info

VALID_CATEGORIES = {"identifier", "semantic", "mixed"}


def load_eval_questions(
    path: Path,
    include_unverified: bool = False,
) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file missing: {path}")

    questions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc

            for req_field in ("q_id", "question", "category", "gold", "verified"):
                if req_field not in item:
                    raise ValueError(f"{path}:{line_no}: missing required field '{req_field}'")
            if item["category"] not in VALID_CATEGORIES:
                raise ValueError(
                    f"{path}:{line_no}: invalid category '{item['category']}', expected one of {sorted(VALID_CATEGORIES)}"
                )
            if not isinstance(item["gold"], list) or not item["gold"]:
                raise ValueError(f"{path}:{line_no}: field 'gold' must be a non-empty list")
            for g_idx, g in enumerate(item["gold"]):
                if not isinstance(g, dict) or not g.get("doc_id") or not isinstance(g.get("must_contain"), list):
                    raise ValueError(
                        f"{path}:{line_no}: field 'gold[{g_idx}]' requires 'doc_id' and 'must_contain' list"
                    )

            if include_unverified or bool(item["verified"]):
                questions.append(item)
    return questions


def _run_single_question_sync(
    q: dict[str, Any],
    client: QdrantClient,
    embedders: EmbedderBundle,
    settings: Settings,
) -> dict[str, Any]:
    a_res = retrieve_dense_only(
        q["question"],
        client=client,
        embedders=embedders,
        settings=settings,
        top_k=settings.top_k,
    )
    b_res = retrieve_hybrid(
        q["question"],
        client=client,
        embedders=embedders,
        settings=settings,
        top_k=settings.top_k,
        candidate_depth=settings.candidate_depth,
        rrf_k=settings.rrf_k,
        reuse_dense_vec=a_res["_dense_vec"],
        reuse_dense_embed_ms=a_res["timings_ms"]["embed"],
    )
    rank_a = rank_of_first_hit(a_res["results"], q["gold"], top_k=settings.top_k)
    rank_b = rank_of_first_hit(b_res["results"], q["gold"], top_k=settings.top_k)
    return {
        "q_id": q["q_id"],
        "question": q["question"],
        "category": q["category"],
        "verified": bool(q.get("verified", False)),
        "gold": q["gold"],
        "a": {
            "rank": rank_a,
            "latency_ms": a_res["timings_ms"]["retrieve_total"],
            "top1_chunk_id": a_res["results"][0]["chunk_id"] if a_res["results"] else None,
            "top1_title": a_res["results"][0]["title"] if a_res["results"] else None,
        },
        "b": {
            "rank": rank_b,
            "latency_ms": b_res["timings_ms"]["retrieve_total"],
            "top1_chunk_id": b_res["results"][0]["chunk_id"] if b_res["results"] else None,
            "top1_title": b_res["results"][0]["title"] if b_res["results"] else None,
        },
    }


def _warmup_queries_sync(
    questions: list[dict[str, Any]],
    client: QdrantClient,
    embedders: EmbedderBundle,
    settings: Settings,
) -> None:
    for q in questions[:3]:
        _run_single_question_sync(q, client, embedders, settings)


async def run_benchmark(
    questions: list[dict[str, Any]],
    client: QdrantClient,
    embedders: EmbedderBundle,
    settings: Settings,
    run_id: str | None = None,
    include_unverified: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    """Run retrieval-only benchmark and yield progress + done events."""
    rid = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    n = len(questions)

    if n > 0:
        await asyncio.to_thread(_warmup_queries_sync, questions, client, embedders, settings)

    rows: list[dict[str, Any]] = []
    for idx, q in enumerate(questions, start=1):
        row = await asyncio.to_thread(_run_single_question_sync, q, client, embedders, settings)
        rows.append(row)
        yield {
            "type": "progress",
            "i": idx,
            "n": n,
            "q_id": row["q_id"],
            "category": row["category"],
            "a": {"rank": row["a"]["rank"], "latency_ms": row["a"]["latency_ms"]},
            "b": {"rank": row["b"]["rank"], "latency_ms": row["b"]["latency_ms"]},
        }

    summary = compute_full_summary(rows)
    col_info = await asyncio.to_thread(get_collection_info, client, settings.collection)
    timestamp = datetime.now(timezone.utc).isoformat()
    meta = {
        "run_id": rid,
        "timestamp": timestamp,
        "include_unverified": include_unverified,
        "dense_model": settings.dense_model,
        "sparse_model": settings.sparse_model,
        "top_k": settings.top_k,
        "candidate_depth": settings.candidate_depth,
        "rrf_k": settings.rrf_k,
        "collection": settings.collection,
        "collection_points": col_info.get("points", 0),
    }

    result_doc = {
        "meta": meta,
        "summary": summary,
        "rows": rows,
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.results_dir / f"{rid}.json"
    out_path.write_text(json.dumps(result_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    yield {
        "type": "done",
        "run_id": rid,
        "meta": meta,
        "summary": summary,
        "rows": rows,
    }


def get_latest_benchmark_result(results_dir: Path) -> dict[str, Any] | None:
    if not results_dir.exists():
        return None
    files = sorted(results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for fp in files:
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
    return None
