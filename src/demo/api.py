"""FastAPI application for NexusRAG Demo."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from demo.cache import ResponseCache
from demo.config import PROJECT_ROOT, Settings, get_settings
from demo.embed import EmbedderBundle, get_embedders
from demo.evaluate import get_latest_benchmark_result, load_eval_questions, run_benchmark
from demo.generate import generate_answer
from demo.metrics import is_gold_hit, rank_of_first_hit
from demo.retrieval import retrieve_dense_only, retrieve_hybrid
from demo.schemas import BenchmarkStartRequest, CompareRequest
from demo.store import get_collection_info, get_qdrant_client

logger = logging.getLogger(__name__)


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.qdrant = get_qdrant_client(settings)
        self.embedders: EmbedderBundle | None = None
        self.cache = ResponseCache(settings.resolve_path(settings.cache_dir))
        self.manifest: list[dict[str, Any]] = []
        self.chunks_by_id: dict[str, dict[str, Any]] = {}
        self.chunk_counts_by_doc: dict[str, int] = {}
        self.first_chunk_by_doc: dict[str, str] = {}
        self.history: list[dict[str, Any]] = []
        self.history_payloads: dict[str, dict[str, Any]] = {}
        self.pending_benchmarks: dict[str, dict[str, Any]] = {}
        self.startup_error: str | None = None

    def load_corpus_files(self) -> None:
        self.manifest = []
        if self.settings.manifest_path.exists():
            with self.settings.manifest_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.manifest.append(json.loads(line))

        self.chunks_by_id = {}
        self.chunk_counts_by_doc = {}
        self.first_chunk_by_doc = {}
        if self.settings.chunks_path.exists():
            with self.settings.chunks_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    ch = json.loads(line)
                    cid = ch["chunk_id"]
                    did = ch["doc_id"]
                    self.chunks_by_id[cid] = ch
                    self.chunk_counts_by_doc[did] = self.chunk_counts_by_doc.get(did, 0) + 1
                    if did not in self.first_chunk_by_doc:
                        self.first_chunk_by_doc[did] = cid


def _api_error(status: int, error: str, hint: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "hint": hint})


def create_app(settings: Settings | None = None, skip_startup_warmup: bool = False) -> FastAPI:
    cfg = settings or get_settings()
    state = AppState(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.load_corpus_files()
        if not skip_startup_warmup:
            try:
                state.embedders = get_embedders(cfg)
                await asyncio.to_thread(state.embedders.warm_up)
                logger.info("Embedders loaded and warmed up (ready).")
            except Exception as exc:
                state.startup_error = str(exc)
                logger.warning("Startup embedder warmup warning: %s", exc)
        yield

    app = FastAPI(title="NexusRAG Demo", version="1.0.0", lifespan=lifespan)
    app.state.demo = state

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_req: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return _api_error(exc.status_code, str(exc.detail), "Check request parameters or /api/health.")

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(_req: Request, exc: RequestValidationError) -> JSONResponse:
        return _api_error(422, "Invalid request payload", str(exc.errors()[:3]))

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(_req: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error")
        return _api_error(500, f"Internal error: {type(exc).__name__}", str(exc))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        qdrant_ok = False
        col_points = 0
        dense_dim: int | None = getattr(state.embedders, "dense_dim", None) if state.embedders else None
        try:
            col = await asyncio.to_thread(get_collection_info, state.qdrant, cfg.collection)
            qdrant_ok = True
            col_points = col.get("points", 0)
            if col.get("dense_dim") is not None:
                dense_dim = col["dense_dim"]
        except Exception:
            qdrant_ok = False

        prices_set = (
            cfg.price_input_per_mtok is not None and cfg.price_output_per_mtok is not None
        )
        return {
            "qdrant": {
                "ok": qdrant_ok,
                "mode": cfg.qdrant_mode,
                "url": cfg.qdrant_url if cfg.qdrant_mode == "server" else cfg.qdrant_local_path,
                "collection": cfg.collection,
                "points": col_points,
                "start_hint": "docker compose -p nexusdemo -f docker-compose.yml up -d",
            },
            "models": {
                "dense": cfg.dense_model,
                "sparse": cfg.sparse_model,
                "dim": dense_dim,
                "ready": state.embedders is not None and state.startup_error is None,
                "error": state.startup_error,
            },
            "llm": {
                "mode": cfg.llm_mode,
                "model": cfg.generator_model,
                "api_key_set": bool(cfg.nvidia_api_key.strip()),
                "prices_set": prices_set,
            },
            "cache": {"entries": state.cache.count_entries()},
            "corpus": {
                "docs": len(state.manifest),
                "chunks": len(state.chunks_by_id),
            },
            "params": {
                "rrf_k": cfg.rrf_k,
                "candidate_depth": cfg.candidate_depth,
                "top_k": cfg.top_k,
                "max_output_tokens": cfg.max_output_tokens,
            },
            "ports": {
                "api": cfg.api_port,
                "qdrant_http": cfg.demo_qdrant_http_port,
            },
        }

    @app.get("/api/corpus")
    async def corpus() -> dict[str, Any]:
        docs = []
        for d in state.manifest:
            did = d["doc_id"]
            docs.append(
                {
                    "doc_id": did,
                    "title": d.get("title", did),
                    "issuing_body": d.get("issuing_body"),
                    "doc_type": d.get("doc_type"),
                    "circular_number": d.get("circular_number"),
                    "issue_date": d.get("issue_date"),
                    "year": d.get("year"),
                    "pages": d.get("pages", 0),
                    "chunks": state.chunk_counts_by_doc.get(did, 0),
                    "sample_chunk_id": state.first_chunk_by_doc.get(did),
                }
            )
        return {"docs": docs, "total_docs": len(docs), "total_chunks": len(state.chunks_by_id)}

    @app.get("/api/presets")
    async def presets() -> dict[str, Any]:
        if not cfg.presets_path.exists():
            return {"presets": []}
        try:
            data = json.loads(cfg.presets_path.read_text(encoding="utf-8"))
            return {"presets": data if isinstance(data, list) else data.get("presets", [])}
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"error": f"Failed to read presets: {exc}", "hint": "Check data/eval/presets.json"},
            ) from exc

    @app.get("/api/chunks/{chunk_id:path}")
    async def get_chunk(chunk_id: str) -> dict[str, Any]:
        ch = state.chunks_by_id.get(chunk_id)
        if ch is None:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Chunk '{chunk_id}' not found", "hint": "Verify chunk_id from evidence results."},
            )
        return ch

    @app.post("/api/compare")
    async def compare(req: CompareRequest) -> dict[str, Any]:
        if state.embedders is None:
            try:
                state.embedders = get_embedders(cfg)
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": f"Embedding models unavailable: {exc}",
                        "hint": "Run scripts/ingest.ps1 (or scripts/ingest.sh) once with network.",
                    },
                ) from exc

        try:
            col_info = await asyncio.to_thread(get_collection_info, state.qdrant, cfg.collection)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": f"Qdrant is unreachable: {exc}",
                    "hint": "Start Qdrant with: docker compose -p nexusdemo -f docker-compose.yml up -d",
                },
            ) from exc

        if not col_info.get("exists") or col_info.get("points", 0) == 0:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": f"Collection '{cfg.collection}' has no indexed chunks.",
                    "hint": "Run ingestion first: scripts/ingest.ps1 (with NVIDIA_API_KEY in .env).",
                },
            )

        k = req.k or cfg.top_k
        gold_dicts = [g.model_dump() for g in req.gold] if req.gold else None
        if gold_dicts is None and req.q_id and cfg.presets_path.exists():
            try:
                pdata = json.loads(cfg.presets_path.read_text(encoding="utf-8"))
                plist = pdata if isinstance(pdata, list) else pdata.get("presets", [])
                for p in plist:
                    if p.get("id") == req.q_id and p.get("gold"):
                        gold_dicts = p["gold"]
                        break
            except Exception:
                pass

        try:
            a_raw = await asyncio.to_thread(
                retrieve_dense_only,
                req.question,
                state.qdrant,
                state.embedders,
                cfg,
                k,
                req.issuing_body,
                req.year,
            )
            b_raw = await asyncio.to_thread(
                retrieve_hybrid,
                req.question,
                state.qdrant,
                state.embedders,
                cfg,
                k,
                cfg.candidate_depth,
                cfg.rrf_k,
                req.issuing_body,
                req.year,
                a_raw["_dense_vec"],
                a_raw["timings_ms"]["embed"],
            )
        except Exception as exc:
            hint = (
                "Verify Qdrant is running (docker compose -p nexusdemo -f docker-compose.yml up -d)."
                if cfg.embed_provider == "fastembed"
                else "Check NVIDIA_API_KEY, dense endpoint health on NVIDIA NIM, and verify Qdrant is running."
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "error": f"Retrieval failed: {exc}",
                    "hint": hint,
                },
            ) from exc

        a_results = a_raw["results"]
        b_results = b_raw["results"]

        if gold_dicts:
            for item in a_results:
                item["is_gold"] = is_gold_hit(item, gold_dicts)
            for item in b_results:
                item["is_gold"] = is_gold_hit(item, gold_dicts)
            gold_rank_a = rank_of_first_hit(a_results, gold_dicts, top_k=k)
            gold_rank_b = rank_of_first_hit(b_results, gold_dicts, top_k=k)
        else:
            gold_rank_a = None
            gold_rank_b = None

        ans_a: dict[str, Any] | None = None
        ans_b: dict[str, Any] | None = None
        gen_ms_a = 0.0
        gen_ms_b = 0.0
        if req.generate and cfg.llm_mode != "off":
            (ans_a, gen_ms_a), (ans_b, gen_ms_b) = await asyncio.gather(
                asyncio.to_thread(generate_answer, req.question, a_results, cfg, state.cache),
                asyncio.to_thread(generate_answer, req.question, b_results, cfg, state.cache),
            )

        a_timings = dict(a_raw["timings_ms"])
        a_timings["generate"] = round(gen_ms_a, 2)
        a_timings["total"] = round(a_timings["retrieve_total"] + gen_ms_a, 2)

        b_timings = dict(b_raw["timings_ms"])
        b_timings["generate"] = round(gen_ms_b, 2)
        b_timings["total"] = round(b_timings["retrieve_total"] + gen_ms_b, 2)

        # Strip full raw text from list payload (kept in chunks_by_id & generator)
        for item in a_results:
            item.pop("text", None)
        for item in b_results:
            item.pop("text", None)

        query_id = str(uuid.uuid4())
        response = {
            "query_id": query_id,
            "question": req.question,
            "params": {
                "k": k,
                "candidate_depth": cfg.candidate_depth,
                "rrf_k": cfg.rrf_k,
                "filters": {"issuing_body": req.issuing_body, "year": req.year},
            },
            "baseline_a": {
                "name": "Dense-only",
                "results": a_results,
                "timings_ms": a_timings,
                "answer": ans_a,
                "gold_rank": gold_rank_a,
            },
            "baseline_b": {
                "name": "Hybrid (dense + BM25, RRF)",
                "results": b_results,
                "timings_ms": b_timings,
                "trace": b_raw["trace"],
                "answer": ans_b,
                "gold_rank": gold_rank_b,
            },
        }

        if req.log_history and (req.generate or cfg.llm_mode == "off"):
            top1_a = a_results[0]["chunk_id"] if a_results else None
            top1_b = b_results[0]["chunk_id"] if b_results else None
            state.history.insert(
                0,
                {
                    "query_id": query_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "question": req.question,
                    "a_top1_doc": a_results[0]["title"] if a_results else None,
                    "b_top1_doc": b_results[0]["title"] if b_results else None,
                    "agree": top1_a == top1_b and top1_a is not None,
                    "a_latency_ms": a_timings["total"],
                    "b_latency_ms": b_timings["total"],
                },
            )
            state.history = state.history[:50]
            state.history_payloads[query_id] = response

        return response

    @app.post("/api/benchmark/start")
    async def benchmark_start(req: BenchmarkStartRequest) -> dict[str, Any]:
        try:
            questions = load_eval_questions(
                cfg.eval_questions_path,
                include_unverified=req.include_unverified,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": str(exc), "hint": "Create data/eval/questions.jsonl first."},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": str(exc), "hint": "Fix the invalid line/field in data/eval/questions.jsonl."},
            ) from exc

        if not questions:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "No verified questions available to run.",
                    "hint": "Verify questions in data/eval/questions.jsonl or toggle 'Include unverified'.",
                },
            )

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        state.pending_benchmarks[run_id] = {
            "questions": questions,
            "include_unverified": req.include_unverified,
        }
        return {"run_id": run_id, "n": len(questions)}

    @app.get("/api/benchmark/stream")
    async def benchmark_stream(run_id: str = Query(...)) -> StreamingResponse:
        pending = state.pending_benchmarks.pop(run_id, None)
        if pending is None:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Unknown or expired run_id '{run_id}'", "hint": "Call POST /api/benchmark/start first."},
            )
        if state.embedders is None:
            state.embedders = get_embedders(cfg)

        async def event_gen():
            try:
                async for ev in run_benchmark(
                    pending["questions"],
                    client=state.qdrant,
                    embedders=state.embedders,
                    settings=cfg,
                    run_id=run_id,
                    include_unverified=pending["include_unverified"],
                ):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as exc:
                err = {"type": "error", "error": str(exc), "hint": "Check Qdrant and NVIDIA_API_KEY."}
                yield f"data: {json.dumps(err)}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/api/benchmark/latest")
    async def benchmark_latest() -> dict[str, Any]:
        latest = get_latest_benchmark_result(cfg.results_dir)
        if latest is None:
            return {"latest": None}
        return {"latest": latest}

    @app.get("/api/history")
    async def history_list() -> dict[str, Any]:
        return {"rows": state.history}

    @app.get("/api/history/{query_id}")
    async def history_item(query_id: str) -> dict[str, Any]:
        item = state.history_payloads.get(query_id)
        if item is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "History entry not found", "hint": "Session history resets on server restart."},
            )
        return item

    @app.post("/api/history/clear")
    async def history_clear() -> dict[str, Any]:
        state.history.clear()
        state.history_payloads.clear()
        return {"cleared": True}

    static_dir = cfg.static_dir
    if static_dir.exists():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return app


app = create_app()
