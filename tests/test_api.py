"""API contract tests using FastAPI TestClient with stubbed retrieval and generation."""

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from demo import api as api_mod
from demo.config import Settings


def _make_stub_hits() -> list[dict]:
    return [
        {
            "chunk_id": "sebi-doc#0001",
            "doc_id": "sebi-doc",
            "title": "Master Circular for Mutual Funds",
            "issuing_body": "SEBI",
            "year": 2023,
            "section_path_str": "Chapter 10 > 10.1 TER",
            "page_start": 41,
            "page_end": 41,
            "text": "Under Clause 10.1, the total expense ratio cap is 2.25 percent.",
            "_score": 0.88,
        }
    ]


def test_api_health_compare_and_benchmark_sse(tmp_path: Path, monkeypatch) -> None:
    q_file = tmp_path / "questions.jsonl"
    q_file.write_text(
        json.dumps(
            {
                "q_id": "q001",
                "question": "What is the total expense ratio under Clause 10.1?",
                "category": "identifier",
                "gold": [{"doc_id": "sebi-doc", "must_contain": ["clause 10.1", "2.25"]}],
                "verified": True,
                "notes": "",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = Settings(
        qdrant_mode="local",
        qdrant_local_path=str(tmp_path / "qdrant"),
        cache_dir=str(tmp_path / "cache"),
        llm_mode="extractive",
        nvidia_api_key="",
    )
    app = api_mod.create_app(settings=cfg, skip_startup_warmup=True)
    app.state.demo.settings = cfg
    # Point eval/results paths to tmp_path via monkeypatch on Settings properties
    monkeypatch.setattr(Settings, "eval_questions_path", property(lambda self: q_file))
    monkeypatch.setattr(Settings, "results_dir", property(lambda self: tmp_path / "results"))

    stub_hits = _make_stub_hits()
    monkeypatch.setattr(api_mod, "get_collection_info", lambda client, name: {"exists": True, "points": 1, "dense_dim": 1024})
    monkeypatch.setattr(
        api_mod,
        "retrieve_dense_only",
        lambda q, client, emb, s, k, ib, yr: {
            "results": [
                {**stub_hits[0], "rank": 1, "score": 0.88, "snippet": stub_hits[0]["text"], "is_gold": None}
            ],
            "timings_ms": {"embed": 4.0, "search": 3.0, "retrieve_total": 7.0},
            "_dense_vec": [0.1, 0.2],
        },
    )
    monkeypatch.setattr(
        api_mod,
        "retrieve_hybrid",
        lambda q, client, emb, s, k, depth, rk, ib, yr, dv, dms: {
            "results": [
                {**stub_hits[0], "rank": 1, "score": 0.032266, "snippet": stub_hits[0]["text"], "is_gold": None}
            ],
            "timings_ms": {
                "embed_dense": 4.0,
                "embed_sparse": 1.0,
                "search_dense": 3.0,
                "search_sparse": 2.0,
                "fuse": 0.1,
                "retrieve_total": 10.1,
            },
            "trace": {
                "rrf_k": 60,
                "dense_list": [{"rank": 1, "chunk_id": "sebi-doc#0001", "score": 0.88, "title": "Master Circular", "snippet": "..."}],
                "sparse_list": [{"rank": 1, "chunk_id": "sebi-doc#0001", "score": 12.1, "title": "Master Circular", "snippet": "..."}],
                "fused": [
                    {
                        "final_rank": 1,
                        "chunk_id": "sebi-doc#0001",
                        "dense_rank": 1,
                        "sparse_rank": 1,
                        "dense_contrib": 0.016393,
                        "sparse_contrib": 0.016393,
                        "rrf_score": 0.032787,
                        "moved_vs_dense": 0,
                    }
                ],
                "worked_example": "1/(60+1) + 1/(60+1) = 0.016393 + 0.016393 = 0.032787",
            },
        },
    )
    # Stub evaluate retrieval helpers for SSE benchmark test
    from demo import evaluate as eval_mod
    monkeypatch.setattr(eval_mod, "get_collection_info", lambda client, name: {"exists": True, "points": 1, "dense_dim": 1024})
    monkeypatch.setattr(
        eval_mod,
        "retrieve_dense_only",
        lambda q, client, embedders, settings, top_k=5: {
            "results": [stub_hits[0]],
            "timings_ms": {"embed": 3.0, "search": 2.0, "retrieve_total": 5.0},
            "_dense_vec": [0.1],
        },
    )
    monkeypatch.setattr(
        eval_mod,
        "retrieve_hybrid",
        lambda q, client, embedders, settings, top_k=5, candidate_depth=20, rrf_k=60, reuse_dense_vec=None, reuse_dense_embed_ms=None: {
            "results": [stub_hits[0]],
            "timings_ms": {"retrieve_total": 8.0},
        },
    )

    app.state.demo.embedders = SimpleNamespace(dense_dim=1024)  # stubbed

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["qdrant"]["ok"] is True

        cmp_resp = client.post(
            "/api/compare",
            json={
                "question": "What is the TER under Clause 10.1?",
                "gold": [{"doc_id": "sebi-doc", "must_contain": ["clause 10.1", "2.25"]}],
            },
        )
        assert cmp_resp.status_code == 200
        body = cmp_resp.json()
        assert body["baseline_a"]["gold_rank"] == 1
        assert body["baseline_b"]["trace"]["worked_example"]
        assert body["baseline_b"]["answer"]["mode"] == "extractive"

        hist = client.get("/api/history").json()
        assert len(hist["rows"]) == 1

        start_resp = client.post("/api/benchmark/start", json={"include_unverified": False})
        assert start_resp.status_code == 200
        run_id = start_resp.json()["run_id"]

        with client.stream("GET", f"/api/benchmark/stream?run_id={run_id}") as stream:
            lines = [ln for ln in stream.iter_lines() if ln.startswith("data: ")]
        events = [json.loads(ln[6:]) for ln in lines]
        assert events[0]["type"] == "progress"
        assert events[-1]["type"] == "done"
        assert events[-1]["summary"]["n"] == 1
