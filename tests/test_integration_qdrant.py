"""Integration tests against the live nexusdemo-qdrant collection (02 §11 item 8)."""

from __future__ import annotations

import json

import pytest

from demo.config import get_settings
from demo.embed import get_embedders
from demo.retrieval import retrieve_hybrid
from demo.store import get_collection_info, get_qdrant_client, query_sparse


@pytest.mark.integration
def test_qdrant_point_count_and_exact_identifier_sparse_retrieval() -> None:
    settings = get_settings()
    client = get_qdrant_client(settings)
    info = get_collection_info(client, settings.collection)
    if not info.get("exists") or info.get("points", 0) == 0:
        pytest.skip("Qdrant collection not ingested yet")

    with settings.chunks_path.open("r", encoding="utf-8") as f:
        chunk_count = sum(1 for line in f if line.strip())

    assert info["points"] == chunk_count

    embedders = get_embedders(settings)
    sparse_vec = embedders.sparse.query_embed("RBI/2026-27/323 REF.No.MPD.BC. 403/07.01.279/2026-27")
    hits = query_sparse(client, settings.collection, sparse_vec, limit=5)
    assert len(hits) > 0
    assert any(
        h["doc_id"] == "rbi-circ-nt32366a794858143490b99e794ea3d85a239-5c893dc0"
        for h in hits
    )

    if settings.nvidia_api_key.strip():
        hyb = retrieve_hybrid(
            "What does RBI/2026-27/323 say about policy repo rate?",
            client=client,
            embedders=embedders,
            settings=settings,
        )
        assert len(hyb["results"]) > 0
        for row in hyb["trace"]["fused"]:
            assert abs((row["dense_contrib"] + row["sparse_contrib"]) - row["rrf_score"]) < 1e-4
