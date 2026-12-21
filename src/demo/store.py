"""Qdrant collection management, idempotent upsert, and vector queries."""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from demo.config import Settings, get_settings
from demo.embed import SparseVec


def chunk_id_to_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"nexusdemo:{chunk_id}"))


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    cfg = settings or get_settings()
    if cfg.qdrant_mode == "local":
        local_path = cfg.resolve_path(cfg.qdrant_local_path)
        local_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(local_path))
    return QdrantClient(url=cfg.qdrant_url, timeout=30.0, check_compatibility=False)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    dense_dim: int,
    recreate: bool = False,
) -> None:
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="issuing_body",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="year",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def upsert_chunk_batch(
    client: QdrantClient,
    collection_name: str,
    chunks: list[dict[str, Any]],
    dense_vectors: list[list[float]],
    sparse_vectors: list[SparseVec],
) -> None:
    points: list[models.PointStruct] = []
    for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True):
        points.append(
            models.PointStruct(
                id=chunk_id_to_uuid(chunk["chunk_id"]),
                vector={
                    "dense": d_vec,
                    "sparse": models.SparseVector(indices=s_vec.indices, values=s_vec.values),
                },
                payload=chunk,
            )
        )
    client.upsert(collection_name=collection_name, points=points, wait=True)


def get_existing_point_ids(
    client: QdrantClient,
    collection_name: str,
) -> set[str]:
    if not client.collection_exists(collection_name):
        return set()
    existing: set[str] = set()
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=collection_name,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for rec in records:
            existing.add(str(rec.id))
        if offset is None:
            break
    return existing


def get_collection_info(client: QdrantClient, collection_name: str) -> dict[str, Any]:
    if not client.collection_exists(collection_name):
        return {"exists": False, "points": 0, "dense_dim": None}
    info = client.get_collection(collection_name)
    points = info.points_count or 0
    dense_dim: int | None = None
    vectors = info.config.params.vectors
    if isinstance(vectors, dict) and "dense" in vectors:
        dense_dim = vectors["dense"].size
    return {"exists": True, "points": points, "dense_dim": dense_dim}


def build_filter(issuing_body: str | None = None, year: int | None = None) -> models.Filter | None:
    must: list[models.Condition] = []
    if issuing_body:
        must.append(
            models.FieldCondition(
                key="issuing_body",
                match=models.MatchValue(value=issuing_body.upper()),
            )
        )
    if year is not None:
        must.append(
            models.FieldCondition(
                key="year",
                match=models.MatchValue(value=year),
            )
        )
    return models.Filter(must=must) if must else None


def query_dense(
    client: QdrantClient,
    collection_name: str,
    vector: list[float],
    limit: int,
    query_filter: models.Filter | None = None,
) -> list[dict[str, Any]]:
    resp = client.query_points(
        collection_name=collection_name,
        query=vector,
        using="dense",
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return [_point_to_hit(pt) for pt in resp.points]


def query_sparse(
    client: QdrantClient,
    collection_name: str,
    sparse_vec: SparseVec,
    limit: int,
    query_filter: models.Filter | None = None,
) -> list[dict[str, Any]]:
    resp = client.query_points(
        collection_name=collection_name,
        query=models.SparseVector(indices=sparse_vec.indices, values=sparse_vec.values),
        using="sparse",
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return [_point_to_hit(pt) for pt in resp.points]


def query_server_rrf(
    client: QdrantClient,
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: SparseVec,
    candidate_depth: int,
    limit: int,
    rrf_k: int,
    query_filter: models.Filter | None = None,
) -> list[dict[str, Any]]:
    prefetches = [
        models.Prefetch(query=dense_vec, using="dense", filter=query_filter, limit=candidate_depth),
        models.Prefetch(
            query=models.SparseVector(indices=sparse_vec.indices, values=sparse_vec.values),
            using="sparse",
            filter=query_filter,
            limit=candidate_depth,
        ),
    ]
    try:
        rrf_query = models.RrfQuery(rrf=models.Rrf(k=rrf_k))
    except Exception:
        rrf_query = models.FusionQuery(fusion=models.Fusion.RRF)
    resp = client.query_points(
        collection_name=collection_name,
        prefetch=prefetches,
        query=rrf_query,
        limit=limit,
        with_payload=True,
    )
    return [_point_to_hit(pt) for pt in resp.points]


def _point_to_hit(pt: Any) -> dict[str, Any]:
    payload = dict(pt.payload or {})
    payload["_score"] = float(pt.score)
    return payload
