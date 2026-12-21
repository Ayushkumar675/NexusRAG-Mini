"""Pure Reciprocal Rank Fusion (RRF) implementation and trace builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FusedItem:
    final_rank: int
    chunk_id: str
    dense_rank: int | None
    sparse_rank: int | None
    dense_contrib: float
    sparse_contrib: float
    rrf_score: float
    moved_vs_dense: int | None
    payload: dict[str, Any]


def reciprocal_rank_fusion(
    dense_hits: list[dict[str, Any]],
    sparse_hits: list[dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> tuple[list[FusedItem], str]:
    """Fuse dense and sparse ranked hit lists via client-side RRF.

    Each input hit must have a ``chunk_id`` key. Ranks are 1-based positions
    in each input list. Ties are broken by best (lowest) individual rank,
    then lexicographically by ``chunk_id``.
    """
    if top_k <= 0 or (not dense_hits and not sparse_hits):
        return [], ""

    by_id: dict[str, dict[str, Any]] = {}
    dense_ranks: dict[str, int] = {}
    sparse_ranks: dict[str, int] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit["chunk_id"]
        if cid not in dense_ranks:
            dense_ranks[cid] = rank
            by_id[cid] = hit

    for rank, hit in enumerate(sparse_hits, start=1):
        cid = hit["chunk_id"]
        if cid not in sparse_ranks:
            sparse_ranks[cid] = rank
            if cid not in by_id:
                by_id[cid] = hit

    scored: list[tuple[float, int, str, int | None, int | None, float, float]] = []
    for cid, payload in by_id.items():
        d_rank = dense_ranks.get(cid)
        s_rank = sparse_ranks.get(cid)
        d_contrib = round(1.0 / (rrf_k + d_rank), 6) if d_rank is not None else 0.0
        s_contrib = round(1.0 / (rrf_k + s_rank), 6) if s_rank is not None else 0.0
        # Compute exact sum first, then round to 6 decimals for display consistency
        exact_d = (1.0 / (rrf_k + d_rank)) if d_rank is not None else 0.0
        exact_s = (1.0 / (rrf_k + s_rank)) if s_rank is not None else 0.0
        total = round(exact_d + exact_s, 6)
        best_ind_rank = min(
            d_rank if d_rank is not None else 10**9,
            s_rank if s_rank is not None else 10**9,
        )
        scored.append((total, best_ind_rank, cid, d_rank, s_rank, d_contrib, s_contrib))

    # Higher rrf_score first; on tie, lower individual rank first; then deterministic chunk_id
    scored.sort(key=lambda row: (-row[0], row[1], row[2]))

    fused: list[FusedItem] = []
    for final_rank, (total, _best, cid, d_rank, s_rank, d_contrib, s_contrib) in enumerate(
        scored[:top_k], start=1
    ):
        moved = (d_rank - final_rank) if d_rank is not None else None
        fused.append(
            FusedItem(
                final_rank=final_rank,
                chunk_id=cid,
                dense_rank=d_rank,
                sparse_rank=s_rank,
                dense_contrib=d_contrib,
                sparse_contrib=s_contrib,
                rrf_score=total,
                moved_vs_dense=moved,
                payload=by_id[cid],
            )
        )

    worked = ""
    if fused:
        top = fused[0]
        terms: list[str] = []
        vals: list[str] = []
        if top.dense_rank is not None:
            terms.append(f"1/({rrf_k}+{top.dense_rank})")
            vals.append(f"{top.dense_contrib:.6f}")
        if top.sparse_rank is not None:
            terms.append(f"1/({rrf_k}+{top.sparse_rank})")
            vals.append(f"{top.sparse_contrib:.6f}")
        if len(terms) == 2:
            worked = f"{' + '.join(terms)} = {' + '.join(vals)} = {top.rrf_score:.6f}"
        else:
            worked = f"{terms[0]} = {top.rrf_score:.6f}"

    return fused, worked
