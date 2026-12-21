"""Unit tests for pure RRF fusion (02 §11)."""

from demo.fusion import reciprocal_rank_fusion


def test_rrf_hand_worked_example() -> None:
    # Chunk X: dense rank 3, sparse rank 1 -> 1/63 + 1/61 = 0.015873 + 0.016393 = 0.032266
    # Chunk Y: dense rank 1 only -> 1/61 = 0.016393
    dense = [
        {"chunk_id": "Y", "text": "y"},
        {"chunk_id": "Z", "text": "z"},
        {"chunk_id": "X", "text": "x"},
    ]
    sparse = [
        {"chunk_id": "X", "text": "x"},
    ]
    fused, worked = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=5)
    assert [f.chunk_id for f in fused] == ["X", "Y", "Z"]
    assert fused[0].dense_rank == 3
    assert fused[0].sparse_rank == 1
    assert fused[0].dense_contrib == 0.015873
    assert fused[0].sparse_contrib == 0.016393
    assert fused[0].rrf_score == 0.032266
    assert fused[0].moved_vs_dense == 2
    assert fused[1].rrf_score == 0.016393
    assert fused[1].sparse_rank is None
    assert "0.032266" in worked


def test_rrf_deterministic_ties_and_single_list_and_empty() -> None:
    # Empty lists
    fused_empty, worked_empty = reciprocal_rank_fusion([], [], rrf_k=60, top_k=5)
    assert fused_empty == []
    assert worked_empty == ""

    # Tie: A at dense #1 only (1/61), B at sparse #1 only (1/61) -> tie on score and best_rank=1 -> 'A' < 'B'
    fused_tie, _ = reciprocal_rank_fusion(
        [{"chunk_id": "B_other", "text": "2"}, {"chunk_id": "A", "text": "1"}],
        [{"chunk_id": "B", "text": "b"}],
        rrf_k=60,
        top_k=5,
    )
    # Wait: B_other is dense #1 (score 1/61, best=1), B is sparse #1 (score 1/61, best=1) -> B < B_other
    assert [f.chunk_id for f in fused_tie] == ["B", "B_other", "A"]
    assert fused_tie[0].moved_vs_dense is None  # absent from dense list
