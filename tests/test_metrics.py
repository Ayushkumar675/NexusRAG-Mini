"""Unit tests for metrics.py and gold matcher."""

from demo.metrics import (
    compute_full_summary,
    is_gold_hit,
    mrr,
    normalize_text,
    percentile,
    rank_of_first_hit,
    recall_at_k,
)


def test_gold_matcher_normalisation_and_multi_string() -> None:
    chunk = {
        "doc_id": "sebi-2023-mf-master",
        "text": "Under Clause 10.1, the   Total   Expense  Ratio (TER) — capped at “2.25%” — applies.",
    }
    gold = [{"doc_id": "sebi-2023-mf-master", "must_contain": ["total expense ratio", "clause 10.1", "- capped at"]}]
    assert is_gold_hit(chunk, gold) is True
    assert normalize_text("“TER” — 10.1") == '"ter" - 10.1'

    wrong_doc = {"doc_id": "other-doc", "text": chunk["text"]}
    assert is_gold_hit(wrong_doc, gold) is False

    missing_term = [{"doc_id": "sebi-2023-mf-master", "must_contain": ["clause 10.1", "nonexistent phrase"]}]
    assert is_gold_hit(chunk, missing_term) is False
    assert rank_of_first_hit([wrong_doc, chunk], gold, top_k=5) == 2
    assert rank_of_first_hit([wrong_doc], gold, top_k=5) is None


def test_recall_mrr_percentiles_and_summary() -> None:
    ranks = [1, 3, None, 2]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.75
    assert recall_at_k(ranks, 5) == 0.75
    # MRR = (1 + 1/3 + 0 + 1/2) / 4 = 1.833333 / 4 = 0.4583
    assert mrr(ranks) == 0.4583

    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0

    rows = [
        {"q_id": "q1", "category": "identifier", "a": {"rank": 4, "latency_ms": 10.0}, "b": {"rank": 1, "latency_ms": 20.0}},
        {"q_id": "q2", "category": "semantic", "a": {"rank": 1, "latency_ms": 12.0}, "b": {"rank": 2, "latency_ms": 22.0}},
    ]
    summary = compute_full_summary(rows)
    assert summary["n"] == 2
    assert summary["a"]["recall_at_1"] == 0.5
    assert summary["b"]["recall_at_1"] == 0.5
    assert summary["by_category"]["identifier"]["b"]["recall_at_1"] == 1.0
