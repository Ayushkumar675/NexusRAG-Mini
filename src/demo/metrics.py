"""Evaluation metrics: gold matching, Recall@k, MRR, percentiles, and bootstrap CI."""

from __future__ import annotations

import random
import re
from typing import Any

WS_RE = re.compile(r"\s+")
DASH_RE = re.compile(r"[‐‑‒–—−]")
SQUOTES_RE = re.compile(r"[‘’‚‛]")
DQUOTES_RE = re.compile(r"[“”„‟]")


def normalize_text(text: str) -> str:
    s = (text or "").lower()
    s = DASH_RE.sub("-", s)
    s = SQUOTES_RE.sub("'", s)
    s = DQUOTES_RE.sub('"', s)
    s = WS_RE.sub(" ", s).strip()
    return s


def is_gold_hit(chunk: dict[str, Any], gold_entries: list[dict[str, Any]]) -> bool:
    if not gold_entries:
        return False
    doc_id = chunk.get("doc_id")
    norm_text = normalize_text(chunk.get("text", ""))
    for entry in gold_entries:
        if doc_id != entry.get("doc_id"):
            continue
        must_contain = entry.get("must_contain") or []
        if not must_contain:
            return True
        if all(normalize_text(s) in norm_text for s in must_contain):
            return True
    return False


def rank_of_first_hit(
    results: list[dict[str, Any]],
    gold_entries: list[dict[str, Any]],
    top_k: int | None = None,
) -> int | None:
    if not gold_entries:
        return None
    window = results[:top_k] if top_k is not None else results
    for idx, ch in enumerate(window, start=1):
        if is_gold_hit(ch, gold_entries):
            return idx
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and r <= k)
    return round(hits / len(ranks), 4)


def hits_at_k(ranks: list[int | None], k: int) -> int:
    return sum(1 for r in ranks if r is not None and r <= k)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    total = sum((1.0 / r) if (r is not None and r > 0) else 0.0 for r in ranks)
    return round(total / len(ranks), 4)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return round(xs[0], 2)
    pos = (p / 100.0) * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    val = xs[lo] * (1.0 - frac) + xs[hi] * frac
    return round(val, 2)


def bootstrap_ci_recall_at_5(
    ranks: list[int | None],
    n_resamples: int = 1000,
    seed: int = 42,
) -> list[float] | None:
    if len(ranks) < 2:
        return None
    rng = random.Random(seed)
    n = len(ranks)
    samples: list[float] = []
    for _ in range(n_resamples):
        draw = [ranks[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(1 for r in draw if r is not None and r <= 5) / n)
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    return [round(lo, 4), round(hi, 4)]


def compute_baseline_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    ranks = [row[key]["rank"] for row in rows]
    lats = [float(row[key]["latency_ms"]) for row in rows]
    n = len(rows)
    return {
        "n": n,
        "hits_at_1": hits_at_k(ranks, 1),
        "hits_at_3": hits_at_k(ranks, 3),
        "hits_at_5": hits_at_k(ranks, 5),
        "recall_at_1": recall_at_k(ranks, 1),
        "recall_at_3": recall_at_k(ranks, 3),
        "recall_at_5": recall_at_k(ranks, 5),
        "mrr": mrr(ranks),
        "latency_p50_ms": percentile(lats, 50),
        "latency_p95_ms": percentile(lats, 95),
        "recall_at_5_ci95": bootstrap_ci_recall_at_5(ranks),
    }


def compute_full_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    categories = ["identifier", "semantic", "mixed"]
    by_category: dict[str, Any] = {}
    for cat in categories:
        cat_rows = [r for r in rows if r.get("category") == cat]
        if cat_rows:
            by_category[cat] = {
                "n": len(cat_rows),
                "a": compute_baseline_summary(cat_rows, "a"),
                "b": compute_baseline_summary(cat_rows, "b"),
            }
    return {
        "n": len(rows),
        "a": compute_baseline_summary(rows, "a"),
        "b": compute_baseline_summary(rows, "b"),
        "by_category": by_category,
    }
