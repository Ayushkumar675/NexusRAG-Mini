"""Dev helper: print Dense top-k, BM25 top-k, and Hybrid RRF fused top-k for a query."""

from __future__ import annotations

import argparse

from demo.config import get_settings
from demo.embed import get_embedders
from demo.retrieval import retrieve_dense_only, retrieve_hybrid
from demo.store import get_qdrant_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect dense vs sparse vs RRF retrieval")
    parser.add_argument("question", help="Query string")
    parser.add_argument("--issuer", default=None, help="Optional filter: SEBI or RBI")
    parser.add_argument("--year", type=int, default=None, help="Optional year filter")
    args = parser.parse_args()

    settings = get_settings()
    client = get_qdrant_client(settings)
    embedders = get_embedders(settings)

    a = retrieve_dense_only(args.question, client, embedders, settings, issuing_body=args.issuer, year=args.year)
    b = retrieve_hybrid(
        args.question,
        client,
        embedders,
        settings,
        issuing_body=args.issuer,
        year=args.year,
        reuse_dense_vec=a["_dense_vec"],
        reuse_dense_embed_ms=a["timings_ms"]["embed"],
    )

    print("=== Baseline A (Dense-only) ===")
    print("Timings:", a["timings_ms"])
    for r in a["results"]:
        print(f"  #{r['rank']} [{r['score']:.4f}] {r['chunk_id']} | {r['title'][:60]} | p.{r['page_start']}")

    print("\n=== Baseline B (Hybrid RRF) ===")
    print("Timings:", b["timings_ms"])
    print("Worked:", b["trace"]["worked_example"])
    print("Dense top 5:")
    for d in b["trace"]["dense_list"][:5]:
        print(f"  D#{d['rank']} [{d['score']:.4f}] {d['chunk_id']} | {d['title'][:55]}")
    print("BM25 top 5:")
    for s in b["trace"]["sparse_list"][:5]:
        print(f"  S#{s['rank']} [{s['score']:.4f}] {s['chunk_id']} | {s['title'][:55]}")
    print("Fused top 5:")
    for f in b["trace"]["fused"]:
        print(
            f"  F#{f['final_rank']} [{f['rrf_score']:.6f}] {f['chunk_id']} "
            f"(D={f['dense_rank']}, S={f['sparse_rank']}, moved={f['moved_vs_dense']})"
        )


if __name__ == "__main__":
    main()
