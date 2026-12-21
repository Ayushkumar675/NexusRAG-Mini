"""Ingestion CLI: parse PDFs -> chunk -> write chunks.jsonl & report -> embed -> upsert Qdrant."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from demo.chunking import chunk_pdf
from demo.config import PROJECT_ROOT, Settings, get_settings
from demo.embed import get_embedders
from demo.store import (
    chunk_id_to_uuid,
    ensure_collection,
    get_collection_info,
    get_existing_point_ids,
    get_qdrant_client,
    upsert_chunk_batch,
)


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run scripts/prepare_corpus.py first."
        )
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_chunks(
    settings: Settings,
    extract_tables: bool = True,
) -> list[dict[str, Any]]:
    manifest = load_manifest(settings.manifest_path)
    all_chunks: list[dict[str, Any]] = []
    per_doc_stats: list[tuple[str, str, int, int, list[str]]] = []
    null_fields_docs: list[tuple[str, list[str]]] = []
    zero_chunk_docs: list[str] = []

    t0 = time.perf_counter()
    for idx, doc in enumerate(manifest, start=1):
        pdf_path = PROJECT_ROOT / doc["file"]
        nulls = [k for k in ("title", "issuing_body", "year") if doc.get(k) is None]
        if nulls:
            null_fields_docs.append((doc["doc_id"], nulls))

        try:
            chunks, warnings = chunk_pdf(pdf_path, doc, extract_tables=extract_tables)
        except Exception as exc:
            chunks = []
            warnings = [f"FATAL parse error: {exc}"]

        if not chunks:
            zero_chunk_docs.append(doc["doc_id"])

        all_chunks.extend(chunks)
        per_doc_stats.append(
            (doc["doc_id"], doc.get("issuing_body", "?"), doc.get("pages", 0), len(chunks), warnings)
        )
        if idx % 25 == 0 or idx == len(manifest):
            print(f"[chunking] {idx}/{len(manifest)} docs processed ({len(all_chunks)} chunks so far)")

    elapsed = time.perf_counter() - t0
    settings.chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.chunks_path.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    _write_ingest_report(
        report_path=settings.ingest_report_path,
        manifest=manifest,
        chunks=all_chunks,
        per_doc_stats=per_doc_stats,
        null_fields_docs=null_fields_docs,
        zero_chunk_docs=zero_chunk_docs,
        elapsed_s=elapsed,
    )
    print(f"Wrote {len(all_chunks)} chunks -> {settings.chunks_path}")
    print(f"Wrote ingest report -> {settings.ingest_report_path}")
    return all_chunks


def _write_ingest_report(
    report_path: Path,
    manifest: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    per_doc_stats: list[tuple[str, str, int, int, list[str]]],
    null_fields_docs: list[tuple[str, list[str]]],
    zero_chunk_docs: list[str],
    elapsed_s: float,
) -> None:
    total_pages = sum(d.get("pages", 0) for d in manifest)
    word_counts = [len(c["text"].split()) for c in chunks]
    token_counts = [c["token_estimate"] for c in chunks]
    table_chunks = sum(1 for c in chunks if c.get("is_table"))
    warn_docs = [(doc_id, warns) for doc_id, _, _, _, warns in per_doc_stats if warns]

    lines = [
        "# Ingestion Report",
        "",
        f"- **Documents parsed:** {len(manifest)}",
        f"- **Total pages:** {total_pages}",
        f"- **Total chunks:** {len(chunks)} ({table_chunks} table-tagged)",
        f"- **Parse duration:** {elapsed_s:.1f}s",
        f"- **Docs with zero chunks:** {len(zero_chunk_docs)}",
        f"- **Docs with parsing warnings:** {len(warn_docs)}",
        f"- **Docs with null metadata fields:** {len(null_fields_docs)}",
        "",
    ]

    if word_counts:
        sorted_w = sorted(word_counts)
        p95_w = sorted_w[min(len(sorted_w) - 1, int(0.95 * len(sorted_w)))]
        lines.extend(
            [
                "## Chunk Size Distribution",
                "",
                f"- Words — min: {min(word_counts)}, median: {statistics.median(word_counts):.0f}, "
                f"mean: {statistics.mean(word_counts):.1f}, p95: {p95_w}, max: {max(word_counts)}",
                f"- Token estimate — min: {min(token_counts)}, median: {statistics.median(token_counts):.0f}, "
                f"max: {max(token_counts)}",
                "",
            ]
        )

    if zero_chunk_docs:
        lines.extend(["## Documents with Zero Chunks (Action Needed)", ""])
        for d in zero_chunk_docs:
            lines.append(f"- `{d}`")
        lines.append("")

    if warn_docs:
        lines.extend(["## Parsing Warnings", ""])
        for doc_id, warns in warn_docs[:50]:
            lines.append(f"- `{doc_id}`: {'; '.join(warns[:5])}")
        if len(warn_docs) > 50:
            lines.append(f"- ... and {len(warn_docs) - 50} more")
        lines.append("")

    if null_fields_docs:
        lines.extend(["## Fields Left Null", ""])
        for doc_id, fields in null_fields_docs:
            lines.append(f"- `{doc_id}`: {', '.join(fields)}")
        lines.append("")

    lines.extend(
        [
            "## Known Limitations",
            "",
            "- Simple PyMuPDF text extraction + best-effort `find_tables()`. Complex multi-page tables or scanned PDFs are not layout-parsed (the full project uses Docling).",
            "",
            "## Per-Document Summary (first 40)",
            "",
            "| doc_id | issuer | pages | chunks |",
            "|---|---|---:|---:|",
        ]
    )
    for doc_id, issuer, pages, ch_count, _ in per_doc_stats[:40]:
        lines.append(f"| `{doc_id}` | {issuer} | {pages} | {ch_count} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found at {chunks_path}")
    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def index_chunks(
    settings: Settings,
    chunks: list[dict[str, Any]],
    recreate: bool = False,
    batch_size: int = 32,
    re_embed: bool = False,
) -> int:
    embedders = get_embedders(settings)
    print(f"[embed] Probing dense model '{settings.dense_model}' (provider={settings.embed_provider})...")
    dense_dim = embedders.dense.probe_dimension()
    print(f"[embed] Dense dimension = {dense_dim}; sparse model = '{settings.sparse_model}'")

    client = get_qdrant_client(settings)
    ensure_collection(client, settings.collection, dense_dim=dense_dim, recreate=recreate)

    existing_ids: set[str] = set()
    if not recreate and not re_embed:
        existing_ids = get_existing_point_ids(client, settings.collection)
        if existing_ids:
            print(f"[store] Found {len(existing_ids)} existing points in '{settings.collection}'")

    pending = [
        ch for ch in chunks if chunk_id_to_uuid(ch["chunk_id"]) not in existing_ids
    ]
    if not pending:
        info = get_collection_info(client, settings.collection)
        print(f"[store] All {len(chunks)} chunks already indexed. Collection points = {info['points']}")
        return info["points"]

    print(f"[ingest] Embedding & upserting {len(pending)}/{len(chunks)} chunks in batches of {batch_size}...")
    t0 = time.perf_counter()
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        texts = [ch["index_text"] for ch in batch]
        dense_vecs = embedders.dense.embed(texts, batch_size=batch_size)
        sparse_vecs = embedders.sparse.embed(texts, batch_size=batch_size)
        upsert_chunk_batch(client, settings.collection, batch, dense_vecs, sparse_vecs)
        done = min(start + batch_size, len(pending))
        if done % (batch_size * 10) == 0 or done == len(pending):
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 0.01)
            print(f"[ingest] {done}/{len(pending)} indexed ({rate:.1f} chunks/s)")

    info = get_collection_info(client, settings.collection)
    print(f"[store] Done. Collection '{settings.collection}' points = {info['points']}")
    return info["points"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest SEBI/RBI PDFs into Qdrant")
    parser.add_argument("--chunks-only", action="store_true", help="Parse and chunk PDFs without embedding/upserting")
    parser.add_argument("--skip-chunk", action="store_true", help="Reuse existing data/chunks.jsonl")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate Qdrant collection")
    parser.add_argument("--re-embed", action="store_true", help="Re-embed and overwrite existing points")
    parser.add_argument("--no-tables", action="store_true", help="Skip PyMuPDF find_tables() for faster extraction")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding/upsert batch size")
    args = parser.parse_args()

    settings = get_settings()
    if args.skip_chunk and settings.chunks_path.exists():
        chunks = load_chunks(settings.chunks_path)
        print(f"[chunking] Loaded {len(chunks)} existing chunks from {settings.chunks_path}")
    else:
        chunks = build_chunks(settings, extract_tables=not args.no_tables)

    if args.chunks_only:
        return

    index_chunks(
        settings,
        chunks,
        recreate=args.recreate,
        batch_size=args.batch_size,
        re_embed=args.re_embed,
    )


if __name__ == "__main__":
    main()
