"""PDF parsing, header/footer stripping, heading detection, and section-aware chunking."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

TARGET_WORDS = 220
HARD_MAX_TOKENS = 350
OVERLAP_WORDS = 40
HARD_MAX_WORDS = 270  # keeps token_estimate (~1.3x words) safely <= 350

STRUCTURAL_TOP_RE = re.compile(
    r"^(?:chapter|part|annexure|appendix|schedule|section)\s+[A-Z0-9IVXLC]+(?:\s*[:\-–.]\s*.*|\s+.*)?$",
    re.I,
)
NUMBERED_HEADING_RE = re.compile(
    r"^(\d+(?:\.\d+){0,3})\.?\s+([A-Z][^\n]{2,75})$"
)
TRAILING_WRAP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "dated", "for", "from",
    "in", "into", "is", "of", "on", "or", "shall", "such", "that", "the",
    "their", "these", "this", "to", "under", "was", "were", "with",
}
PROSE_MARKERS = (" shall ", " provides ", " means ", " hereby ", " pursuant ", " stipulated ")
PAGE_NUM_RE = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\-\s*\d+\s*\-|\d{1,4})$", re.I)
WS_RE = re.compile(r"[ \t]+")


@dataclass
class PageText:
    page_num: int
    lines: list[str]
    table_texts: list[str]


def estimate_tokens(text: str) -> int:
    words = len(text.split())
    return max(words, int(round(words * 1.3)))


def _clean_line(line: str) -> str:
    return WS_RE.sub(" ", line.replace("\u00a0", " ").replace("\u200b", "")).strip()


def extract_pages(pdf_path: Path, extract_tables: bool = True) -> tuple[list[PageText], list[str]]:
    """Extract per-page lines and best-effort table blocks using PyMuPDF."""
    pages: list[PageText] = []
    warnings: list[str] = []

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            lines = [_clean_line(ln) for ln in raw_text.splitlines()]
            lines = [ln for ln in lines if ln]

            table_texts: list[str] = []
            if extract_tables and hasattr(page, "find_tables"):
                try:
                    finder = page.find_tables()
                    for tbl in getattr(finder, "tables", []):
                        rows = tbl.extract() or []
                        formatted_rows: list[str] = []
                        for r in rows:
                            cells = [_clean_line(str(c or "")) for c in r]
                            if any(cells):
                                formatted_rows.append(" | ".join(cells))
                        if len(formatted_rows) >= 2:
                            table_texts.append("\n".join(formatted_rows))
                except Exception as exc:
                    warnings.append(f"p.{idx} table finder skipped: {exc}")

            pages.append(PageText(page_num=idx, lines=lines, table_texts=table_texts))

    if sum(len(p.lines) for p in pages) == 0:
        warnings.append("no extractable text (possibly scanned PDF)")
    return pages, warnings


def strip_repeated_headers_footers(pages: list[PageText]) -> list[PageText]:
    """Remove lines that appear on >50% of pages (when document has >=3 pages)."""
    if len(pages) < 3:
        return [
            PageText(
                page_num=p.page_num,
                lines=[ln for ln in p.lines if not PAGE_NUM_RE.fullmatch(ln)],
                table_texts=p.table_texts,
            )
            for p in pages
        ]

    doc_freq: Counter[str] = Counter()
    for p in pages:
        unique_lines = set(p.lines)
        for ln in unique_lines:
            if len(ln) <= 140:
                doc_freq[ln] += 1

    threshold = len(pages) * 0.5
    repeated = {ln for ln, count in doc_freq.items() if count > threshold}

    cleaned: list[PageText] = []
    for p in pages:
        kept = [
            ln
            for ln in p.lines
            if ln not in repeated and not PAGE_NUM_RE.fullmatch(ln)
        ]
        cleaned.append(PageText(page_num=p.page_num, lines=kept, table_texts=p.table_texts))
    return cleaned


def classify_heading(line: str) -> tuple[int, str] | None:
    """Return (level, heading_text) if line matches heading heuristics, else None."""
    if len(line) < 4 or len(line) > 95:
        return None
    if line.endswith((",", ";")):
        return None

    if STRUCTURAL_TOP_RE.match(line) and len(line.split()) <= 12:
        last_w = line.split()[-1].lower().strip(".,:")
        if last_w not in TRAILING_WRAP_WORDS:
            return (1, line)

    m = NUMBERED_HEADING_RE.match(line)
    if m:
        num_part, title_part = m.group(1), m.group(2)
        words = title_part.split()
        last_w = words[-1].lower().strip(".,:()") if words else ""
        low_padded = f" {title_part.lower()} "
        if (
            len(words) <= 8
            and not title_part.endswith(".")
            and last_w not in TRAILING_WRAP_WORDS
            and not any(pm in low_padded for pm in PROSE_MARKERS)
        ):
            depth = min(3, num_part.count(".") + 2)
            return (depth, line)

    alpha = [c for c in line if c.isalpha()]
    words = line.split()
    if (
        len(words) >= 2
        and len(words) <= 10
        and len(alpha) >= 6
        and sum(1 for c in alpha if c.isupper()) / len(alpha) >= 0.9
    ):
        return (2, line)

    return None


def _update_section_path(stack: list[tuple[int, str]], level: int, title: str) -> list[tuple[int, str]]:
    trimmed = [item for item in stack if item[0] < level]
    trimmed.append((level, title))
    return trimmed


@dataclass
class _SectionBlock:
    section_path: list[str]
    paragraphs: list[tuple[str, int, bool]]  # (text, page_num, is_table)


def pages_to_sections(pages: list[PageText]) -> list[_SectionBlock]:
    """Group cleaned page lines into heading-scoped sections with paragraph boundaries."""
    sections: list[_SectionBlock] = []
    heading_stack: list[tuple[int, str]] = []
    current_path: list[str] = ["General"]
    current_paras: list[tuple[str, int, bool]] = []

    para_buf: list[str] = []
    para_page: int | None = None

    def flush_para() -> None:
        nonlocal para_buf, para_page
        if para_buf and para_page is not None:
            joined = " ".join(para_buf).strip()
            if joined:
                current_paras.append((joined, para_page, False))
        para_buf = []
        para_page = None

    def flush_section() -> None:
        nonlocal current_paras
        flush_para()
        if current_paras:
            sections.append(_SectionBlock(section_path=list(current_path), paragraphs=current_paras))
            current_paras = []

    for page in pages:
        for line in page.lines:
            heading = classify_heading(line)
            if heading is not None:
                flush_section()
                level, h_text = heading
                heading_stack = _update_section_path(heading_stack, level, h_text)
                current_path = [t for _, t in heading_stack]
                continue

            if para_page is None:
                para_page = page.page_num
            para_buf.append(line)

            # Flush paragraph on terminal punctuation or when buffer gets large
            if line.endswith((".", ":", ";", "?")) and sum(len(x.split()) for x in para_buf) >= 25:
                flush_para()

        # Page boundary flushes open paragraph cleanly so page_start/page_end stay tight
        flush_para()

        for tbl_text in page.table_texts:
            if tbl_text.strip():
                current_paras.append((tbl_text.strip(), page.page_num, True))

    flush_section()
    return sections


def _split_oversized_text(text: str, max_words: int = HARD_MAX_WORDS, overlap_words: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    parts: list[str] = []
    step = max(1, max_words - overlap_words)
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        parts.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return parts


def _split_section_to_chunks(section: _SectionBlock) -> list[tuple[str, int, int, bool]]:
    """Split one section's paragraphs into target ~220-word chunks with overlap ONLY on splits."""
    chunks: list[tuple[str, int, int, bool]] = []
    cur_paras: list[str] = []
    cur_pages: list[int] = []
    cur_table = False
    cur_words = 0

    def emit(overlap_tail: str | None = None) -> None:
        nonlocal cur_paras, cur_pages, cur_table, cur_words
        if not cur_paras:
            return
        body = "\n\n".join(cur_paras).strip()
        if body:
            chunks.append((body, min(cur_pages), max(cur_pages), cur_table))
        if overlap_tail:
            cur_paras = [overlap_tail]
            cur_pages = [cur_pages[-1]]
            cur_table = False
            cur_words = len(overlap_tail.split())
        else:
            cur_paras = []
            cur_pages = []
            cur_table = False
            cur_words = 0

    for para_text, page_num, is_table in section.paragraphs:
        p_words = len(para_text.split())
        if p_words > HARD_MAX_WORDS:
            # Flush existing buffer with no overlap across different paragraphs, then split giant paragraph with overlap
            if cur_paras:
                tail_words = cur_paras[-1].split()[-OVERLAP_WORDS:]
                emit(" ".join(tail_words) if tail_words else None)
            subparts = _split_oversized_text(para_text, max_words=HARD_MAX_WORDS, overlap_words=OVERLAP_WORDS)
            for sub in subparts:
                chunks.append((sub, page_num, page_num, is_table))
            cur_paras = []
            cur_pages = []
            cur_table = False
            cur_words = 0
            continue

        if cur_paras and (cur_words + p_words > TARGET_WORDS or estimate_tokens("\n\n".join(cur_paras) + "\n\n" + para_text) > HARD_MAX_TOKENS):
            # Splitting an oversized section: carry ~40-word overlap from end of previous chunk
            prev_words = " ".join(cur_paras).split()
            overlap_str = " ".join(prev_words[-OVERLAP_WORDS:]) if len(prev_words) > OVERLAP_WORDS else None
            emit(overlap_str)

        cur_paras.append(para_text)
        cur_pages.append(page_num)
        cur_table = cur_table or is_table
        cur_words += p_words

    emit(None)
    return chunks


def chunk_pages(
    pages: list[PageText],
    doc_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Turn raw PageText list into deterministic chunk records matching 02 §4.3."""
    cleaned = strip_repeated_headers_footers(pages)
    sections = pages_to_sections(cleaned)

    doc_id = doc_meta["doc_id"]
    title = doc_meta.get("title") or doc_id
    issuing_body = doc_meta.get("issuing_body") or "UNKNOWN"
    doc_type = doc_meta.get("doc_type") or "circular"
    circular_number = doc_meta.get("circular_number")
    year = doc_meta.get("year")

    records: list[dict[str, Any]] = []
    ordinal = 0
    for sec in sections:
        sec_path = sec.section_path or ["General"]
        sec_path_str = " > ".join(sec_path)
        for text, p_start, p_end, is_table in _split_section_to_chunks(sec):
            if not text.strip():
                continue
            ordinal += 1
            chunk_id = f"{doc_id}#{ordinal:04d}"
            index_text = f"{issuing_body} | {title} | {sec_path_str}\n{text}"
            records.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": title,
                    "issuing_body": issuing_body,
                    "doc_type": doc_type,
                    "circular_number": circular_number,
                    "year": year,
                    "section_path": sec_path,
                    "section_path_str": sec_path_str,
                    "page_start": p_start,
                    "page_end": p_end,
                    "is_table": is_table,
                    "token_estimate": estimate_tokens(text),
                    "text": text,
                    "index_text": index_text,
                }
            )
    return records


def chunk_pdf(pdf_path: Path, doc_meta: dict[str, Any], extract_tables: bool = True) -> tuple[list[dict[str, Any]], list[str]]:
    pages, warnings = extract_pages(pdf_path, extract_tables=extract_tables)
    return chunk_pages(pages, doc_meta), warnings
