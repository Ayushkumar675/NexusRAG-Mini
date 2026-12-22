"""Select and copy 50% of SEBI-RBI-Docs (stratified across categories) into data/raw/
and build data/manifest.jsonl.

Usage:
    python scripts/prepare_corpus.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "SEBI-RBI-Docs"
MANIFEST_CSV = SRC_ROOT / "manifest.csv"
RAW_DIR = ROOT / "data" / "raw"
OUT_MANIFEST = ROOT / "data" / "manifest.jsonl"

CATEGORY_TARGETS = {
    ("SEBI", "Circulars"): 63,
    ("SEBI", "Master_Circulars"): 62,
    ("RBI", "Notifications_Circulars"): 63,
    ("RBI", "Master_Directions"): 62,
}

DOC_TYPE_MAP = {
    "Circulars": "circular",
    "Master_Circulars": "master_circular",
    "Notifications_Circulars": "notification_circular",
    "Master_Directions": "master_direction",
}

YEAR_URL_RE = re.compile(r"/(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)-(\d{4})/", re.I)
SEBI_CIRC_RE = re.compile(r"(SEBI/[A-Z0-9/()\-_]+/\d{4}(?:/\d+)?)", re.I)
RBI_CIRC_RE = re.compile(
    r"(RBI(?:/[A-Z0-9.\-]+)*/\d{4}-\d{2}/\d+|"
    r"(?:DOR|CO|FIDD|FMRD|IDMD|DBR|DNBR|DPSS|FED)\.[A-Z0-9./\-]+/\d{4}-\d{2}(?:-\d{2})?)",
    re.I,
)
DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4})\b",
    re.I,
)
YEAR_TEXT_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify_doc_id(org: str, category: str, filename: str, seen: set[str]) -> str:
    stem = Path(filename).stem
    # Remove trailing 8-char hash if present to keep readable, keep hash suffix for uniqueness
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
    if len(clean) > 56:
        # Preserve trailing hash portion when truncating
        parts = clean.rsplit("-", 1)
        if len(parts) == 2 and len(parts[1]) == 8:
            clean = f"{parts[0][:47].rstrip('-')}-{parts[1]}"
        else:
            clean = clean[:56].rstrip("-")
    prefix = f"{org.lower()}-{'mc' if 'Master_Circular' in category else 'md' if 'Master_Direction' in category else 'circ'}"
    base = f"{prefix}-{clean}"
    candidate = base
    idx = 2
    while candidate in seen:
        candidate = f"{base}-{idx}"
        idx += 1
    seen.add(candidate)
    return candidate


def extract_first_page_info(pdf_path: Path) -> tuple[int, str]:
    with pymupdf.open(pdf_path) as doc:
        pages = len(doc)
        first_text = doc[0].get_text("text") if pages > 0 else ""
        if pages > 1 and len(first_text.strip()) < 100:
            first_text = first_text + "\n" + doc[1].get_text("text")
        return pages, first_text


def _is_mostly_ascii_letters(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    ascii_letters = [c for c in letters if "a" <= c.lower() <= "z"]
    return len(ascii_letters) / len(letters) >= 0.7


def infer_title_from_text(first_text: str, fallback_filename: str) -> str:
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in first_text.splitlines()]
    lines = [ln for ln in lines if ln and len(ln) > 3]
    skip_exact = {
        "reserve bank of india",
        "securities and exchange board of india",
        "dear sir / madam",
        "dear sir/madam",
        "madam / dear sir",
        "madam/dear sir",
        "notification",
        "circular",
    }
    skip_prefixes = (
        "reserve bank of india",
        "____",
        '"caution:',
        "caution:",
        "rbi/",
        "sebi/",
        "ref.no",
        "ref no",
        "dor.",
        "co.",
        "fidd.",
        "fmrd.",
        "idmd.",
        "dbr.",
        "dnbr.",
        "dpss.",
        "fed.",
        "cepd.",
        "www.",
        "http",
        "(updated as on",
        "updated as on",
        "dear sir",
        "madam",
        "all ",
        "the chairman",
        "the managing director",
        "department of ",
        "foreign exchange department",
        "central office",
        "shahid bhagat singh",
        "mumbai",
    )
    for i, ln in enumerate(lines[:35]):
        if not _is_mostly_ascii_letters(ln):
            continue
        if "____" in ln or "----" in ln:
            continue
        low = ln.lower().strip(" ,.:;")
        if low in skip_exact:
            continue
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        if DATE_RE.fullmatch(ln.strip()):
            continue
        if re.fullmatch(r"master direction\s+[A-Z0-9./\-]+", low, re.I):
            continue
        if re.fullmatch(r"[\d\W]+", ln):
            continue
        if len(ln) >= 12:
            # Join wrapped trailing year or continuation line if short
            title = ln
            if i + 1 < len(lines) and (title.endswith(",") or title.endswith("–") or title.endswith("-")):
                nxt = lines[i + 1]
                if _is_mostly_ascii_letters(nxt) or re.fullmatch(r"\d{4}", nxt):
                    title = f"{title} {nxt}"
            return title[:200]
    stem = Path(fallback_filename).stem
    stem = re.sub(r"_[0-9a-f]{8}$", "", stem)
    return stem.replace("_", " ").strip()[:200]


def infer_metadata(row: dict[str, str], first_text: str) -> tuple[str, str | None, str | None, int | None]:
    raw_title = (row.get("title") or "").strip().replace("\u200b", "")
    title = raw_title if raw_title else infer_title_from_text(first_text, row["file"])

    circular_number: str | None = None
    if row["org"] == "SEBI":
        m = SEBI_CIRC_RE.search(first_text[:2500])
        if m:
            circular_number = m.group(1).strip()
    else:
        m = RBI_CIRC_RE.search(first_text[:2500])
        if m:
            circular_number = m.group(1).strip()

    issue_date: str | None = None
    dm = DATE_RE.search(first_text[:2000])
    if dm:
        issue_date = re.sub(r"\s+", " ", dm.group(1)).strip()

    year: int | None = None
    if issue_date:
        ym = YEAR_TEXT_RE.search(issue_date)
        if ym:
            year = int(ym.group(1))
    if year is None:
        for url_field in (row.get("pdf_url", ""), row.get("source_page", "")):
            ym = YEAR_URL_RE.search(url_field)
            if ym:
                year = int(ym.group(1))
                break
    if year is None and circular_number:
        ym = YEAR_TEXT_RE.search(circular_number)
        if ym:
            year = int(ym.group(1))
    if year is None:
        # Check filename patterns like 27112026 or 20012026
        fn_m = re.search(r"(?:19|20)\d{2}", Path(row["file"]).name)
        if fn_m:
            cand = int(fn_m.group(0))
            if 1995 <= cand <= 2027:
                year = cand

    return title, circular_number, issue_date, year


def main() -> None:
    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f"Missing {MANIFEST_CSV}")

    with MANIFEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {k: [] for k in CATEGORY_TARGETS}
    for row in rows:
        key = (row["org"].strip(), row["category"].strip())
        if key in grouped:
            grouped[key].append(row)

    selected: list[dict[str, str]] = []
    for key, target in CATEGORY_TARGETS.items():
        items = grouped[key]
        if len(items) < target:
            raise RuntimeError(f"Category {key} has only {len(items)} docs, need {target}")
        # Deterministic even stride across the list (mix of dates/topics)
        indices = sorted({round(i * (len(items) - 1) / (target - 1)) for i in range(target)})
        # Ensure exact count in case rounding collides
        i = 0
        while len(indices) < target:
            if i not in indices:
                indices.append(i)
            i += 1
        indices = sorted(indices[:target])
        for idx in indices:
            selected.append(items[idx])

    # Clear previous raw dir if re-running corpus prep
    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    records: list[dict] = []
    failed: list[str] = []

    for row in selected:
        rel_src = Path(row["file"].replace("\\", "/"))
        src_path = SRC_ROOT / rel_src
        if not src_path.exists():
            failed.append(f"Missing: {src_path}")
            continue

        dest_path = RAW_DIR / rel_src
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_path)

        try:
            pages, first_text = extract_first_page_info(dest_path)
        except Exception as exc:
            failed.append(f"Unreadable PDF {rel_src}: {exc}")
            dest_path.unlink(missing_ok=True)
            continue

        doc_id = slugify_doc_id(row["org"], row["category"], src_path.name, seen_ids)
        title, circular_number, issue_date, year = infer_metadata(row, first_text)
        records.append(
            {
                "doc_id": doc_id,
                "title": title,
                "issuing_body": row["org"].strip(),
                "doc_type": DOC_TYPE_MAP[row["category"].strip()],
                "circular_number": circular_number,
                "issue_date": issue_date,
                "year": year,
                "source_url": (row.get("source_page") or row.get("pdf_url") or None),
                "sha256": sha256_file(dest_path),
                "pages": pages,
                "file": str(Path("data/raw") / rel_src).replace("\\", "/"),
            }
        )

    with OUT_MANIFEST.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Copied and verified {len(records)} PDFs -> {RAW_DIR}")
    print(f"Wrote manifest -> {OUT_MANIFEST}")
    by_cat: dict[tuple[str, str], int] = {}
    null_years = 0
    total_pages = 0
    for rec in records:
        by_cat[(rec["issuing_body"], rec["doc_type"])] = by_cat.get((rec["issuing_body"], rec["doc_type"]), 0) + 1
        if rec["year"] is None:
            null_years += 1
        total_pages += rec["pages"]
    print(f"Breakdown: {by_cat}")
    print(f"Total pages: {total_pages}, docs with year=null: {null_years}")
    if failed:
        print(f"Failures ({len(failed)}):")
        for msg in failed[:10]:
            print(" ", msg)


if __name__ == "__main__":
    main()
