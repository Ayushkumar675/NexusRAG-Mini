"""Validate data/eval/questions.jsonl against data/chunks.jsonl (02 §8.2).

Fails if any gold entry matches 0 chunks (unresolvable), and warns if any
gold entry matches >3 chunks (too generic).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from demo.config import get_settings
from demo.evaluate import load_eval_questions
from demo.metrics import is_gold_hit


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark gold passages against chunks.jsonl")
    parser.add_argument("--include-unverified", action="store_true", help="Also validate unverified items")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.chunks_path.exists():
        print(f"FAIL: chunks file missing at {settings.chunks_path}. Run ingest first.", file=sys.stderr)
        return 1

    chunks_by_doc: dict[str, list[dict]] = {}
    with settings.chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ch = json.loads(line)
                chunks_by_doc.setdefault(ch["doc_id"], []).append(ch)

    try:
        questions = load_eval_questions(settings.eval_questions_path, include_unverified=True)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    to_check = [q for q in questions if args.include_unverified or q.get("verified")]
    if not to_check:
        print("WARN: 0 verified questions found (pass --include-unverified to check drafts).")
        return 0

    failures = 0
    warnings = 0
    for q in to_check:
        for idx, g in enumerate(q["gold"]):
            doc_chunks = chunks_by_doc.get(g["doc_id"], [])
            matches = [ch for ch in doc_chunks if is_gold_hit(ch, [g])]
            count = len(matches)
            if count == 0:
                print(
                    f"FAIL {q['q_id']} gold[{idx}] (doc={g['doc_id']}, must_contain={g['must_contain']}): matches 0 chunks"
                )
                failures += 1
            elif count > 3:
                print(
                    f"WARN {q['q_id']} gold[{idx}] (doc={g['doc_id']}): matches {count} chunks (>3, consider narrowing)"
                )
                warnings += 1

    verified_count = sum(1 for q in questions if q.get("verified"))
    print(
        f"Checked {len(to_check)} questions ({verified_count} verified / {len(questions)} total). "
        f"Failures={failures}, Warnings={warnings}"
    )
    return 1 if failures > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
