"""Warm the on-disk LLM cache for all preset questions via POST /api/compare."""

from __future__ import annotations

import json
import sys

import httpx

from demo.config import get_settings


def main() -> int:
    settings = get_settings()
    base = f"http://{settings.api_host}:{settings.api_port}"
    if not settings.presets_path.exists():
        print(f"Presets file missing at {settings.presets_path}", file=sys.stderr)
        return 1

    pdata = json.loads(settings.presets_path.read_text(encoding="utf-8"))
    presets = pdata if isinstance(pdata, list) else pdata.get("presets", [])

    with httpx.Client(base_url=base, timeout=60.0) as client:
        for p in presets:
            payload = {
                "question": p["question"],
                "q_id": p["id"],
                "gold": p.get("gold"),
                "generate": True,
                "log_history": False,
            }
            resp = client.post("/api/compare", json=payload)
            if resp.status_code != 200:
                print(f"FAIL preset {p['id']}: {resp.status_code} {resp.text}", file=sys.stderr)
                return 1
            body = resp.json()
            a_ans = body["baseline_a"]["answer"] or {}
            b_ans = body["baseline_b"]["answer"] or {}
            print(
                f"OK {p['id']}: A(mode={a_ans.get('mode')}, cached={a_ans.get('cached')}) "
                f"B(mode={b_ans.get('mode')}, cached={b_ans.get('cached')})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
