"""End-to-end smoke test against the running NexusRAG Demo API."""

from __future__ import annotations

import json
import sys

import httpx

from demo.config import get_settings


def main() -> int:
    settings = get_settings()
    base = f"http://{settings.api_host}:{settings.api_port}"

    with httpx.Client(base_url=base, timeout=60.0) as client:
        # 1. Health
        h = client.get("/api/health")
        assert h.status_code == 200, f"/api/health failed: {h.text}"
        hj = h.json()
        assert hj["qdrant"]["ok"] is True, f"Qdrant not ok: {hj}"
        assert hj["qdrant"]["points"] > 0, f"No indexed points: {hj}"
        print(f"OK /api/health: {hj['qdrant']['points']} points, llm={hj['llm']['mode']}")

        # 2. Presets + Compare
        p_resp = client.get("/api/presets")
        assert p_resp.status_code == 200
        presets = p_resp.json()["presets"]
        assert len(presets) >= 1, "No presets available"
        first = presets[0]
        cmp_resp = client.post(
            "/api/compare",
            json={"question": first["question"], "q_id": first["id"], "generate": True},
        )
        assert cmp_resp.status_code == 200, f"/api/compare failed: {cmp_resp.text}"
        cj = cmp_resp.json()
        assert "baseline_a" in cj and "baseline_b" in cj
        assert len(cj["baseline_a"]["results"]) > 0
        assert "fused" in cj["baseline_b"]["trace"]
        print(
            f"OK /api/compare ({first['id']}): A_top1={cj['baseline_a']['results'][0]['chunk_id']}, "
            f"B_top1={cj['baseline_b']['results'][0]['chunk_id']}"
        )

        # 3. Benchmark SSE
        b_start = client.post("/api/benchmark/start", json={"include_unverified": False})
        assert b_start.status_code == 200, f"/api/benchmark/start failed: {b_start.text}"
        run_id = b_start.json()["run_id"]
        done_ev = None
        with client.stream("GET", f"/api/benchmark/stream?run_id={run_id}", timeout=120.0) as stream:
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    if ev.get("type") == "done":
                        done_ev = ev
        assert done_ev is not None, "Benchmark stream did not emit done event"
        print(
            f"OK /api/benchmark/stream: n={done_ev['summary']['n']}, "
            f"A_R@5={done_ev['summary']['a']['recall_at_5']}, "
            f"B_R@5={done_ev['summary']['b']['recall_at_5']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
