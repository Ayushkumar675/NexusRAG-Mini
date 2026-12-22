"""Unit tests for cache.py and generate.py."""

from pathlib import Path

from demo.cache import ResponseCache
from demo.config import Settings
from demo.generate import generate_answer, parse_citations


def test_cache_key_sensitivity_and_hit_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    k1 = cache.make_key("nim", "m1", "gen_demo_v1", "What is TER?", ["c1", "c2"], 500)
    k2 = cache.make_key("nim", "m1", "gen_demo_v1", "What is TER?", ["c1", "c2"], 500)
    k_diff_order = cache.make_key("nim", "m1", "gen_demo_v1", "What is TER?", ["c2", "c1"], 500)
    k_diff_model = cache.make_key("nim", "m2", "gen_demo_v1", "What is TER?", ["c1", "c2"], 500)
    k_diff_prompt = cache.make_key("nim", "m1", "gen_demo_v2", "What is TER?", ["c1", "c2"], 500)

    assert k1 == k2
    assert k1 != k_diff_order
    assert k1 != k_diff_model
    assert k1 != k_diff_prompt

    cache.put(k1, {"text": "Answer [E1]", "cached": False})
    assert cache.get(k1) == {"text": "Answer [E1]", "cached": False}
    assert cache.get(k_diff_order) is None


def test_citation_parser_and_abstention() -> None:
    cites, valid, abstained = parse_citations("Cap is 2.25% [E1] and disclosed daily [E3].", num_evidence=3)
    assert cites == [1, 3]
    assert valid is True
    assert abstained is False

    cites_bad, valid_bad, _ = parse_citations("See [E1] and [E9].", num_evidence=5)
    assert cites_bad == [1, 9]
    assert valid_bad is False

    _, _, abst = parse_citations("INSUFFICIENT_EVIDENCE: Missing circular date.", num_evidence=2)
    assert abst is True


def test_generate_extractive_and_degraded_without_key(tmp_path: Path) -> None:
    ev = [
        {
            "chunk_id": "doc#0001",
            "title": "Test Circular",
            "section_path_str": "1.1 Limits",
            "page_start": 2,
            "page_end": 2,
            "text": "The total expense ratio limit for equity schemes is 2.25 percent under regulation 52.",
        }
    ]
    cfg_ext = Settings(llm_mode="extractive", nvidia_api_key="")
    cache = ResponseCache(tmp_path)
    ans1, _ = generate_answer("What is the total expense ratio limit?", ev, cfg_ext, cache=cache)
    assert ans1 is not None
    assert ans1["mode"] == "extractive"
    assert ans1["cached"] is False
    assert "[E1]" in ans1["text"]

    # Second call hits cache
    ans2, _ = generate_answer("What is the total expense ratio limit?", ev, cfg_ext, cache=cache)
    assert ans2 is not None
    assert ans2["cached"] is True

    # NIM mode with missing key degrades gracefully without crashing
    cfg_nim = Settings(llm_mode="nim", nvidia_api_key="")
    ans_deg, _ = generate_answer("What is the total expense ratio limit?", ev, cfg_nim, cache=cache)
    assert ans_deg is not None
    assert ans_deg["degraded"] is True
    assert ans_deg["mode"] == "extractive"

    # Off mode returns None
    cfg_off = Settings(llm_mode="off")
    ans_off, _ = generate_answer("What is the total expense ratio limit?", ev, cfg_off)
    assert ans_off is None
