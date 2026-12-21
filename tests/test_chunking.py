"""Unit tests for chunking.py."""

from demo.chunking import PageText, chunk_pages


def test_chunker_strips_repeated_headers_and_detects_headings() -> None:
    pages = [
        PageText(
            page_num=1,
            lines=[
                "SEBI MASTER CIRCULAR",
                "Chapter 1 Preliminary",
                "1.1 Scope and Applicability",
                "This circular applies to all mutual funds registered with SEBI under the regulations.",
                "Page 1",
            ],
            table_texts=[],
        ),
        PageText(
            page_num=2,
            lines=[
                "SEBI MASTER CIRCULAR",
                "1.2 Total Expense Ratio",
                "The maximum total expense ratio permitted for equity schemes is 2.25 percent.",
                "Page 2",
            ],
            table_texts=[],
        ),
        PageText(
            page_num=3,
            lines=[
                "SEBI MASTER CIRCULAR",
                "1.3 Disclosure Norms",
                "Asset management companies must publish daily TER disclosures on their website.",
                "Page 3",
            ],
            table_texts=[],
        ),
    ]
    meta = {
        "doc_id": "sebi-test-doc",
        "title": "Master Circular for Mutual Funds",
        "issuing_body": "SEBI",
        "doc_type": "master_circular",
        "circular_number": "SEBI/HO/IMD/123",
        "year": 2023,
    }
    chunks = chunk_pages(pages, meta)
    assert len(chunks) == 3
    assert chunks[0]["chunk_id"] == "sebi-test-doc#0001"
    assert chunks[1]["chunk_id"] == "sebi-test-doc#0002"
    assert chunks[2]["chunk_id"] == "sebi-test-doc#0003"

    # Repeated header and page numbers stripped
    for ch in chunks:
        assert "SEBI MASTER CIRCULAR" not in ch["text"]
        assert "Page 1" not in ch["text"]

    assert chunks[0]["section_path"] == ["Chapter 1 Preliminary", "1.1 Scope and Applicability"]
    assert chunks[0]["page_start"] == 1
    assert chunks[1]["section_path"] == ["Chapter 1 Preliminary", "1.2 Total Expense Ratio"]
    assert chunks[1]["page_start"] == 2
    assert chunks[1]["index_text"].startswith(
        "SEBI | Master Circular for Mutual Funds | Chapter 1 Preliminary > 1.2 Total Expense Ratio\n"
    )
    assert not chunks[1]["text"].startswith("SEBI |")


def test_chunker_adds_overlap_only_when_splitting_oversized_section() -> None:
    para_a = " ".join(f"alpha{i}" for i in range(159)) + " alpha159."
    para_b = " ".join(f"beta{i}" for i in range(159)) + " beta159."
    pages = [
        PageText(
            page_num=4,
            lines=[
                "Chapter 2 Governance",
                para_a,
                para_b,
            ],
            table_texts=[],
        )
    ]
    meta = {
        "doc_id": "rbi-test-doc",
        "title": "Governance Guidelines",
        "issuing_body": "RBI",
        "doc_type": "master_direction",
        "year": 2025,
    }
    chunks = chunk_pages(pages, meta)
    assert len(chunks) == 2
    # Tail of first chunk (last 40 words of para_a) overlaps into second chunk
    tail_word = "alpha159."
    assert tail_word in chunks[0]["text"]
    assert tail_word in chunks[1]["text"]
    assert chunks[0]["page_start"] == 4
    assert chunks[1]["page_end"] == 4
