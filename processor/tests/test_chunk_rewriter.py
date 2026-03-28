from indexing.chunking import Chunk
from utils.chunk_rewriter import rewrite_chunk_text, rewrite_chunks_for_embedding


def test_rewrite_chunk_text_adds_section_context_and_expands_domain_terms():
    raw_text = """
    5.1.3 Open BG-SSR-03 and start CIP.
    5.1.4 As per step 5.1.3, record the SOP in the logbook.
    Note: PP scrapper to be used.
    """

    rewritten = rewrite_chunk_text(
        raw_text,
        "5.1 Cleaning Procedure for Product Change Over",
        "5.1 Cleaning Procedure for Product Change Over > 5.1.1 Reactor Preparation",
    )

    assert rewritten.startswith("Regarding Cleaning Procedure for Product Change Over - Reactor Preparation:")
    assert "Stainless Steel Reactor (BG-SSR-03)" in rewritten
    assert "Cleaning-in-Place (CIP)" in rewritten
    assert "Standard Operating Procedure (SOP)" in rewritten
    assert "as per the previous step" in rewritten.lower()
    assert "5.1.3" not in rewritten
    assert "5.1.4" not in rewritten
    assert "PP scrapper to be used." in rewritten


def test_rewrite_chunk_text_skips_non_narrative_content():
    raw_text = """
    XV-01 | Process Air | Open
    Figure 1: Reactor Assembly
    Sign & Date: ________
    """

    assert rewrite_chunk_text(raw_text, "6.0 Valve Status") == "[SKIP: Non-narrative content]"


def test_rewrite_chunks_for_embedding_preserves_raw_text():
    chunks = [
        Chunk(
            id="c1",
            doc_name="sample.pdf",
            page=1,
            section_name="1.0 Scope",
            section_path="1.0 Scope",
            text="1.0 Verify QC before start.",
        )
    ]

    rewrite_chunks_for_embedding(chunks)

    assert chunks[0].raw_text == "1.0 Verify QC before start."
    assert chunks[0].text.startswith("Regarding Scope:")
    assert "Quality Control (QC)" in chunks[0].text
    assert chunks[0].rewritten_text == chunks[0].text
