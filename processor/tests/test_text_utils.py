from utils.text_utils import normalize_text_for_embedding


def test_normalize_text_for_embedding_preserves_codes_conditionals_and_case():
    text = (
        "Regarding Cleaning Procedure for Jacketed Glass Reactors: "
        "The operator must flush BG-PRT-03 if pressure at TT-04 drops below 5 bar. "
        "Warning: Verify CIP status in SOP before opening XV-01."
    )

    normalized = normalize_text_for_embedding(text)

    assert "BG-PRT-03" in normalized
    assert "TT-04" in normalized
    assert "XV-01" in normalized
    assert "5 bar" in normalized
    assert "if" in normalized
    assert "Warning" in normalized
    assert "CIP" in normalized
    assert "SOP" in normalized
    assert "flush" in normalized


def test_normalize_text_for_embedding_removes_fragment_connectors_only():
    text = "and then close the valve if pressure drops"
    normalized = normalize_text_for_embedding(text)
    assert normalized == "close valve if pressure drops"
