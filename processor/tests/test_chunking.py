from indexing.chunking import chunk_document_blocks
from loaders.loader import Block


def test_chunk_document_blocks_uses_heading_tree_rules_for_section_paths():
    template = {
        "sections": [
            {
                "sequence": 1,
                "name": "document_body",
                "output": {
                    "post_processors": [],
                    "heading_tree": {
                        "levels": [
                            {
                                "level": 1,
                                "detection": {
                                    "styles": ["Heading 1"],
                                    "font": {"size_min": 12, "bold": True},
                                    "alignment": "left",
                                    "text_pattern": r"^\d+\.\s+\S+",
                                },
                            },
                            {
                                "level": 2,
                                "detection": {
                                    "styles": ["Heading 2"],
                                    "font": {"size_min": 11, "bold": True},
                                    "alignment": "left",
                                    "text_pattern": r"^\d+\.\d+\s+\S+",
                                },
                            },
                        ]
                    },
                },
                "boundary": {},
            }
        ]
    }

    blocks = [
        Block("1. PURPOSE", page=1, style="Heading 1", font_size=13, bold=True),
        Block(
            "This procedure explains how operators clean the vessel after production and before reuse.",
            page=1,
            style="Normal",
        ),
        Block("1.1 Scope", page=1, style="Heading 2", font_size=12, bold=True),
        Block(
            "The scope covers all operators who sanitize the line before startup and after maintenance.",
            page=1,
            style="Normal",
        ),
    ]

    chunks = chunk_document_blocks(
        blocks=blocks,
        doc_name="sample.docx",
        chunk_size=100,
        min_content_words=5,
        overlap_sentences=1,
        template=template,
    )

    assert len(chunks) == 2
    assert chunks[0].section_name == "1. PURPOSE"
    assert chunks[0].section_path == "1. PURPOSE"
    assert "clean the vessel" in chunks[0].text

    assert chunks[1].section_name == "1.1 Scope"
    assert chunks[1].section_path == "1. PURPOSE > 1.1 Scope"
    assert "sanitize the line" in chunks[1].text
