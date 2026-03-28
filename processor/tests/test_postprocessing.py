"""
test_postprocessing.py
======================
Unit tests for text post-processing (normalization, regex replacement, etc.).
"""

import pytest
from utils.postprocessing import PostProcessor


def test_strip_whitespace():
    """Test whitespace normalization."""
    proc = PostProcessor()
    text = "This   has    multiple   spaces"
    processors = [{"type": "strip_whitespace"}]
    
    result = proc.run(text, processors)
    assert result == "This has multiple spaces"


def test_regex_replace():
    """Test regex replacement."""
    proc = PostProcessor()
    text = "Version: 1.0.0"
    processors = [
        {"type": "regex_replace", "pattern": r"Version:\s*", "replacement": "Ver "}
    ]
    
    result = proc.run(text, processors)
    assert result == "Ver 1.0.0"


def test_regex_replace_with_flags():
    """Test regex replacement with flags."""
    proc = PostProcessor()
    text = "HELLO world"
    processors = [
        {
            "type": "regex_replace",
            "pattern": r"hello",
            "replacement": "hi",
            "flags": "i",  # case-insensitive
        }
    ]
    
    result = proc.run(text, processors)
    assert result == "hi world"


def test_regex_replace_bad_pattern():
    """Test handling of invalid regex patterns."""
    proc = PostProcessor()
    text = "test text"
    processors = [
        {
            "type": "regex_replace",
            "pattern": r"(?P<invalid",  # Invalid regex
            "replacement": "x",
        }
    ]
    
    # Should not raise, but should skip
    result = proc.run(text, processors)
    assert result == text  # Unchanged


def test_remove_page_numbers():
    """Test page number removal."""
    proc = PostProcessor()
    text = "Line 1\nLine 2\nLine 3\n42"  # 42 at end
    processors = [{"type": "remove_page_numbers"}]
    
    result = proc.run(text, processors)
    assert "42" not in result or result.count("42") < text.count("42")


def test_chained_processors():
    """Test multiple processors applied in sequence."""
    proc = PostProcessor()
    text = "  Original  TEXT  with  SPACES  "
    processors = [
        {"type": "strip_whitespace"},
        {"type": "regex_replace", "pattern": r"TEXT", "replacement": "CONTENT"},
    ]
    
    result = proc.run(text, processors)
    assert "CONTENT" in result
    assert "SPACES" in result
    # Multiple spaces should be reduced
    assert "  " not in result


def test_unknown_processor_type():
    """Test handling of unknown processor types."""
    proc = PostProcessor()
    text = "test text"
    processors = [
        {"type": "unknown_type"},
    ]
    
    # Should not raise, should skip unknown types
    result = proc.run(text, processors)
    assert result == text
