import hashlib

import pytest

from contextfish.rendering import render, verify_sources
from contextfish.tokenizer import TokenCounter


def snippet(path, text):
    return {"id": "one", "path": path, "text": text, "start_line": 1,
            "end_line": len(text.splitlines()), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def test_literal_special_tokens_and_fence_preserved(tmp_path):
    text = 'message = "<|endoftext|>"\n# ```\n'
    (tmp_path / "a.py").write_text(text)
    s = snippet("a.py", text)
    verify_sources(tmp_path, [s])
    rendered = render([s])
    assert "````python\n" in rendered
    assert text in rendered
    assert TokenCounter().count(rendered) > 0


def test_changed_source_rejected(tmp_path):
    text = "original = True\n"
    s = snippet("a.py", text)
    (tmp_path / "a.py").write_text("original = False\n")
    with pytest.raises(ValueError, match="stale source"):
        verify_sources(tmp_path, [s])


def test_renderer_checks_span_not_only_hash(tmp_path):
    text = "original = True\n"
    s = snippet("a.py", text)
    (tmp_path / "a.py").write_text(text)
    s["text"] = "invented = True\n"
    with pytest.raises(ValueError, match="stale source"):
        verify_sources(tmp_path, [s])


def test_profile_version_mismatch():
    with pytest.raises(ValueError, match="version mismatch"):
        TokenCounter({"encoding": "o200k_base", "package_version": "not-installed"})
