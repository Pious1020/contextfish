from __future__ import annotations

from copy import deepcopy

from contextfish.evaluator_bm25 import EVALUATOR_VERSION, evaluate


def _snippet(ident: str, path: str, text: str, *, kind: str = "function", start: int = 1, end: int = 10, **extra):
    return {
        "id": ident,
        "path": path,
        "kind": kind,
        "start_line": start,
        "end_line": end,
        "text": text,
        "sha256": f"hash-{path}",
        "symbols": [],
        "cost": max(1, len(text)),
        "value": 7,
        "covers": ["baseline"],
        "mandatory": False,
        "conflicts": [],
        "reasons": ["baseline reason"],
        **extra,
    }


def _index(files: dict[str, str], extra_snippets: list[dict] | None = None):
    snippets = [
        _snippet(f"file-{i}", path, source, kind="file", start=1, end=max(1, len(source.splitlines())), whole_file=True)
        for i, (path, source) in enumerate(files.items())
    ]
    snippets.extend(extra_snippets or [])
    return {"snippets": snippets, "files": {path: {} for path in files}}


def _retrieved(candidates: list[dict], relationships: list[dict] | None = None):
    return {
        "candidates": candidates,
        "relationships": relationships or [],
        "omitted_count": 3,
        "warnings": ["baseline warning"],
        "scorer": {"version": "contextfish.retrieval.lexical.v2"},
    }


def test_semantic_body_beats_declaration_only_identifier_hit():
    source = (
        "def build_cache_key(raw_path):\n"
        "    segments = raw_path.split('/')\n"
        "    nonempty = [part for part in segments if part]\n"
        "    normalized = '/'.join(nonempty).casefold()\n"
        "    return f'cache:{normalized}'\n"
    )
    signature = _snippet("sig", "src/cache.py", source.splitlines()[0] + "\n", kind="signature", end=1)
    implementation = _snippet("impl", "src/cache.py", source, start=1, end=5)
    result = evaluate(
        _index({"src/cache.py": source, "docs/other.md": "Unrelated repository notes."}),
        "build_cache_key must split path segments, remove empty components, normalize case, and form a stable key",
        "",
        _retrieved([signature, implementation]),
    )

    by_id = {item["id"]: item for item in result["candidates"]}
    assert by_id["impl"]["value"] > by_id["sig"]["value"]
    assert {"split", "segments", "empty", "components", "normalize", "case", "stable", "key"} & set(by_id["impl"]["covers"])
    assert "declaration-only" in " ".join(by_id["sig"]["reasons"])
    assert result["scorer"]["version"] == EVALUATOR_VERSION
    assert result["scorer"]["baseline_scorer"] == "contextfish.retrieval.lexical.v2"


def test_comments_can_score_but_do_not_claim_task_coverage():
    source = "def serialize_geometry(data):\n    return data\n"
    code_candidate = _snippet("code", "src/geometry.py", source, start=1, end=2)
    comment_candidate = _snippet(
        "comment", "src/notes.py", "# serialize geometry safely for callers\ndef other():\n    return None\n", start=1, end=3
    )
    result = evaluate(
        _index({"src/geometry.py": source, "src/notes.py": comment_candidate["text"]}),
        "serialize geometry safely",
        "",
        _retrieved([code_candidate, comment_candidate]),
    )

    by_id = {item["id"]: item for item in result["candidates"]}
    assert by_id["code"]["value"] > 0
    assert by_id["comment"]["value"] > 0
    assert "safely" not in by_id["comment"]["covers"]
    assert "matching evidence fields: comment" in by_id["comment"]["reasons"]


def test_documentation_overlap_does_not_outweigh_executable_behavior():
    implementation = _snippet(
        "impl", "src/aliases.py", "def normalize_alias(value):\n    return value.strip().casefold()\n", start=1, end=2
    )
    guide = _snippet(
        "guide", "docs/aliases.md",
        "Alias guide: normalize_alias preserves original capitalization and surrounding spaces.\n",
        kind="text", start=1, end=1,
    )
    result = evaluate(
        _index({"src/aliases.py": implementation["text"], "docs/aliases.md": guide["text"]}),
        "normalize_alias must strip outer whitespace and casefold aliases; the prose guide may be stale",
        "",
        _retrieved([implementation, guide]),
    )

    by_id = {item["id"]: item for item in result["candidates"]}
    assert by_id["impl"]["value"] > by_id["guide"]["value"]
    assert "docs" in result["scorer"]["fields"]


def test_document_frequency_counts_distinct_paths_not_overlapping_snippets():
    source = "def parse_manifest(text):\n    return parse_manifest_text(text)\n"
    candidate = _snippet("candidate", "src/manifest.py", source, start=1, end=2)
    duplicate = _snippet("overlap", "src/manifest.py", "parse_manifest parse_manifest parse_manifest", kind="function")
    baseline_index = _index({"src/manifest.py": source, "src/other.py": "def other(): return 1\n"})
    duplicate_index = _index(
        {"src/manifest.py": source, "src/other.py": "def other(): return 1\n"}, [duplicate]
    )

    first = evaluate(baseline_index, "parse manifest", "", _retrieved([candidate]))
    second = evaluate(duplicate_index, "parse manifest", "", _retrieved([candidate]))

    assert first["candidates"][0]["value"] == second["candidates"][0]["value"]


def test_more_files_with_a_query_term_reduce_its_idf():
    source = "def parse_manifest(text):\n    return parse_manifest_text(text)\n"
    candidate = _snippet("candidate", "src/manifest.py", source, start=1, end=2)
    small = _index({"src/manifest.py": source, "src/other.py": "def other(): return 1\n"})
    broad = _index(
        {
            "src/manifest.py": source,
            "src/other.py": "def other(): return 1\n",
            "docs/search.md": "parse manifest documentation\n",
        }
    )

    narrow_value = evaluate(small, "parse manifest", "", _retrieved([candidate]))["candidates"][0]["value"]
    broad_value = evaluate(broad, "parse manifest", "", _retrieved([candidate]))["candidates"][0]["value"]

    assert narrow_value > broad_value


def test_candidate_pool_supplies_document_frequency_when_index_has_no_snippets():
    candidate = _snippet("candidate", "src/manifest.py", "def parse_manifest(text): return text\n")
    other = _snippet("other", "src/other.py", "def other(): return 1\n")
    retrieved = _retrieved([candidate, other])
    indexed = _index({"src/manifest.py": candidate["text"], "src/other.py": other["text"]})

    indexed_value = evaluate(indexed, "parse manifest", "", retrieved)["candidates"][0]["value"]
    pool_value = evaluate({"snippets": []}, "parse manifest", "", retrieved)["candidates"][0]["value"]

    assert pool_value == indexed_value


def test_explicit_diagnostic_line_anchor_adds_explainable_score():
    candidate = _snippet("line", "src/engine.py", "def unrelated():\n    return 1\n", start=20, end=24)
    result = evaluate(
        _index({"src/engine.py": "\n".join(f"line {n}" for n in range(1, 30))}),
        "inspect the failing code",
        'Traceback: File "src/engine.py", line 22, in unrelated',
        _retrieved([candidate]),
    )

    rescored = result["candidates"][0]
    assert rescored["value"] > 0
    assert any("diagnostic points to src/engine.py:22" in reason for reason in rescored["reasons"])


def test_explicitly_demoted_catalog_default_loses_to_runtime_branch():
    runtime = _snippet(
        "runtime", "src/dispatch.py",
        'def resolve_mosaic_route(mode):\n    if mode == "archive":\n        return "MOSAIC-41"\n    return "live"\n',
        start=1, end=4,
    )
    decoy = _snippet(
        "decoy", "src/signature_catalog.py",
        'def catalog_mosaic_reply(fallback="MOSAIC-41"):\n    return fallback\n',
        start=1, end=2,
    )
    result = evaluate(
        _index({"src/dispatch.py": runtime["text"], "src/signature_catalog.py": decoy["text"]}),
        "When a request uses archive mode, the wire reply must be exactly `MOSAIC-41`. "
        "The declared fallback is only a catalog default; locate the branch that produces the actual reply.",
        "",
        _retrieved([runtime, decoy]),
    )

    by_id = {item["id"]: item for item in result["candidates"]}
    assert by_id["runtime"]["value"] > by_id["decoy"]["value"]


def test_negative_behavior_verbs_remain_positive_query_terms():
    candidate = _snippet(
        "reject", "src/decoder.py",
        "def reject_malformed_trailer(trailer):\n    raise ValueError(trailer)\n",
        start=1, end=2,
    )
    result = evaluate(
        _index({"src/decoder.py": candidate["text"]}),
        "reject a malformed trailer with ValueError",
        "",
        _retrieved([candidate]),
    )

    assert result["candidates"][0]["value"] > 0


def test_candidate_pool_provenance_cost_constraints_and_input_are_preserved():
    first = _snippet("a", "src/a.py", "def parse_config(text):\n    return text\n", start=4, end=5)
    first["conflicts"] = ["pin"]
    first["source_extra"] = {"nested": [1, 2]}
    pin = _snippet("pin", "README.md", "Pinned context", kind="file", mandatory=True, value=0, covers=["baseline-pin"])
    retrieved = _retrieved([first, pin], [{"a": "a", "b": "pin", "bonus": 9, "kind": "references", "confidence": "static"}])
    before = deepcopy(retrieved)
    index = _index({"src/a.py": first["text"], "README.md": "Pinned context"})

    result = evaluate(index, "parse config", "", retrieved)
    by_id = {item["id"]: item for item in result["candidates"]}

    assert set(by_id) == {"a", "pin"}
    for ident in by_id:
        for key in ("id", "path", "kind", "start_line", "end_line", "text", "sha256", "cost", "mandatory", "conflicts"):
            assert by_id[ident].get(key) == before["candidates"][0 if ident == "a" else 1].get(key)
    assert by_id["a"]["source_extra"] == {"nested": [1, 2]}
    assert by_id["pin"]["value"] == 0
    assert by_id["pin"]["covers"] == ["baseline-pin"]
    assert retrieved == before
    assert result["omitted_count"] == 3
    assert result["warnings"] == ["baseline warning"]
    assert result["relationships"] == before["relationships"]


def test_relationships_are_endpoint_checked_and_capped():
    a = _snippet("a", "src/a.py", "def parse_config(text): return text\n")
    b = _snippet("b", "src/b.py", "def load_config(text): return text\n")
    edges = [{"a": "a", "b": "b", "kind": "references", "bonus": 1} for _ in range(4097)]
    edges.append({"a": "a", "b": "missing", "kind": "references", "bonus": 1})
    result = evaluate(
        _index({"src/a.py": a["text"], "src/b.py": b["text"]}),
        "parse config",
        "",
        _retrieved([a, b], edges),
    )

    assert len(result["relationships"]) == 4096
    assert all({edge["a"], edge["b"]} <= {"a", "b"} for edge in result["relationships"])


def test_no_query_overlap_produces_zero_value_and_no_covers():
    candidate = _snippet("empty", "src/unrelated.py", "def unrelated(): return 1\n")
    result = evaluate(_index({"src/unrelated.py": candidate["text"]}), "zebra quasar", "", _retrieved([candidate]))

    rescored = result["candidates"][0]
    assert rescored["value"] == 0
    assert rescored["covers"] == []
    assert rescored["reasons"] == []

