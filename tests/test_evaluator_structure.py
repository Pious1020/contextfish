from __future__ import annotations

import copy

from contextfish.evaluator_structure import EVALUATOR_VERSION, evaluate


def _candidate(
    ident: str,
    kind: str,
    text: str,
    *,
    path: str = "src/cache.py",
    start: int = 1,
    end: int = 4,
    value: int = 100,
    cost: int = 20,
    signature: str = "",
    defined: list[str] | None = None,
    partial: bool = False,
    mandatory: bool = False,
    covers: list[str] | None = None,
    conflicts: list[str] | None = None,
) -> dict:
    result = {
        "id": ident,
        "path": path,
        "start_line": start,
        "end_line": end,
        "text": text,
        "sha256": "file-hash",
        "kind": kind,
        "symbols": list(defined or []),
        "defined_symbols": list(defined or []),
        "value": value,
        "cost": cost,
        "covers": list(covers or []),
        "mandatory": mandatory,
        "reasons": ["baseline lexical match"],
        "conflicts": list(conflicts or []),
    }
    if signature:
        result["signature"] = signature
    if partial:
        result["partial"] = True
    return result


def _retrieved(candidates: list[dict], relationships: list[dict] | None = None) -> dict:
    return {
        "candidates": candidates,
        "relationships": list(relationships or []),
        "omitted_count": 3,
        "warnings": ["baseline warning"],
        "scorer": {"version": "baseline.retrieval.v2"},
    }


def _by_id(result: dict, ident: str) -> dict:
    return next(candidate for candidate in result["candidates"] if candidate["id"] == ident)


def test_exact_task_literal_selects_body_over_cheap_signature() -> None:
    signature = "def read_snapshot(path):"
    candidates = [
        _candidate(
            "signature",
            "signature",
            signature + "\n",
            end=1,
            value=300,
            cost=8,
            signature=signature,
            defined=["read_snapshot"],
            covers=["read", "snapshot"],
        ),
        _candidate(
            "body",
            "function",
            signature + "\n    decoded = json.loads(path.read_text())\n    return decoded['revision']\n",
            end=3,
            value=260,
            cost=90,
            signature=signature,
            defined=["read_snapshot"],
            covers=["read", "snapshot"],
        ),
    ]
    retrieved = _retrieved(candidates)

    result = evaluate(
        {"snippets": []},
        "When the snapshot lacks revision, inspect decoded['revision'] in read_snapshot.",
        "",
        retrieved,
    )

    body = _by_id(result, "body")
    compact = _by_id(result, "signature")
    assert body["value"] > compact["value"]
    assert "revision" in body["covers"]
    assert any("signature is downweighted" in reason for reason in compact["reasons"])
    assert "revision" not in compact["covers"]


def test_unrelated_long_implementation_gets_no_length_bonus() -> None:
    target_signature = "def target_call(value):"
    unrelated_signature = "def unrelated_operation(input_value):"
    unrelated_body = unrelated_signature + "\n" + "".join(
        f"    counter_{i} = offset_{i} + stride_{i}\n" for i in range(180)
    )
    candidates = [
        _candidate(
            "target",
            "function",
            target_signature + "\n    return target_call(value)\n",
            start=1,
            end=2,
            value=80,
            cost=25,
            signature=target_signature,
            defined=["target_call"],
        ),
        _candidate(
            "long-unrelated",
            "function",
            unrelated_body,
            path="src/unrelated.py",
            start=1,
            end=181,
            value=35,
            cost=2100,
            signature=unrelated_signature,
            defined=["unrelated_operation"],
        ),
    ]

    result = evaluate({"snippets": []}, "Inspect target_call(value).", "", _retrieved(candidates))

    target = _by_id(result, "target")
    unrelated = _by_id(result, "long-unrelated")
    assert target["value"] > unrelated["value"]
    assert unrelated["value"] == 35
    assert not any("implementation body" in reason for reason in unrelated["reasons"])


def test_comment_only_expression_does_not_receive_code_evidence_or_coverage() -> None:
    candidates = [
        _candidate(
            "comment",
            "function",
            "def prepare_request(method):\n    # converts via builtin_str(method)\n    return method\n",
            start=1,
            end=3,
            value=120,
            signature="def prepare_request(method):",
            defined=["prepare_request"],
        ),
        _candidate(
            "code",
            "function",
            "def prepare_request(method):\n    method = builtin_str(method)\n    return method\n",
            path="src/real_request.py",
            start=1,
            end=3,
            value=120,
            signature="def prepare_request(method):",
            defined=["prepare_request"],
        ),
        _candidate(
            "docstring",
            "function",
            'def documented(method):\n    """Calls builtin_str(method)."""\n    return method\n',
            path="src/documented.py",
            start=1,
            end=3,
            value=120,
            signature="def documented(method):",
            defined=["documented"],
        ),
    ]

    result = evaluate(
        {"snippets": []},
        "Convert the method before sending; the exact call is builtin_str(method).",
        "",
        _retrieved(candidates),
    )

    comment = _by_id(result, "comment")
    code = _by_id(result, "code")
    assert code["value"] > comment["value"]
    assert "builtin" in code["covers"]
    assert "builtin" not in comment["covers"]
    assert any("comments only" in reason for reason in comment["reasons"])
    docstring = _by_id(result, "docstring")
    assert "builtin" not in docstring["covers"]
    assert any("comments only" in reason for reason in docstring["reasons"])


def test_python_ast_masks_one_line_and_raw_docstrings_but_keeps_runtime_literals() -> None:
    candidates = [
        _candidate(
            "one-line-docstring",
            "function",
            'def documented():\n    "builtin_str(method) MOSAIC-41"\n    return None\n',
            end=3,
            signature="def documented():",
            defined=["documented"],
        ),
        _candidate(
            "raw-docstring",
            "function",
            'def raw_documented():\n    r"""builtin_str(method) MOSAIC-41"""\n    return None\n',
            path="src/raw_documented.py",
            end=3,
            signature="def raw_documented():",
            defined=["raw_documented"],
        ),
        _candidate(
            "runtime-literal",
            "function",
            'def runtime_value():\n    return "MOSAIC-41"\n',
            path="src/runtime_value.py",
            end=2,
            signature="def runtime_value():",
            defined=["runtime_value"],
        ),
    ]

    result = evaluate(
        {"snippets": []},
        "Handle the literal 'MOSAIC-41' and exact call builtin_str(method).",
        "",
        _retrieved(candidates),
    )

    for ident in ("one-line-docstring", "raw-docstring"):
        candidate = _by_id(result, ident)
        assert "mosaic" not in candidate["covers"]
        assert "builtin" not in candidate["covers"]
        assert not any("exact identifier" in reason for reason in candidate["reasons"])
        assert not any("exact literal" in reason for reason in candidate["reasons"])
    runtime = _by_id(result, "runtime-literal")
    assert "mosaic" in runtime["covers"]
    assert any("task literal in executable source" in reason for reason in runtime["reasons"])


def test_partial_python_fallback_suppresses_standalone_raw_string_statement() -> None:
    partial = _candidate(
        "partial-docstring",
        "function",
        '    r"""MOSAIC-41"""\n    return value\n',
        end=2,
        signature="def incomplete():",
        defined=["incomplete"],
        partial=True,
    )

    result = evaluate(
        {"snippets": []},
        "Find the literal 'MOSAIC-41'.",
        "",
        _retrieved([partial]),
    )

    candidate = _by_id(result, "partial-docstring")
    assert "mosaic" not in candidate["covers"]
    assert not any("task literal in executable source" in reason for reason in candidate["reasons"])


def test_query_concept_covers_are_normalized_and_deduplicated_across_channels() -> None:
    candidate = _candidate(
        "overlapping-evidence",
        "function",
        'def normalize_alias(value):\n    payload = "MOSAIC-41"\n    return normalize_alias(value)\n',
        end=3,
        signature="def normalize_alias(value):",
        defined=["normalize_alias"],
        covers=["normalize_alias", "MOSAIC-41", "mosaic"],
    )

    result = evaluate(
        {"snippets": []},
        "Check `normalize_alias` with the literal `MOSAIC-41`.",
        "",
        _retrieved([candidate]),
    )

    covers = _by_id(result, "overlapping-evidence")["covers"]
    assert covers.count("normalize") == 1
    assert covers.count("alias") == 1
    assert covers.count("mosaic") == 1
    assert not any(cover.startswith(("identifier:", "body-", "literal:", "expression:")) for cover in covers)


def test_partial_body_keeps_direct_match_but_receives_less_completeness_credit() -> None:
    signature = "def classify_upload(content):"
    text = signature + "\n    if content == '':\n        return 'empty'\n"
    full = _candidate(
        "full",
        "function",
        text,
        end=3,
        value=150,
        cost=40,
        signature=signature,
        defined=["classify_upload"],
    )
    partial = _candidate(
        "partial",
        "function",
        text,
        path="src/partial_upload.py",
        end=3,
        value=150,
        cost=40,
        signature=signature,
        defined=["classify_upload"],
        partial=True,
    )

    result = evaluate(
        {"snippets": []},
        "Handle the empty upload case in classify_upload when content == ''.",
        "",
        _retrieved([full, partial]),
    )

    assert _by_id(result, "full")["value"] > _by_id(result, "partial")["value"]
    assert any("span is partial" in reason for reason in _by_id(result, "partial")["reasons"])


def test_explicit_signature_request_keeps_signature_when_body_also_matches() -> None:
    signature = "def normalize_window(value):"
    candidates = [
        _candidate(
            "signature",
            "signature",
            signature + "\n",
            end=1,
            value=200,
            cost=8,
            signature=signature,
            defined=["normalize_window"],
        ),
        _candidate(
            "body",
            "function",
            signature + "\n    if value < 0:\n        return 0\n    return value\n",
            end=4,
            value=160,
            cost=40,
            signature=signature,
            defined=["normalize_window"],
        ),
    ]

    result = evaluate(
        {"snippets": []},
        "What is the interface declaration and signature for normalize_window when value < 0?",
        "",
        _retrieved(candidates),
    )

    candidate = _by_id(result, "signature")
    assert candidate["value"] >= 200
    assert not any("signature is downweighted" in reason for reason in candidate["reasons"])


def test_pins_relationships_pool_and_source_provenance_are_preserved_by_deep_copy() -> None:
    pin = _candidate(
        "pin",
        "file",
        "# explicitly supplied contract\n",
        path="docs/contract.md",
        start=1,
        end=1,
        value=0,
        cost=77,
        mandatory=True,
        conflicts=["body"],
    )
    body = _candidate(
        "body",
        "function",
        "def resolve_alias(name):\n    return name.casefold()\n",
        path="src/aliases.py",
        start=1,
        end=2,
        value=80,
        cost=30,
        signature="def resolve_alias(name):",
        defined=["resolve_alias"],
        conflicts=["pin"],
    )
    edge = {"a": "pin", "b": "body", "bonus": 45, "kind": "imports"}
    retrieved = _retrieved([pin, body], [edge])
    original = copy.deepcopy(retrieved)

    result = evaluate({"snippets": []}, "Trace resolve_alias case folding.", "", retrieved)

    assert [candidate["id"] for candidate in result["candidates"]] == ["pin", "body"]
    assert _by_id(result, "pin") == _by_id(original, "pin")
    assert result["relationships"] == original["relationships"]
    assert result["omitted_count"] == original["omitted_count"]
    assert result["warnings"] == original["warnings"]
    assert retrieved == original
    assert _by_id(result, "body")["cost"] == 30
    assert _by_id(result, "body")["text"] == _by_id(original, "body")["text"]
    assert result["scorer"]["version"] == EVALUATOR_VERSION
    assert result["scorer"]["retrieval_version"] == "baseline.retrieval.v2"
    assert result["scorer"]["parameters"]["body_length_bonus"] == 0
    assert result["scorer"]["structure_evaluator"]["version"] == EVALUATOR_VERSION
    assert result["structure_evaluator"]["parameters"]["body_length_bonus"] == 0
