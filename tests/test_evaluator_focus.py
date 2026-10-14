from __future__ import annotations

import copy

from contextfish.evaluator_focus import EVALUATOR_VERSION, evaluate
from contextfish.evaluator_structure import evaluate as evaluate_structure


def _candidate(
    ident: str,
    kind: str,
    text: str,
    *,
    path: str = "src/cache.py",
    start: int = 1,
    end: int = 4,
    value: int = 120,
    cost: int = 80,
    signature: str = "",
    defined: list[str] | None = None,
    mandatory: bool = False,
    partial: bool = False,
    covers: list[str] | None = None,
    conflicts: list[str] | None = None,
) -> dict:
    result = {
        "id": ident,
        "path": path,
        "start_line": start,
        "end_line": end,
        "text": text,
        "sha256": "file-hash-" + ident,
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


def _retrieved(candidates: list[dict], relationships: list[dict] | None = None, *, context_budget: int | None = None) -> dict:
    result = {
        "candidates": candidates,
        "relationships": list(relationships or []),
        "omitted_count": 2,
        "warnings": ["baseline warning"],
        "scorer": {"version": "baseline.retrieval.v2"},
    }
    if context_budget is not None:
        result["context_budget"] = context_budget
    return result


def _by_id(result: dict, ident: str) -> dict:
    return next(candidate for candidate in result["candidates"] if candidate["id"] == ident)


def _body_and_signature() -> tuple[dict, dict]:
    signature = "def resolve_anchor(value):"
    body = _candidate(
        "body", "function", signature + "\n    return value + 1\n",
        end=2, value=220, cost=80, signature=signature, defined=["resolve_anchor"],
        covers=["resolve_anchor", "resolve", "anchor"], conflicts=["signature"],
    )
    declaration = _candidate(
        "signature", "signature", signature + "\n",
        end=1, value=400, cost=12, signature=signature, defined=["resolve_anchor"],
        covers=["resolve", "anchor"], conflicts=["body"],
    )
    return body, declaration


def test_rare_exact_definition_promotes_affordable_body_and_caps_counterpart_signature() -> None:
    body, signature = _body_and_signature()
    retrieved = _retrieved([signature, body], context_budget=100)
    original = copy.deepcopy(retrieved)
    index = {"snippets": [copy.deepcopy(signature), copy.deepcopy(body)]}

    result = evaluate(index, "Fix `resolve_anchor` so it returns the corrected value.", "", retrieved)

    promoted = _by_id(result, "body")
    compact = _by_id(result, "signature")
    assert promoted["value"] >= 900
    assert compact["covers"] == []
    assert compact["value"] * promoted["cost"] < promoted["value"] * compact["cost"]
    assert result["focus_evaluator"]["focus_active"] is True
    assert result["focus_evaluator"]["task_rare_definition_names"] == {"resolve_anchor": 1}
    assert result["scorer"]["version"] == EVALUATOR_VERSION
    assert result["scorer"]["base_scorer_version"] == "contextfish.evaluator.structure.v1"
    assert retrieved == original


def test_explicit_negation_excludes_a_name_anchor_unless_diagnostics_repeat_it() -> None:
    body, _ = _body_and_signature()
    index = {"snippets": [copy.deepcopy(body)]}
    task = "Do not use `resolve_anchor`; inspect another path."

    excluded = evaluate(index, task, "", _retrieved([copy.deepcopy(body)], context_budget=100))
    restored = evaluate(index, task, "stack frame in resolve_anchor", _retrieved([copy.deepcopy(body)], context_budget=100))

    assert excluded["focus_evaluator"]["focus_active"] is False
    assert excluded["focus_evaluator"]["task_rare_definition_names"] == {}
    assert excluded["focus_evaluator"]["fallback_reason"].startswith("no rare-name")
    assert restored["focus_evaluator"]["focus_active"] is True


def test_unaffordable_focus_falls_back_to_structure_scores_and_keeps_relationships() -> None:
    body, signature = _body_and_signature()
    edge = {"a": "body", "b": "signature", "bonus": 40, "kind": "imports", "confidence": "static"}
    retrieved = _retrieved([body, signature], [edge], context_budget=20)
    baseline = evaluate_structure({"snippets": [body, signature]}, "Fix resolve_anchor", "", retrieved)

    result = evaluate({"snippets": [body, signature]}, "Fix resolve_anchor", "", retrieved)

    assert result["focus_evaluator"]["focus_active"] is False
    assert result["focus_evaluator"]["matching_complete_body_count"] == 1
    assert result["focus_evaluator"]["unaffordable_focus_body_count"] == 1
    assert result["focus_evaluator"]["fallback_reason"] == "all matching complete bodies exceed retrieved context_budget"
    for ident in ("body", "signature"):
        assert _by_id(result, ident)["value"] == _by_id(baseline, ident)["value"]
        assert _by_id(result, ident)["covers"] == _by_id(baseline, ident)["covers"]
    assert result["relationships"] == [edge]


def test_no_precise_anchor_falls_back_without_promoting_generic_body() -> None:
    body, _ = _body_and_signature()
    retrieved = _retrieved([body], context_budget=100)
    baseline = evaluate_structure({"snippets": [body]}, "Handle the behavior in the relevant helper.", "", retrieved)

    result = evaluate({"snippets": [body]}, "Handle the behavior in the relevant helper.", "", retrieved)

    assert result["focus_evaluator"]["focus_active"] is False
    assert result["focus_evaluator"]["fallback_reason"].startswith("no rare-name")
    assert _by_id(result, "body")["value"] == _by_id(baseline, "body")["value"]


def test_exact_assignment_is_source_only_and_comments_do_not_focus() -> None:
    executable = _candidate(
        "executable", "function",
        "def perform_step(value):\n    method = builtin_str(method)\n    return value\n",
        end=3, signature="def perform_step(value):", defined=["perform_step"], cost=70,
    )
    comment = _candidate(
        "comment", "function",
        "def comment_step(value):\n    # method = builtin_str(method)\n    return value\n",
        path="src/comment.py", end=3, signature="def comment_step(value):", defined=["comment_step"], cost=70,
    )
    index = {"snippets": [copy.deepcopy(executable), copy.deepcopy(comment)]}
    task = "Handle the failing path:\nmethod = builtin_str(method)"

    result = evaluate(index, task, "", _retrieved([executable, comment], context_budget=100))

    assert _by_id(result, "executable")["value"] >= 900
    assert _by_id(result, "comment")["value"] == 0
    assert result["focus_evaluator"]["task_assignment_anchors"] == ["method = builtin_str(method)"]
    assert result["focus_evaluator"]["affordable_focus_body_ids"] == ["executable"]


def test_assignment_anchor_requires_ast_equivalence_not_substring_match() -> None:
    body = _candidate(
        "body", "function",
        "def apply_step(value):\n    max_x = 10\n    return max_x\n",
        end=3, signature="def apply_step(value):", defined=["apply_step"], cost=70,
    )
    task = "Handle this case:\nx = 1"

    result = evaluate(
        {"snippets": [body]}, task, "", _retrieved([body], context_budget=100),
    )

    assert result["focus_evaluator"]["task_assignment_anchors"] == ["x = 1"]
    assert result["focus_evaluator"]["focus_active"] is False
    assert result["focus_evaluator"]["matching_complete_body_count"] == 0


def test_assignment_anchor_is_excluded_from_negated_or_stale_task_context() -> None:
    body = _candidate(
        "body", "function",
        "def apply_setting():\n    legacy_mode = True\n    return legacy_mode\n",
        end=3, signature="def apply_setting():", defined=["apply_setting"], cost=70,
    )
    task = "Do not preserve this old setting:\nlegacy_mode = True"

    result = evaluate(
        {"snippets": [body]}, task, "legacy_mode = True", _retrieved([body], context_budget=100),
    )

    assert result["focus_evaluator"]["task_assignment_anchors"] == []
    assert result["focus_evaluator"]["focus_active"] is False
    assert result["focus_evaluator"]["matching_complete_body_count"] == 0


def test_assignment_like_text_in_docstring_is_not_executable_anchor() -> None:
    body = _candidate(
        "body", "function",
        'def document_example():\n    """\n    legacy_mode = True\n    """\n    return None\n',
        end=5, signature="def document_example():", defined=["document_example"], cost=70,
    )
    task = "Handle this case:\nlegacy_mode = True"

    result = evaluate(
        {"snippets": [body]}, task, "", _retrieved([body], context_budget=100),
    )

    assert result["focus_evaluator"]["task_assignment_anchors"] == ["legacy_mode = True"]
    assert result["focus_evaluator"]["focus_active"] is False
    assert result["focus_evaluator"]["matching_complete_body_count"] == 0


def test_focus_covers_are_canonical_and_deduplicated_across_name_and_assignment() -> None:
    signature = "def normalize_alias(payload):"
    candidate = _candidate(
        "normalize", "function",
        signature + "\n    payload = normalize_alias(payload)\n    return payload\n",
        end=3, signature=signature, defined=["normalize_alias"],
        covers=["normalize_alias", "normalize", "alias"],
    )
    index = {"snippets": [copy.deepcopy(candidate)]}
    task = "Check `normalize_alias` exactly:\npayload = normalize_alias(payload)"

    result = evaluate(index, task, "", _retrieved([candidate], context_budget=100))

    covers = _by_id(result, "normalize")["covers"]
    assert covers.count("normalize") == 1
    assert covers.count("alias") == 1
    assert all(not term.startswith(("identifier:", "expression:", "body-", "literal:")) for term in covers)


def test_relationships_keep_trusted_edges_touching_focus_or_source_support_only() -> None:
    body, _ = _body_and_signature()
    helper_signature = "def source_helper(value):"
    source_helper = _candidate(
        "source-helper", "function",
        helper_signature + "\n    if value == 'MOSAIC-41':\n        return value\n    return None\n",
        path="src/helper.py", end=3, signature=helper_signature, defined=["source_helper"], cost=75,
    )
    unrelated_signature = "def unrelated_first(value):"
    unrelated = _candidate(
        "unrelated", "function", unrelated_signature + "\n    return value\n",
        path="src/unrelated.py", end=2, signature=unrelated_signature, defined=["unrelated_first"], cost=40,
    )
    unrelated_2 = _candidate(
        "unrelated-2", "function", "def unrelated_second(value):\n    return value\n",
        path="src/other.py", end=2, signature="def unrelated_second(value):", defined=["unrelated_second"], cost=40,
    )
    edges = [
        {"a": "body", "b": "source-helper", "bonus": 40, "kind": "imports", "confidence": "static"},
        {"a": "source-helper", "b": "unrelated", "bonus": 40, "kind": "test_reference", "confidence": "resolved_import_binding"},
        {"a": "unrelated", "b": "unrelated-2", "bonus": 40, "kind": "references", "confidence": "static"},
        {"a": "body", "b": "unrelated-2", "bonus": 40, "kind": "guessed", "confidence": "static"},
    ]
    candidates = [body, source_helper, unrelated, unrelated_2]
    index = {"snippets": copy.deepcopy(candidates)}
    result = evaluate(index, "Fix `resolve_anchor` when the value is 'MOSAIC-41'.", "", _retrieved(candidates, edges, context_budget=100))

    assert result["relationships"] == edges[:2]
    assert _by_id(result, "source-helper")["value"] <= _by_id(result, "source-helper")["cost"] // 20
    policy = result["focus_evaluator"]["relationship_policy"]
    assert policy["filter_active"] is True
    assert policy["input_count"] == 4 and policy["retained_count"] == 2


def test_declaration_stub_is_not_promoted_as_an_implementation_body() -> None:
    stub = _candidate(
        "stub", "function", "def resolve_anchor(value): ...\n",
        path="src/cache.pyi", end=1, signature="def resolve_anchor(value):", defined=["resolve_anchor"], cost=20,
    )

    result = evaluate({"snippets": [stub]}, "Fix resolve_anchor", "", _retrieved([stub], context_budget=100))

    assert result["focus_evaluator"]["focus_active"] is False
    assert result["focus_evaluator"]["matching_complete_body_count"] == 0


def test_pass_and_ellipsis_only_function_bodies_are_not_promoted() -> None:
    pass_stub = _candidate(
        "pass-stub", "function", "def resolve_anchor(value):\n    pass\n",
        end=2, signature="def resolve_anchor(value):", defined=["resolve_anchor"],
    )
    ellipsis_stub = _candidate(
        "ellipsis-stub", "function", "def resolve_anchor(value):\n    ...\n",
        path="src/other.py", end=2, signature="def resolve_anchor(value):", defined=["resolve_anchor"],
    )

    result = evaluate(
        {"snippets": [pass_stub, ellipsis_stub]},
        "Fix resolve_anchor", "", _retrieved([pass_stub, ellipsis_stub], context_budget=100),
    )

    assert result["focus_evaluator"]["matching_complete_body_count"] == 0
    assert result["focus_evaluator"]["focus_active"] is False


def test_active_evaluator_preserves_candidate_contract_fields_and_mandatory_pin() -> None:
    body, _ = _body_and_signature()
    pin = _candidate(
        "pin", "file", "# pinned contract\n", path="docs/contract.md", end=1,
        value=0, cost=14, mandatory=True, covers=["pin-label"], conflicts=["body"],
    )
    edge = {"a": "body", "b": "pin", "bonus": 40, "kind": "imports", "confidence": "static"}
    retrieved = _retrieved([pin, body], [edge], context_budget=100)
    original = copy.deepcopy(retrieved)
    index = {"snippets": [copy.deepcopy(body), copy.deepcopy(pin)]}

    result = evaluate(index, "Fix resolve_anchor", "", retrieved)

    assert [item["id"] for item in result["candidates"]] == ["pin", "body"]
    assert _by_id(result, "pin") == _by_id(original, "pin")
    for ident in ("body", "pin"):
        before = _by_id(original, ident)
        after = _by_id(result, ident)
        for key in ("id", "path", "start_line", "end_line", "text", "sha256", "kind", "cost", "mandatory", "conflicts"):
            assert after[key] == before[key]
    assert result["relationships"] == [edge]
    assert retrieved == original
    assert result["omitted_count"] == original["omitted_count"]
    assert result["warnings"] == original["warnings"]

