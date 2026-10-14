from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.evaluator_compare import (
    _endpoint_ids,
    _objective_candidate_fingerprint,
    _source_pool_fingerprint,
    _assert_fingerprint_scope,
    _cost_fixed_candidates,
    _fixed_pool_manifest,
    relationship_metrics,
)
from bench.evaluator_fixtures import (
    FIXTURE_SCHEMA,
    freeze_manifest,
    materialize_case,
    materialize_split,
    read_spec,
    validate_freeze_marker,
)
from contextfish.indexer import build_index
from contextfish.tokenizer import TokenCounter
from contextfish.rendering import render_snippet


def test_development_split_is_generated_balanced_and_confirmation_is_sealed():
    spec = read_spec("development")

    assert spec["generated_not_real_heldout"] is True
    assert spec["status"] == "generated-development-training-not-real-heldout"
    assert len(spec["cases"]) == 12
    assert Counter(case["archetype"] for case in spec["cases"]) == {
        "exact_literal_body_vs_signature": 2,
        "misleading_documentation": 2,
        "cpp_caller_header_test_relations": 2,
        "dependency_test_complement": 2,
        "partial_source_window": 2,
        "indirect_behavior_description": 2,
    }
    assert all(case["split"] == "development" for case in spec["cases"])
    with pytest.raises(ValueError, match="sealed"):
        read_spec("confirmation")


def test_partial_window_fixture_keeps_expected_evidence_inside_bounded_span():
    spec = read_spec("development")
    case = next(item for item in spec["cases"] if item["archetype"] == "partial_source_window")
    lines = case["files"]["src/lease_window.py"].splitlines()
    assert case["expected_invariants"]["partial_source_required"] is True
    assert case["budget"] == 2400
    assert len(lines) > 240
    assert lines[237:240] == [
        "    if entry.ttl == 0:",
        "        return now",
        "    return entry.created + entry.ttl",
    ]


def test_generated_repo_materialization_has_reproducible_commit_and_source_hash(tmp_path: Path):
    spec = read_spec("development")
    case = spec["cases"][0]
    left = materialize_case(case, tmp_path / "left")
    right = materialize_case(case, tmp_path / "right")

    assert left["base_commit"] == right["base_commit"]
    assert left["source_sha256"] == right["source_sha256"]
    assert left["file_sha256"] == right["file_sha256"]
    assert (tmp_path / "left" / "src/dispatch.py").read_text() == case["files"]["src/dispatch.py"]


def test_fixed_pool_fingerprint_covers_source_cost_and_constraints_only():
    source = {
        "id": "snippet-a",
        "path": "src/engine.py",
        "kind": "function",
        "start_line": 1,
        "end_line": 2,
        "text": "def run():\n    return 'ok'\n",
        "sha256": "digest-a",
        "symbols": ["run"],
        "partial": False,
        "cost": 17,
        "mandatory": False,
        "conflicts": [],
        "value": 100,
        "covers": ["run"],
    }
    problem = {"candidates": [{"id": "snippet-a", "cost": 17, "mandatory": False, "conflicts": []}]}
    baseline = _source_pool_fingerprint([source], problem)

    changed_objective = {**source, "value": 7, "covers": ["other"]}
    assert _source_pool_fingerprint([changed_objective], problem) == baseline
    changed_cost = {"candidates": [{"id": "snippet-a", "cost": 18, "mandatory": False, "conflicts": []}]}
    assert _source_pool_fingerprint([source], changed_cost) != baseline
    changed_conflict = {"candidates": [{"id": "snippet-a", "cost": 17, "mandatory": False, "conflicts": ["snippet-b"]}]}
    assert _source_pool_fingerprint([source], changed_conflict) != baseline
    with pytest.raises(ValueError, match="candidate IDs"):
        _source_pool_fingerprint([source], {"candidates": []})


def test_objective_fingerprint_matches_pack_json_canonicalization_with_unicode():
    problem = {
        "schema": "contextfish.select.v1",
        "selector": "greedy",
        "budget": 100,
        "limits": {"max_nodes": 20},
        "candidates": [{"id": "a", "value": 10, "covers": ["naïve"]}],
        "relationships": [],
    }
    expected = json.dumps(
        {key: value for key, value in problem.items() if key not in {"selector", "limits"}},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    import hashlib

    packed = {
        "selection_problem": problem,
        "candidate_problem_sha256": hashlib.sha256(expected).hexdigest(),
    }
    assert _objective_candidate_fingerprint(packed) == packed["candidate_problem_sha256"]


def test_missing_relationship_endpoints_are_recorded_as_availability_ceiling():
    result = relationship_metrics(
        selected=[],
        base_candidates=[],
        problem={"relationships": []},
        expectations=[{
            "id": "caller-to-header",
            "kind": "references",
            "a": {"path": "src/writer.cpp", "symbol": "append_delta"},
            "b": {"path": "include/delta.hpp", "symbol": "flush_delta"},
        }],
    )

    assert result["requirement_count"] == 1
    assert result["matched_count"] == 0
    assert result["requirements"][0]["endpoints_available_in_fixed_pool"] is False
    assert result["requirements"][0]["matched"] is False


def test_relationship_credit_requires_edge_and_both_selected_endpoints():
    candidates = [
        {"id": "caller", "path": "src/writer.cpp", "defined_symbols": ["append_delta"], "symbols": ["append_delta"], "text": "append_delta"},
        {"id": "decl", "path": "include/delta.hpp", "defined_symbols": ["flush_delta"], "symbols": ["flush_delta"], "text": "flush_delta"},
    ]
    expectation = [{
        "id": "caller-to-header",
        "kind": "references",
        "a": {"path": "src/writer.cpp", "symbol": "append_delta"},
        "b": {"path": "include/delta.hpp", "symbol": "flush_delta"},
    }]
    no_edge = relationship_metrics(
        selected=candidates,
        base_candidates=candidates,
        problem={"relationships": []},
        expectations=expectation,
    )
    assert no_edge["requirements"][0]["endpoints_available_in_fixed_pool"] is True
    assert no_edge["requirements"][0]["both_endpoints_selected"] is True
    assert no_edge["matched_count"] == 0

    linked = relationship_metrics(
        selected=candidates,
        base_candidates=candidates,
        problem={"relationships": [{"a": "caller", "b": "decl", "kind": "references"}]},
        expectations=expectation,
    )
    assert linked["matched_count"] == 1
    assert linked["recall"] == 1.0


def test_relationship_endpoints_use_exact_python_and_cpp_definitions_not_mentions(tmp_path: Path):
    repo = tmp_path / "endpoint-fixture"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Contextfish Test"], check=True)
    sources = {
        "src/service.py": '''def download():
    """The word load here is only documentation."""
    return 1
''',
        "src/service.cpp": (
            "int download() {\n"
            "    // load is a comment, not an endpoint definition\n"
            "    return 1;\n"
            "}\n"
        ),
    }
    for rel, content in sources.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "--all"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "fixture"], check=True)
    index = build_index(repo)
    candidates = index["snippets"]

    for path in sources:
        definition = next(
            item for item in candidates
            if item["path"] == path and "download" in item.get("defined_symbols", [])
        )
        assert "load" in definition["text"]  # the regression text contains the misleading mention
        matches = _endpoint_ids(candidates, {"path": path, "symbol": "download"})
        assert definition["id"] in matches
        assert all(
            item["id"] in matches
            for item in candidates
            if item["path"] == path and "download" in item.get("defined_symbols", [])
        )
        assert _endpoint_ids(candidates, {"path": path, "symbol": "load"}) == set()


def test_endpoint_substrings_and_unparsed_comment_symbols_are_not_definitions():
    candidates = [
        {
            "id": "download-definition",
            "path": "src/service.py",
            "kind": "function",
            "defined_symbols": ["download"],
            "symbols": ["download"],
            "text": "def download(): pass",
        },
        {
            "id": "comment-mention",
            "path": "src/service.py",
            "kind": "fallback",
            "defined_symbols": [],
            "symbols": ["load"],
            "text": "# load is mentioned here",
        },
    ]
    assert _endpoint_ids(candidates, {"path": "src/service.py", "symbol": "load"}) == set()


def test_custom_spec_dir_materializes_development_and_freezes_selected_roster(tmp_path: Path):
    spec_dir = tmp_path / "round2-specs"
    spec_dir.mkdir()
    development = {
        "schema": FIXTURE_SCHEMA,
        "split": "development",
        "suite": "temporary-spec-dir-test",
        "status": "generated-development-training-not-real-heldout",
        "generated_not_real_heldout": True,
        "cases": [{
            "id": "custom-dev-01",
            "split": "development",
            "archetype": "temporary",
            "files": {"src/example.py": "def target():\n    return 'ok'\n"},
            "task": "Inspect target.",
            "diagnostics": "",
            "budget": 128,
            "evidence": [],
            "negative_evidence": [],
            "relationship_pairs": [],
            "expected_invariants": {},
        }],
    }
    # This is a temporary marker fixture, not either generated confirmation
    # artifact. The real sealed file is never opened by this test.
    confirmation = {
        "schema": FIXTURE_SCHEMA,
        "split": "confirmation",
        "suite": "temporary-spec-dir-test",
        "generated_not_real_heldout": True,
        "cases": [{"id": "custom-confirm-01"}],
    }
    (spec_dir / "development.cases.json").write_text(json.dumps(development), encoding="utf-8")
    (spec_dir / "confirmation.sealed.json").write_text(json.dumps(confirmation), encoding="utf-8")

    materialized = materialize_split("development", tmp_path / "materialized", spec_dir=spec_dir)
    assert [case["id"] for case in materialized] == ["custom-dev-01"]
    assert materialized[0]["split"] == "development"

    marker_path = tmp_path / "freeze.json"
    marker = freeze_manifest(
        marker_path,
        evaluators=["baseline", "structure", "focus"],
        selectors=["greedy", "beam"],
        retrievers=["baseline", "bm25-global"],
        spec_dir=spec_dir,
    )
    assert marker["spec_dir"] == str(spec_dir.resolve())
    assert marker["development_ids"] == ["custom-dev-01"]
    assert marker["confirmation_ids"] == ["custom-confirm-01"]
    assert marker["retrievers"] == ["baseline", "bm25-global"]
    assert validate_freeze_marker(marker_path, spec_dir=spec_dir) == marker

    with pytest.raises(ValueError, match="selected fixture spec directory"):
        validate_freeze_marker(marker_path, spec_dir=tmp_path / "other-specs")

    development["cases"][0]["task"] = "Changed after freeze."
    (spec_dir / "development.cases.json").write_text(json.dumps(development), encoding="utf-8")
    with pytest.raises(ValueError, match="development fixture source/evidence changed"):
        validate_freeze_marker(marker_path, spec_dir=spec_dir)


def test_fixed_pool_and_objective_fingerprints_are_scoped_by_retriever():
    pool_hashes: dict[tuple[str, ...], str] = {}
    _assert_fingerprint_scope(pool_hashes, ("baseline", "case-a"), "pool-1", "pool changed")
    _assert_fingerprint_scope(pool_hashes, ("bm25-global", "case-a"), "pool-2", "pool changed")
    _assert_fingerprint_scope(pool_hashes, ("baseline", "case-a"), "pool-1", "pool changed")
    with pytest.raises(ValueError, match="pool changed"):
        _assert_fingerprint_scope(pool_hashes, ("baseline", "case-a"), "pool-3", "pool changed")

    objectives: dict[tuple[str, ...], str] = {}
    _assert_fingerprint_scope(objectives, ("baseline", "case-a", "baseline"), "obj-a", "objective changed")
    _assert_fingerprint_scope(objectives, ("baseline", "case-a", "structure"), "obj-b", "objective changed")
    _assert_fingerprint_scope(objectives, ("baseline", "case-a", "focus"), "obj-c", "objective changed")
    _assert_fingerprint_scope(objectives, ("bm25-global", "case-a", "baseline"), "obj-d", "objective changed")
    _assert_fingerprint_scope(objectives, ("baseline", "case-a", "baseline"), "obj-a", "objective changed")
    with pytest.raises(ValueError, match="objective changed"):
        _assert_fingerprint_scope(objectives, ("baseline", "case-a", "baseline"), "obj-z", "objective changed")


def test_prefrozen_pool_manifest_records_cost_source_policy_and_retrieval_time():
    candidate = {
        "id": "snippet-1",
        "path": "src/example.py",
        "start_line": 1,
        "end_line": 2,
        "text": "def target():\n    return 'ok'\n",
        "sha256": "source-digest",
        "kind": "function",
        "symbols": ["target"],
        "partial": False,
        "mandatory": False,
        "conflicts": [],
    }
    task = {"id": "case-a", "budget": 100}
    counter = TokenCounter()
    costed = _cost_fixed_candidates([candidate], 100, counter)
    manifest = _fixed_pool_manifest(
        task,
        "bm25-global",
        {"retrieval_policy": {"name": "bm25-global", "version": "test-v1"}},
        costed,
        0.125,
    )

    assert manifest["task_id"] == "case-a"
    assert manifest["retriever"] == "bm25-global"
    assert manifest["retrieval_seconds"] == 0.125
    assert manifest["candidate_count"] == 1
    assert manifest["candidate_pool_sha256"]
    assert manifest["candidates"][0]["text"] == candidate["text"]
    assert manifest["candidates"][0]["cost"] == max(1, counter.count(render_snippet(candidate)) + 2)

