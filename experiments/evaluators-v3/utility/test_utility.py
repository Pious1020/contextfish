import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("utility.py")
spec = importlib.util.spec_from_file_location("contextfish_utility_v3", MODULE_PATH)
utility = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(utility)


def candidate(ident, path, start, end, value=100, **extra):
    return {
        "id": ident,
        "path": path,
        "start_line": start,
        "end_line": end,
        "text": f"source for {ident}",
        "sha256": f"hash-{ident}",
        "kind": "function",
        "cost": 40,
        "mandatory": False,
        "pinned": False,
        "conflicts": [],
        "value": value,
        "covers": [],
        "reasons": [],
        **extra,
    }


def retrieved(*candidates):
    return {
        "candidates": list(candidates),
        "relationships": [{"a": "a", "b": "b", "kind": "calls", "bonus": 2}],
        "scorer": {"name": "baseline"},
    }


def history(task, context_ids, trials, repo="repo-A"):
    return {
        "schema": utility.EVIDENCE_SCHEMA,
        "repo_key": repo,
        "task_key": utility.task_key(task),
        "current_context_ids": list(context_ids),
        "trials": trials,
    }


def trial(task, context_ids, events, trial_id="attempt-1", repo="repo-A"):
    return {
        "trial_id": trial_id,
        "repo_key": repo,
        "task_key": utility.task_key(task),
        "context_ids": list(context_ids),
        "events": events,
    }


def test_string_diagnostics_abstains_and_does_not_mutate_inputs():
    original = retrieved(candidate("a", "pkg/core.py", 1, 10))
    before = repr(original)
    result = utility.evaluate(None, "repair behavior", "TypeError at runtime", original)

    assert result is not original
    assert repr(original) == before
    assert result["candidates"][0]["value"] == 100
    assert result["scorer"]["trajectory_utility"]["abstention_reason"] == (
        "no_valid_same_task_repo_context_evidence"
    )
    assert result["relationships"] == original["relationships"]


def test_read_edit_and_recovered_test_are_ordinal_positive_signals():
    task = "Make parse() retain the final item"
    pack = retrieved(
        candidate("read", "pkg/parse.py", 1, 10, value=20),
        candidate("edit", "pkg/parse.py", 20, 30, value=20),
        candidate("recover", "pkg/parse.py", 40, 50, value=20),
    )
    events = [
        {"kind": "source_read", "candidate_id": "read", "outcome": "completed"},
        {"kind": "source_edit_kept", "candidate_id": "edit", "outcome": "retained"},
        {
            "kind": "test_recovered",
            "candidate_id": "recover",
            "outcome": "failed_to_pass",
            "test_id": "test_final_item",
            "failure_class": "assertion",
        },
    ]
    evidence = history(task, [], [trial(task, [], events)])

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)
    values = {c["id"]: c["value"] for c in result["candidates"]}

    assert values == {"read": 250, "edit": 650, "recover": 900}
    assert result["scorer"]["trajectory_utility"]["matched_trials"] == 1
    assert result["scorer"]["trajectory_utility"]["scored_candidates"] == 3


def test_unread_unjudged_and_failed_only_infrastructure_evidence_are_not_negative_or_positive():
    task = "Handle a streamed response"
    pack = retrieved(
        candidate("unread", "pkg/stream.py", 1, 20, value=333),
        candidate("infra", "pkg/stream.py", 40, 55, value=444),
    )
    events = [
        {
            "kind": "test_failure_reference",
            "candidate_id": "infra",
            "outcome": "failed",
            "test_id": "test_collection",
            "failure_class": "collection",
        }
    ]
    evidence = history(task, [], [trial(task, [], events)])

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)
    values = {c["id"]: c["value"] for c in result["candidates"]}

    assert values == {"unread": 333, "infra": 444}
    assert result["scorer"]["trajectory_utility"]["scored_candidates"] == 0


def test_repo_task_and_condition_context_must_all_match():
    task = "Fix iterator exhaustion"
    pack = retrieved(
        candidate("body", "lib/iter.py", 1, 20, value=120),
        candidate("pin", "lib/types.py", 1, 8, value=600, mandatory=True, pinned=True),
    )
    event = {"kind": "source_edit_kept", "candidate_id": "body", "outcome": "retained"}
    evidence = history(
        task,
        ["pin"],
        [
            trial(task, [], [event], trial_id="wrong-context"),
            trial(task, ["pin"], [event], trial_id="wrong-repo", repo="repo-B"),
            trial("different task", ["pin"], [event], trial_id="wrong-task"),
            trial(task, ["pin"], [event], trial_id="match"),
        ],
    )

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)
    values = {c["id"]: c["value"] for c in result["candidates"]}

    assert values == {"body": 650, "pin": 600}
    assert result["scorer"]["trajectory_utility"]["matched_trials"] == 1
    assert result["candidates"][1]["reasons"] == []


def test_embedded_history_must_match_current_repo_and_context_metadata():
    task = "Fix parser depth"
    pack = retrieved(candidate("body", "lib/parser.py", 4, 20, value=101))
    evidence = history(
        task,
        [],
        [trial(task, [], [
            {"kind": "source_read", "candidate_id": "body", "outcome": "completed"}
        ])],
    )
    result = utility.evaluate(
        None,
        task,
        {"repo_key": "repo-B", "current_context_ids": [], utility.HISTORY_KEY: evidence},
        pack,
    )

    assert result["candidates"][0]["value"] == 101
    assert result["scorer"]["trajectory_utility"]["matched_trials"] == 0


def test_line_scoped_evidence_does_not_bleed_to_adjacent_functions():
    task = "Fix one branch"
    pack = retrieved(
        candidate("first", "lib/routes.py", 10, 19, value=50),
        candidate("second", "lib/routes.py", 20, 29, value=60),
    )
    event = {
        "kind": "source_read",
        "path": "lib/routes.py",
        "start_line": 13,
        "end_line": 15,
        "outcome": "completed",
    }
    evidence = history(task, [], [trial(task, [], [event])])

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)
    values = {c["id"]: c["value"] for c in result["candidates"]}

    assert values == {"first": 250, "second": 60}


def test_source_hash_matching_survives_candidate_id_change_but_needs_exact_hash():
    task = "Repair behavior"
    pack = retrieved(
        candidate("renamed", "pkg/core.py", 1, 10, value=10, sha256="sha-exact"),
        candidate("similar", "pkg/core.py", 20, 30, value=11, sha256="sha-other"),
    )
    event = {
        "kind": "source_edit_kept",
        "source_sha256": "sha-exact",
        "outcome": "retained",
    }
    evidence = history(task, [], [trial(task, [], [event])])

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)
    values = {c["id"]: c["value"] for c in result["candidates"]}

    assert values == {"renamed": 650, "similar": 11}


def test_test_failure_reference_needs_a_product_runtime_or_assertion_diagnostic():
    task = "Return the requested response error type"
    pack = retrieved(candidate("body", "pkg/response.py", 30, 45, value=50))
    evidence = history(
        task,
        [],
        [
            trial(task, [], [
                {
                    "kind": "test_failure_reference",
                    "path": "pkg/response.py",
                    "start_line": 33,
                    "end_line": 35,
                    "outcome": "failed",
                    "test_id": "test_connection_error",
                    "failure_class": "assertion",
                },
                {
                    "kind": "test_failure_reference",
                    "candidate_id": "body",
                    "outcome": "failed",
                    "test_id": "test_connection_error",
                    "failure_class": "runtime",
                },
            ])
        ],
    )

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)

    assert result["candidates"][0]["value"] == 400
    assert result["candidates"][0]["reasons"] == ["trajectory:test_failure_reference"]
    assert result["scorer"]["trajectory_utility"]["matched_events"] == 1


def test_only_value_and_reasons_change_and_all_output_limits_hold():
    task = "Fix duplicate requests"
    first = candidate("a", "pkg/cache.py", 1, 10, value=25, covers=[f"c{i}" for i in range(64)])
    second = candidate("b", "pkg/cache.py", 20, 30, value=90)
    pack = retrieved(first, second)
    before = {c["id"]: dict(c) for c in pack["candidates"]}
    events = [
        {"kind": "source_read", "candidate_id": "a", "outcome": "completed"},
        {"kind": "source_read", "candidate_id": "b", "outcome": "completed"},
    ]
    evidence = history(task, [], [trial(task, [], events)])

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)

    assert len(result["relationships"]) <= 4096
    assert len(result["candidates"][0]["covers"]) == 64
    for after in result["candidates"]:
        old = before[after["id"]]
        for key, value in old.items():
            if key not in {"value", "reasons"}:
                assert after[key] == value
        assert 0 <= after["value"] <= 1000
    assert pack["candidates"] == [first, second]


def test_malformed_evidence_fails_closed_and_duplicate_trials_do_not_make_unseen_events():
    task = "Fix timeouts"
    pack = retrieved(candidate("body", "pkg/network.py", 1, 10, value=777))
    evidence = history(task, [], [trial(task, [], [{"kind": "source_edit_kept", "candidate_id": "missing", "outcome": "retained"}])])
    evidence["trials"].append({"trial_id": "bad", "repo_key": "repo-A", "task_key": task, "context_ids": [], "events": ["not an event"]})

    result = utility.evaluate(None, task, "", pack, trajectory_evidence=evidence)

    assert result["candidates"][0]["value"] == 777
    assert result["scorer"]["trajectory_utility"]["matched_trials"] == 0


def test_invalid_candidate_and_relationship_bounds_are_rejected():
    task = "Fix a parser"
    bad_cover = candidate("a", "pkg/parser.py", 1, 10, covers=[f"x{i}" for i in range(65)])
    try:
        utility.evaluate(None, task, "", retrieved(bad_cover))
    except ValueError as error:
        assert "coverage" in str(error)
    else:
        raise AssertionError("oversized coverage must be rejected")

    too_many_relationships = {
        "candidates": [candidate("a", "pkg/parser.py", 1, 10)],
        "relationships": [{}] * 4097,
        "scorer": {},
    }
    try:
        utility.evaluate(None, task, "", too_many_relationships)
    except ValueError as error:
        assert "4096" in str(error)
    else:
        raise AssertionError("oversized relationship data must be rejected")
