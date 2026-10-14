"""Contracts for observational choices, exposure, censoring and split isolation."""
from collections import Counter
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("trajectory_choices", Path(__file__).parents[1] / "bench/trajectory_choices.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def trajectory(next_action='open /repo/pkg/b.py', tail=()):
    return {"instance_id": "example__repo-12", "model_name": "teacher",
            "trajectory": [
                {"role": "user", "text": "Fix the validator\n(Current directory: /repo)"},
                {"role": "ai", "text": '```\nsearch_dir "validator"\n```'},
                {"role": "user", "text": '/repo/pkg/a.py (3 matches)\n/repo/pkg/b.py (2 matches)\n(Current directory: /repo)'},
                *([{"role": "ai", "text": f'```\n{next_action}\n```'}] if next_action else []), *tail]}


def test_future_action_changes_labels_only():
    a, _ = mod.extract(trajectory('open /repo/pkg/a.py'))
    b, _ = mod.extract(trajectory('open /repo/pkg/b.py'))
    assert a[0]["x"] == b[0]["x"]
    assert a[0]["y"] == [1, 0, 0]
    assert b[0]["y"] == [0, 1, 0]


def test_missing_and_unparsed_future_are_censored_not_other():
    for action in (None, 'open a.py && open b.py'):
        choices, counts = mod.extract(trajectory(action))
        assert not choices
        assert counts["censored_or_unparsed_next_action"] == 1


def test_other_and_unexposed_open_are_real_alternatives():
    for action in ('ls', 'open /repo/elsewhere.py'):
        choices, _ = mod.extract(trajectory(action))
        assert choices[0]["y"] == [0, 0, 1]


def test_paths_cannot_escape_workspace_or_smuggle_commands():
    assert mod.normalize('../../etc/passwd', '/repo', '/repo/pkg') is None
    assert mod.normalize('/repo-other/file.py', '/repo', '/repo') is None
    assert mod.candidates('/etc/passwd\n/repo/a.py\n/repo/a.py (9 matches)\n/repo/b.py:', '/repo', '/repo') == [('a.py', 1), ('b.py', 1)]
    assert mod.command('```\nopen a.py; rm -rf /\n```') is None
    assert mod.command('```\n\n```') is None


def test_repo_split_groups_issues_and_replicates():
    assert mod.repository('example__repo-12') == mod.repository('example__repo-13')
    assert mod.split_for_repo('example__repo') == mod.split_for_repo(mod.repository('example__repo-999'))
    row = trajectory()
    assert mod.extract(row)[0][0]["id"] == mod.extract(row)[0][0]["id"]
    row["instance_id"] = 'psf__requests-123'
    assert mod.extract(row) == ([], {"excluded_muse_repo": 1})


def test_exposure_survives_an_unparsed_followup():
    row = trajectory('echo a; echo b', tail=[
        {"role": "user", "text": '(Current directory: /repo)'},
        {"role": "ai", "text": '```\nsearch_dir "validator"\n```'},
        {"role": "user", "text": '/repo/pkg/a.py\n/repo/pkg/b.py'},
        {"role": "ai", "text": '```\nopen pkg/b.py\n```'},
    ])
    choices, counts = mod.extract(row)
    assert len(choices) == 1
    assert counts["searches"] == 2
    assert choices[0]["x"][0][mod.FEATURES.index('prior_searches')] > 0


def test_feature_width_and_no_future_patch_inputs():
    row = trajectory()
    first, _ = mod.extract(row)
    row.update(generated_patch='secret', target=True, eval_logs='secret')
    second, _ = mod.extract(row)
    assert first == second
    assert all(len(x) == len(mod.FEATURES) for x in first[0]["x"])
