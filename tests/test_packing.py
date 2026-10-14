import json
import subprocess

import pytest

from contextfish.cli import main
from contextfish.packing import pack
from contextfish.rendering import render
from contextfish.tokenizer import TokenCounter


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "parser.py").write_text('''import json

def parse_count(value):
    """Parse counts from configuration, allowing zero."""
    return int(value) if value else None

def unrelated_report(value):
    return json.dumps({"report": value})
''')
    (tmp_path / "test_parser.py").write_text('''from parser import parse_count

def test_zero_count():
    assert parse_count(0) == 0
''')
    (tmp_path / "AGENTS.md").write_text("Preserve zero counts when parsing configuration.\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    return tmp_path


@pytest.mark.parametrize("selector", ["rank", "greedy", "beam"])
@pytest.mark.parametrize("budget", [60, 120, 240, 600])
def test_complete_rendered_budget(repo, selector, budget):
    result = pack(repo, "parse_count incorrectly returns None for zero counts", budget, selector)
    assert result["tokens"] == TokenCounter(result["tokenizer"]).count(result["text"])
    assert result["tokens"] <= budget
    assert "parse_count incorrectly" not in result["text"]
    ranges = {}
    for s in result["selected"]:
        for old in ranges.setdefault(s["path"], []):
            assert s["end_line"] < old[0] or s["start_line"] > old[1]
        ranges[s["path"]].append((s["start_line"], s["end_line"]))


def test_pins_exact_minimum_and_untracked(repo):
    (repo / "notes.md").write_text("Zero is a valid count.\n")
    result = pack(repo, "zero count", 800, pins=["notes.md", "AGENTS.md"])
    mandatory = [s for s in result["selected"] if s["mandatory"]]
    assert {s["path"] for s in mandatory} == {"notes.md", "AGENTS.md"}
    minimum = TokenCounter().count(render(mandatory))
    exact = pack(repo, "zero count", minimum, pins=["notes.md", "AGENTS.md"])
    assert exact["tokens"] == minimum
    with pytest.raises(ValueError, match=f"minimum required is {minimum}"):
        pack(repo, "zero count", minimum - 1, pins=["notes.md", "AGENTS.md"])


def test_missing_pin_explicit_error(repo):
    with pytest.raises(ValueError, match="pinned"):
        pack(repo, "zero count", 800, pins=["missing.py"])


def test_task_changes_selection_and_beam_keeps_incumbent(repo):
    task = "parse_count(0) returns None"
    greedy = pack(repo, task, 180, "greedy")
    beam = pack(repo, task, 180, "beam")
    assert beam["score"] >= greedy["score"]
    assert any("parse_count" in s["text"] for s in greedy["selected"])
    other = pack(repo, "unrelated_report json dumps", 150)
    assert any("unrelated_report" in s["text"] for s in other["selected"])
    assert {s["id"] for s in other["selected"]} != {s["id"] for s in greedy["selected"]}


def test_selector_comparison_uses_identical_candidate_problem(repo):
    results = [pack(repo, "parse_count(0) returns None", 180, selector)
               for selector in ("rank", "greedy", "beam")]
    assert len({r["candidate_problem_sha256"] for r in results}) == 1
    assert len({r["selection_problem_sha256"] for r in results}) == 3
    assert len({r["tokenizer"]["encoding"] for r in results}) == 1
    assert results[2]["score"] >= results[1]["score"]
    assert all(r["tokens"] <= 180 for r in results)


def test_edit_refreshes_source(repo):
    before = pack(repo, "parse_count", 800)
    path = repo / "parser.py"
    path.write_text(path.read_text().replace("if value else", "if value is not None else"))
    after = pack(repo, "parse_count", 800)
    a = next(s for s in after["selected"] if "value is not None" in s["text"])
    assert a["sha256"] not in {s["sha256"] for s in before["selected"]}


def test_final_render_corrects_underestimated_cost(repo, monkeypatch):
    import contextfish.packing as packing
    monkeypatch.setattr(packing, "render_snippet", lambda s: "short")
    result = packing.pack(repo, "parse_count returns None for zero counts", 90)
    assert result["stats"]["removed_for_budget"]
    assert result["tokens"] == TokenCounter().count(result["text"]) <= 90


def test_concurrent_source_change_retries(repo, monkeypatch):
    import contextfish.packing as packing
    original = packing.verify_sources
    calls = []

    def verify(root, snippets):
        calls.append(True)
        if len(calls) == 1:
            path = repo / "parser.py"
            path.write_text(path.read_text().replace("if value else", "if value is not None else"))
        original(root, snippets)

    monkeypatch.setattr(packing, "verify_sources", verify)
    result = packing.pack(repo, "parse_count zero counts", 800)
    assert result["stats"]["source_retries"] == 1
    assert any("value is not None" in s["text"] for s in result["selected"])


def test_cli_json_and_error(repo, tmp_path, capsys):
    output = tmp_path / "pack.json"
    assert main(["pack", "--repo", str(repo), "--task", "parse_count", "--budget", "500", "--format", "json", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["schema"] == "contextfish.pack.v1"
    assert main(["pack", "--repo", str(repo), "--task", "parse_count", "--budget", "1", "--pin", "AGENTS.md"]) == 2
    assert "minimum required" in capsys.readouterr().err
