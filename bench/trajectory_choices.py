"""Extract exposed-choice behavior; never execute trajectory commands.

Features use only the issue, search, returned paths and preceding exposure.
The next action supplies a label, never a feature. OTHER is a real alternative.
This target is observed source choice, not causal context utility.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
import posixpath
import re
import shlex

FEATURES = (
    "other", "reciprocal_rank", "rank_fraction", "log_candidates", "log_matches",
    "query_path_overlap", "issue_path_overlap", "query_basename_overlap", "issue_basename_overlap",
    "exact_query_basename", "path_length", "path_depth", "python", "test", "docs", "config",
    "prior_reads", "prior_searches", "query_terms", "step", "filename_search", "path_in_issue",
)
MUSE_REPOS = {"django__django", "psf__requests", "pytest-dev__pytest", "more-itertools__more-itertools"}


def repository(instance):
    return instance.rsplit("-", 1)[0]


def split_for_repo(repo):
    bucket = int(sha256(("contextfish-choice-v1:" + repo).encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 7 else "validation" if bucket == 7 else "test"


def terms(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return set(re.findall(r"[a-z][a-z0-9]{1,}", text.casefold().replace("_", " ")))


def command(text):
    blocks = re.findall(r"```(?:bash|sh|shell)?\s*\n(.*?)```", text, re.S)
    if len(blocks) != 1:
        return None
    raw = blocks[0].strip()
    if "\n" in raw or any(x in raw for x in ("&&", "||", ";", "|", "`", "$(")):
        return None
    try:
        return shlex.split(raw) or None
    except ValueError:
        return None


def normalize(path, root, cwd):
    if not path or "\x00" in path:
        return None
    full = posixpath.normpath(path if path.startswith("/") else posixpath.join(cwd, path))
    prefix = posixpath.normpath(root).rstrip("/") + "/"
    if not full.startswith(prefix):
        return None
    return full[len(prefix):]


def candidates(output, root, cwd):
    result, seen = [], set()
    for line in output.splitlines():
        match = re.fullmatch(r"\s*([^\s:()]+?)(?:\s+\((\d+) matches?\))?:?\s*", line)
        if not match:
            continue
        raw = match.group(1)
        if "/" not in raw and "." not in raw and raw not in ("Makefile", "Dockerfile"):
            continue
        path = normalize(raw, root, cwd)
        if path and path not in seen:
            seen.add(path)
            result.append((path, int(match.group(2) or 1)))
    return result


def vector(path, rank, count, matches, query, issue, reads, exposures, step, tool, prepared=None):
    q, task = prepared if prepared is not None else (terms(query), terms(issue))
    basename = posixpath.basename(path or "")
    p, b = terms(path or ""), terms(basename)
    is_other = path is None
    overlap = lambda a, b: len(a & b) / max(1, len(a))
    return [float(is_other), 0 if is_other else 1/(rank+1), 0 if is_other else rank/max(1,count),
            math.log1p(count), math.log1p(matches), overlap(q,p), overlap(task,p), overlap(q,b), overlap(task,b),
            float(bool(path) and (query.strip('"\'') == basename or query.strip('"\'') == posixpath.splitext(basename)[0])),
            math.log1p(len(path or "")), (path or "").count("/")/20, float(basename.endswith((".py", ".pyi"))),
            float(bool(re.search(r"(^|/)(tests?(/|_)|testing/)", path or ""))),
            float(bool(re.search(r"(^|/)(docs?|documentation)/", path or ""))),
            float(basename.endswith((".toml", ".cfg", ".ini", ".yaml", ".yml", ".json"))),
            math.log1p(reads.get(path,0)), math.log1p(exposures.get(path,0)), math.log1p(len(q)),
            math.log1p(step), float(tool in ("find_file", "glob")), float(bool(path) and path in issue)]


def decision(instance, policy, query, issue, exposed, chosen, reads, exposures, step, tool):
    paths = [p for p, _ in exposed]
    selected = set(chosen) & set(paths)
    prepared = terms(query), terms(issue)
    features = [vector(path, i, len(paths), n, query, issue, reads, exposures, step, tool, prepared) for i,(path,n) in enumerate(exposed)]
    features.append(vector(None, len(paths), len(paths), 0, query, issue, reads, exposures, step, tool, prepared))
    labels = [int(path in selected) for path in paths] + [int(not selected)]
    # Deduplicate identical observed states/choices across repeated trajectories.
    key = json.dumps([instance, policy, query, paths, features, labels], separators=(",", ":"))
    return {"id": sha256(key.encode()).hexdigest(), "instance": instance, "repo": repository(instance),
            "policy": policy, "split": split_for_repo(repository(instance)), "paths": paths + [None],
            "x": features, "y": labels, "tool": tool}


def extract(row, include_text=False):
    instance = row["instance_id"]
    if repository(instance) in MUSE_REPOS:
        return [], {"excluded_muse_repo": 1}
    trajectory = row["trajectory"]
    if isinstance(trajectory, str):
        try:
            trajectory = json.loads(trajectory)
        except (json.JSONDecodeError, TypeError):
            return [], {"invalid_trajectory": 1}
    if not isinstance(trajectory, list):
        return [], {"invalid_trajectory": 1}
    issue = next((m.get("text") or "" for m in trajectory if m.get("role") == "user"), "").split("\nINSTRUCTIONS:",1)[0]
    issue = issue[:40000]
    root = cwd = None
    reads, exposures, counts = Counter(), Counter(), Counter(trajectories=1)
    results = []
    for i, message in enumerate(trajectory):
        text = message.get("text") or ""
        if message.get("role") == "user":
            location = re.search(r"\(Current directory: ([^\n)]+)\)", text)
            if location:
                cwd = location.group(1)
                if root is None:
                    root = cwd
            continue
        if message.get("role") not in ("ai", "assistant") or root is None:
            continue
        action = command(text)
        if not action:
            continue
        if action[0] == "open" and len(action)>1:
            path = normalize(action[1], root, cwd)
            if path:
                reads[path] += 1
        if action[0] not in ("find_file", "search_dir") or len(action)<2:
            continue
        counts["searches"] += 1
        if i+1 >= len(trajectory) or trajectory[i+1].get("role") != "user":
            counts["missing_observation"] += 1
            continue
        exposed = candidates(trajectory[i+1].get("text") or "", root, cwd)
        if not exposed or len(exposed)>64:
            counts["empty_or_oversize_pool"] += 1
            continue
        next_message = next((m for m in trajectory[i+2:] if m.get("role") in ("ai", "assistant")), None)
        following = command(next_message.get("text") or "") if next_message else None
        if following is None:
            exposures.update(p for p,_ in exposed)
            counts["censored_or_unparsed_next_action"] += 1
            continue
        chosen = []
        if following[0] == "open" and len(following)>1:
            # The search command did not change cwd. No future observations
            # or source edits are used to normalize its next read label.
            path = normalize(following[1], root, cwd)
            if path:
                chosen.append(path)
        choice = decision(instance, row["model_name"], action[1], issue, exposed, chosen, reads, exposures, i, action[0])
        if include_text:
            # Checkpoint-time inputs only. Neither the next action nor its
            # returned source text enters these text encoder inputs.
            choice.update(task_text=issue, query_text=action[1])
        results.append(choice)
        exposures.update(p for p,_ in exposed)
        counts["decisions"] += 1
    return results, dict(counts)
