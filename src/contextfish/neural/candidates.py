"""Shared, source-verified Python candidate pool for all v2 selectors.

Lexical values rank retrieval candidates only. They are never neural utility
labels. Structural links retain the indexer's explicitly qualified confidence.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import subprocess
import time

import tiktoken

from contextfish.indexer import build_index
from contextfish.retrieval import retrieve, _trusted_relationship, RETRIEVAL_VERSION
from .contract import Position, SourceSpan, digest, render, text_hash

CANDIDATE_VERSION = "contextfish.python-candidates.v2.1"
ENCODING = tiktoken.get_encoding("cl100k_base")


def candidates(workspace, task, query, feedback="", *, limit=32, budget=1500):
    if not 0 <= limit <= 32:
        raise ValueError("Candidate pool must contain at most 32 source spans")
    started = time.perf_counter()
    root = Path(workspace).resolve()
    untracked = subprocess.run(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
                               check=True, capture_output=True).stdout.split(b"\0")
    paths = [p.decode("utf-8") for p in untracked if p.endswith(b".py")]
    if len(paths) > 5000:
        raise ValueError("Untracked Python source enumeration ceiling exceeded")
    index = build_index(root, include_paths=paths)
    python = {**index, "snippets": [s for s in index["snippets"] if s["path"].endswith(".py")]}
    retrieved = retrieve(python, task + "\n" + query, diagnostics=feedback, limit=128)
    by_id = {s["id"]: s for s in python["snippets"]}
    lexical = {s["id"]: float(s["value"]) for s in retrieved["candidates"]}
    # Plain exact identifiers count too, including names without underscores.
    names = set(re.findall(r"[A-Za-z_]\w*", task + "\n" + query))
    exact = {s["id"] for s in python["snippets"] if s.get("kind") in {"function", "method"}
             and str(s.get("qualified_name", "")).split(".")[-1] in names}
    seeds = set(lexical) | exact
    trusted = [edge for edge in index["relationships"] if _trusted_relationship(edge) and edge["a"] in by_id and edge["b"] in by_id]
    # Exactly one hop; do not recursively expand the growing set.
    neighbors = {edge[end] for edge in trusted if edge["a"] in seeds or edge["b"] in seeds for end in ("a", "b")}
    seeds |= neighbors
    # Whole files are choices only when affordable, not an additive aggregation
    # of their potentially overlapping snippets.
    seeds |= {s["id"] for s in python["snippets"] if s["kind"] == "file"}
    proposed = []
    origins = {}
    for identifier in sorted(seeds):
        s = by_id[identifier]
        kind = s["kind"]
        if kind not in {"file", "function", "method", "fallback", "text"} or not s["text"]:
            continue
        complete = kind in {"file", "function", "method"} and not s.get("partial", False)
        span_kind = kind if complete else "range"
        if complete and kind != "file" and (s["path"].startswith("tests/") or Path(s["path"]).name.startswith("test_")):
            span_kind = "test"
        source = SourceSpan(identifier, s["path"], s["start_line"], s["end_line"], s["text"],
                            s["sha256"], text_hash(s["text"]), kind=span_kind, complete=complete)
        score = lexical.get(identifier, 0.) + (1000. if identifier in exact else 0.)
        if len(ENCODING.encode(render((source,)), disallowed_special=())) <= budget:
            proposed.append((score, source))
            origins[identifier] = identifier
        elif kind != "file":
            # Long bodies remain eligible as explicitly partial original ranges.
            # Forty-line windows overlap by ten lines; constraints prevent their
            # overlapping delivery. Narrow further only when necessary.
            lines = s["text"].splitlines(keepends=True)
            for offset in range(0, len(lines), 30):
                count = min(40, len(lines) - offset)
                while count > 0:
                    text = "".join(lines[offset:offset + count])
                    start = s["start_line"] + offset
                    part = SourceSpan(f"{identifier}-w{offset}-{count}", s["path"], start, start + count - 1,
                                      text, s["sha256"], text_hash(text), kind="range", complete=False)
                    if len(ENCODING.encode(render((part,)), disallowed_special=())) <= budget:
                        overlap = len(names & set(re.findall(r"[A-Za-z_]\w*", text)))
                        proposed.append((score + overlap, part))
                        origins[part.id] = identifier
                        break
                    count //= 2
    # Choose exact definitions first, then file-balanced lexical passes.
    ordered = sorted(proposed, key=lambda item: (-item[0], item[1].path, item[1].start_line, item[1].id))
    selected, seen_ranges, per_file = [], set(), {}
    while ordered and len(selected) < limit:
        deferred = []
        for score, source in ordered:
            key = (source.path, source.start_line, source.end_line, source.span_sha256)
            if key in seen_ranges:
                continue
            if per_file.get(source.path, 0) > len(selected) // max(1, len({s.path for _, s in ordered})) and source.id not in exact:
                deferred.append((score, source))
                continue
            selected.append((score, source))
            seen_ranges.add(key)
            per_file[source.path] = per_file.get(source.path, 0) + 1
            if len(selected) == limit:
                break
        if len(deferred) == len(ordered):
            # All remaining candidates belong to represented files; continue the
            # next balanced pass without inventing evidence from another file.
            score, source = deferred.pop(0)
            selected.append((score, source))
            seen_ranges.add((source.path, source.start_line, source.end_line, source.span_sha256))
            per_file[source.path] = per_file.get(source.path, 0) + 1
        ordered = deferred
    links = {}
    for _, source in selected:
        origin = origins[source.id]
        linked = {e["b"] if e["a"] == origin else e["a"] for e in trusted if origin in {e["a"], e["b"]}}
        links[source.id] = tuple(s.id for _, s in selected if origins[s.id] in linked and s.id != source.id)
    sources = tuple(replace(s, edges=links[s.id], edges_known=False) for _, s in selected)
    # edges_known remains false: a few resolved edges do not imply completeness
    # of a Python call graph, especially with dynamic names and parse failures.
    metadata = {"version": CANDIDATE_VERSION, "retrieval_version": RETRIEVAL_VERSION,
                "indexer_version": index["indexer_version"], "source_snapshot_sha256": digest({p: v["sha256"] for p, v in index["files"].items()}),
                "lexical_values": {s.id: score for score, s in selected}, "warnings": retrieved["warnings"],
                "relationship_semantics": "one-hop qualified static/syntax links; unknown dynamic edges remain unknown",
                "candidate_recall": "not measured by this runtime; requires separate admissible-evidence annotations",
                "seconds": time.perf_counter() - started}
    return sources, metadata


def position_from_request(workspace, task, query, request, *, continuation_policy, feedback="", decision_index=0,
                          previous_pack_ids=(), historical=(), remaining=None, limit=32):
    sources, metadata = candidates(workspace, task, query, feedback, limit=limit)
    commit = subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True).strip()
    position = Position(task=task, query=query, feedback=feedback, repository_commit=commit,
                        source_snapshot_sha256=metadata["source_snapshot_sha256"],
                        messages=tuple(request.get("input") or request.get("messages") or ({"request": request},)),
                        candidates=sources, continuation_policy_sha256=digest(continuation_policy),
                        versions={"candidate": CANDIDATE_VERSION, "indexer": metadata["indexer_version"],
                                  "provider_envelope_sha256": digest(request)},
                        visibility="unknown", historical=historical, decision_index=decision_index,
                        previous_pack_ids=previous_pack_ids, remaining=remaining or {})
    return position, metadata
