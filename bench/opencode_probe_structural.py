"""Conservative source-only alternative; static links are candidates, not utility.

Use a small exact-query anchor and at most two directly named local callees.
Abstain on large anchors, broad queries, ambiguous definitions or unsafe paths.
No learned parameters, grading metadata, future reads or upstream fixes.
"""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
import re
import time

from opencode_probe_selector import select as lexical_select, tokens

VERSION = "python-exact-anchor-local-callees-v1"
HEADER = "\n\n[CONTEXTFISH SOURCE EXCERPTS: original source at this search; paths and line numbers below]\n"
FOOTER = "\n[/CONTEXTFISH SOURCE EXCERPTS]"


def safe_source(root, path):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    try:
        relative = path.absolute().relative_to(root)
    except ValueError:
        return None
    if any((root / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
        return None
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file() or resolved.stat().st_size > 1_000_000:
        return None
    try:
        text = resolved.read_text()
        return resolved, text, ast.parse(text)
    except (UnicodeError, SyntaxError, ValueError):
        return None


def span(root, path, text, node):
    lines = text.splitlines()
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    end = node.end_lineno
    original = "\n".join(lines[start - 1:end])
    return {"path": str(path.relative_to(root)), "start": start, "end": end,
            "source_sha256": sha256(text.encode()).hexdigest(), "span_sha256": sha256(original.encode()).hexdigest(),
            "score": 0, "text": f"{path.relative_to(root)}:{start}-{end}\n" + "\n".join(f"{n}: {lines[n-1]}" for n in range(start, end + 1))}


def select(workspace, task, query, output, previous_outputs=(), budget=1500):
    started = time.monotonic()
    root = Path(workspace).resolve()
    base = lexical_select(root, task, query, output, previous_outputs, budget)
    result = {**base, "selector": VERSION, "attachment": "", "selected": [], "tokens": 0}
    query_ids = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", query))
    anchor = None
    for candidate in base["selected"]:
        loaded = safe_source(root, candidate["path"])
        if not loaded:
            continue
        path, text, tree = loaded
        matches = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and n.end_lineno == candidate["end"] and n.name in query_ids]
        if len(matches) == 1 and tokens(candidate["text"]) <= 650:
            anchor = (candidate, path, text, tree, matches[0])
            break
    if anchor is None:
        result.update(abstention="no small exact-query function anchor", seconds=time.monotonic()-started)
        return result
    candidate, path, text, tree, node = anchor
    chosen = [candidate]
    # Resolve only unambiguous bare calls: same-module top-level definitions or
    # explicit from-imports. Attribute/dynamic dispatch deliberately abstains.
    calls = sorted({n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)})
    imports = {}
    for item in tree.body:
        if not isinstance(item, ast.ImportFrom) or item.module is None:
            continue
        prefix = path.parent
        if item.level:
            for _ in range(item.level - 1):
                prefix = prefix.parent
        else:
            prefix = root
        target = prefix.joinpath(*item.module.split("."))
        for name in item.names:
            imports.setdefault(name.asname or name.name, []).append((target, name.name))
    previous_lines = {re.sub(r"^\s*\d+[:|\t ]+", "", line).strip() for old in previous_outputs for line in old.splitlines()}
    for name in calls:
        definitions = [(path, text, n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
        for target, imported in imports.get(name, []):
            for target_file in (target.with_suffix(".py"), target / "__init__.py"):
                loaded = safe_source(root, target_file)
                if loaded:
                    p, source, parsed = loaded
                    definitions.extend((p, source, n) for n in parsed.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == imported)
        if len(definitions) != 1:
            continue
        p, source, definition = definitions[0]
        neighbor = span(root, p, source, definition)
        if any(c["path"] == neighbor["path"] and not (neighbor["end"] < c["start"] or neighbor["start"] > c["end"]) for c in chosen):
            continue
        source_lines = {line.strip() for line in source.splitlines()[neighbor["start"]-1:neighbor["end"]] if line.strip()}
        if source_lines and source_lines.issubset(previous_lines):
            continue
        if tokens(neighbor["text"]) > 450:
            continue
        attachment = HEADER + "\n\n".join(c["text"] for c in [*chosen, neighbor]) + FOOTER
        if tokens(attachment) <= budget:
            neighbor["relation"] = "unambiguous syntactic bare-call target"
            chosen.append(neighbor)
        if len(chosen) == 3:
            break
    attachment = HEADER + "\n\n".join(c["text"] for c in chosen) + FOOTER
    if tokens(attachment) <= budget:
        result.update(selected=chosen, attachment=attachment, tokens=tokens(attachment))
    result["seconds"] = time.monotonic() - started
    return result
