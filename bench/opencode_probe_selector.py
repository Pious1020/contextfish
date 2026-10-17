"""Frozen lexical Python span selector for the post-search feasibility probe.

No solution patches, grader outputs, learned parameters, or future reads enter
selection. Unsupported results abstain. This is not a semantic utility model.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import tiktoken

ENCODING = tiktoken.get_encoding("cl100k_base")
VERSION = "python-lexical-spans-v1"


def tokens(text):
    return len(ENCODING.encode(text, disallowed_special=()))


def words(text):
    return set(re.findall(r"[A-Za-z_][A-Za-z_0-9]{2,}", text.lower()))


def result_text(output):
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "\n".join(x.get("text", "") for x in output if isinstance(x, dict))
    return ""


def tool_outputs(body):
    """Mutable tool-output views for Responses and Chat Completions."""
    if isinstance(body.get('input'), list):
        items=body['input']
        calls={i.get('call_id'):i for i in items if isinstance(i,dict) and i.get('type')=='function_call'}
        for item in items:
            if isinstance(item,dict) and item.get('type')=='function_call_output':
                call=calls.get(item.get('call_id'),{})
                yield item,'output',item.get('call_id'),call.get('name'),call.get('arguments',{})
    elif isinstance(body.get('messages'),list):
        calls={}
        for message in body['messages']:
            if not isinstance(message,dict):continue
            for call in message.get('tool_calls',[]) or []:
                if isinstance(call,dict):calls[call.get('id')]=call.get('function',{})
            if message.get('role')=='tool':
                call=calls.get(message.get('tool_call_id'),{})
                yield message,'content',message.get('tool_call_id'),call.get('name'),call.get('arguments',{})


def rewrite_attachment(body,call_id,original,attachment):
    for item,key,identifier,_,_ in tool_outputs(body):
        if identifier==call_id:
            item[key]=original+attachment


def select(workspace, task, query, output, previous_outputs=(), budget=1500):
    started = time.monotonic()
    root = Path(workspace).resolve()
    hits = []
    current = None
    for line in output.splitlines():
        match = re.match(r"\s*([^\n]*?\.py)(?::(\d+))?(?::.*)?$", line)
        if match:
            raw = Path(match.group(1).strip())
            if ".." in raw.parts:
                current = None
                continue
            candidate = raw if raw.is_absolute() else root / raw
            resolved = candidate.resolve()
            if candidate.is_symlink() or not resolved.is_relative_to(root) or not resolved.is_file() or resolved.stat().st_size > 1_000_000:
                current = None
                continue
            # Reject symlinked ancestors as well as symlinked leaves.
            relative = candidate.absolute().relative_to(root)
            if any((root / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
                current = None
                continue
            current = resolved
            hits.append((resolved, int(match.group(2)) if match.group(2) else None))
            continue
        line_number = re.match(r"\s*Line (\d+):", line)
        if current and line_number:
            hits.append((current, int(line_number.group(1))))
    query_words, task_words = words(query), words(task)
    # Only currently supplied earlier tool outputs are considered exposure.
    previous_lines = {re.sub(r"^\s*\d+[:|\t ]+", "", line).strip() for text in previous_outputs for line in text.splitlines()}
    candidates = []
    for path in dict.fromkeys(p for p, _ in hits):
        text = path.read_text(errors="replace")
        lines = text.splitlines()
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        line_hits = [n for p, n in hits if p == path and n is not None]
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.end_lineno:
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = node.end_lineno
            source = "\n".join(lines[start - 1:end])
            source_lines = {line.strip() for line in source.splitlines() if line.strip()}
            if source_lines and source_lines.issubset(previous_lines):
                continue
            query_match = len(query_words & words(node.name))
            containing = any(start <= n <= end for n in line_hits)
            content_match = len(query_words & words(source))
            if not containing and not query_match and not content_match:
                continue
            score = 20 * containing + 10 * query_match + content_match + 0.1 * len(task_words & words(source))
            relative = str(path.relative_to(root))
            rendered = f"{relative}:{start}-{end}\n" + "\n".join(f"{n}: {lines[n-1]}" for n in range(start, end + 1))
            candidates.append({"path": relative, "start": start, "end": end, "source_sha256": sha256(text.encode()).hexdigest(), "span_sha256": sha256(source.encode()).hexdigest(), "score": score, "text": rendered})
    candidates.sort(key=lambda c: (-c["score"], c["end"] - c["start"], c["path"], c["start"]))
    chosen = []
    header = "\n\n[CONTEXTFISH SOURCE EXCERPTS: original source at this search; paths and line numbers below]\n"
    footer = "\n[/CONTEXTFISH SOURCE EXCERPTS]"
    for candidate in candidates:
        if any(c["path"] == candidate["path"] and not (candidate["end"] < c["start"] or candidate["start"] > c["end"]) for c in chosen):
            continue
        proposed = header + "\n\n".join(c["text"] for c in [*chosen, candidate]) + footer
        if tokens(proposed) <= budget:
            chosen.append(candidate)
        if len(chosen) == 2:
            break
    attachment = header + "\n\n".join(c["text"] for c in chosen) + footer if chosen else ""
    return {"selector": VERSION, "attachment": attachment, "tokens": tokens(attachment), "tokenizer": "cl100k_base; proxy for unknown Muse tokenizer", "candidates": len(candidates), "selected": chosen, "seconds": time.monotonic() - started}


class Intervention:
    def __init__(self, workspace, task, arm, selector=None):
        self.workspace, self.task, self.arm = workspace, task, arm
        self.examined = False
        self.call_id = None
        self.attachment = ""
        self.original = None
        self.deferred_calls = set()
        self.selector = selector or select

    def apply(self, body):
        """Modify only the matched tool output, preserving every other field."""
        previous = []
        for item,key,call_id,name,arguments in tool_outputs(body):
            if not self.examined and name in ("grep", "glob") and call_id not in self.deferred_calls:
                self.examined = True
                args = arguments
                if isinstance(args, str):
                    args = json.loads(args)
                self.call_id = call_id
                self.original = result_text(item.get(key))
                selection = self.selector(self.workspace, self.task, str(args.get("pattern", "")), self.original, previous)
                if selection.get('defer'):
                    # A collector may prespecify the first eligible search.
                    # Never reconsider an old result against a later workspace.
                    self.deferred_calls.add(call_id)
                    self.examined=False
                    self.call_id=None
                    self.original=None
                    previous.append(result_text(item.get(key)))
                    continue
                self.attachment = selection["attachment"] if self.arm == "augment" else ""
                if self.attachment:
                    item[key] = self.original + self.attachment
                return {"call_id": self.call_id, "tool": name, "query": args, "original": self.original, "selection": selection, "delivered": bool(self.attachment)}
            if call_id == self.call_id and self.attachment:
                current = result_text(item.get(key))
                if current == self.original:
                    item[key] = current + self.attachment
                elif current != self.original + self.attachment:
                    raise ValueError("Search result changed after attachment; refusing stale rewrite")
            previous.append(result_text(item.get(key)))
        return None
