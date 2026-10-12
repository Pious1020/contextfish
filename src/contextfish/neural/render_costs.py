"""Exact canonical rendered costs without tokenizing every complete bundle.

For the explicitly recognized cl100k pretokenizer, a colon followed by the
ASCII decimal start-line number is a mandatory regex boundary: letter pieces
cannot consume the following digit, punctuation pieces exclude numbers, and
numeric pieces cannot consume the preceding colon. BPE is applied separately
inside each regex piece. Cutting immediately before this number therefore
preserves token counts exactly, including all whitespace/body/path interactions.

An opening chunk ends at the first path's colon; transition chunks run from
one start-line number through its body to the next path's colon; the closing
chunk includes the last body and footer. This is *not* additive span costing.
Unrecognized tokenizers/renderers use whole-render counting instead.
"""
from __future__ import annotations

from collections import OrderedDict
import itertools

import tiktoken

from .contract import MAX_SELECTED, RENDER_VERSION

COST_VERSION = "contextfish.exact-render-transitions.v1"
_RENDER_VERSION = "contextfish.canonical-source.v2.1"
_PATTERN = (r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+|"
            r" ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s")
_PREFIX = "[CONTEXTFISH SOURCE: original repository text; partial ranges are labeled]\n"
_SUFFIX = "[/CONTEXTFISH SOURCE]"


def _conflict(a, b):
    return a.path == b.path and (a.source_sha256 != b.source_sha256 or
                                max(a.start_line, b.start_line) <= min(a.end_line, b.end_line))


class RenderCostCache:
    """Bounded cache independent of task conditioning, with source/render keys."""
    def __init__(self, max_entries=8):
        self.max_entries = max_entries
        self.entries = OrderedDict()

    def table(self, position):
        encoding = tiktoken.get_encoding(position.tokenizer)
        candidates = position.candidates
        key = (COST_VERSION, RENDER_VERSION, MAX_SELECTED, position.tokenizer,
               encoding._pat_str, id(encoding._core_bpe), position.budget,
               tuple((c.id, c.path, c.start_line, c.end_line, c.span_sha256,
                      c.source_sha256, c.kind, c.complete, c.mandatory) for c in candidates))
        if key in self.entries:
            self.entries.move_to_end(key)
            table, metadata = self.entries[key]
            return dict(table), {**metadata, "cache_hit": True, "tokenization_calls": 0}

        count_calls = 0
        def count(text):
            nonlocal count_calls
            count_calls += 1
            return len(encoding.encode(text, disallowed_special=()))

        recognized = RENDER_VERSION == _RENDER_VERSION and encoding._pat_str == _PATTERN
        required = set(position.required)
        conflicts = {frozenset((i, j)) for i, j in itertools.combinations(range(len(candidates)), 2)
                     if _conflict(candidates[i], candidates[j])}
        order = sorted(range(len(candidates)), key=lambda i: (candidates[i].path,
                       candidates[i].start_line, candidates[i].end_line, candidates[i].id))
        rank = {i: n for n, i in enumerate(order)}
        if recognized:
            starts = {i: "\n" + c.path + ":" for i, c in enumerate(candidates)}
            bodies = {i: f"{c.start_line}-{c.end_line} [{c.kind}"
                      f"{' complete' if c.complete else ' partial'}]\n{c.text}\n"
                      for i, c in enumerate(candidates)}
            opening = {i: count(_PREFIX + starts[i]) for i in order}
            closing = {i: count(bodies[i] + _SUFFIX) for i in order}
            transitions = {(i, j): count(bodies[i] + starts[j])
                           for i, j in itertools.combinations(order, 2)}

        costs = {}
        for size in range(MAX_SELECTED + 1):
            for ids in itertools.combinations(range(len(candidates)), size):
                if not required.issubset(ids) or any(frozenset(pair) in conflicts for pair in itertools.combinations(ids, 2)):
                    continue
                if recognized and ids:
                    ordered = sorted(ids, key=rank.__getitem__)
                    tokens = opening[ordered[0]] + closing[ordered[-1]] + sum(
                        transitions[i, j] for i, j in zip(ordered, ordered[1:]))
                elif not ids:
                    tokens = 0
                else:
                    tokens = count(position.render(ids))
                if tokens <= position.budget:
                    costs[str(sum(1 << i for i in ids))] = tokens
        metadata = {"version": COST_VERSION, "method": "exact pretokenizer boundary transitions"
                    if recognized else "exact whole-render fallback", "cache_hit": False,
                    "tokenization_calls": count_calls, "feasible_bundles": len(costs)}
        self.entries[key] = costs, metadata
        if len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
        return dict(costs), dict(metadata)
