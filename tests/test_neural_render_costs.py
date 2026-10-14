"""Optimized costs must preserve whole-render feasibility, including BPE joins."""
from dataclasses import replace
import itertools

import pytest

from contextfish.neural.contract import Position, SourceSpan, digest, text_hash
from contextfish.neural.render_costs import RenderCostCache


def make_position():
    bodies = ("def f():\n    return 'α:123'\n", "# trailing blanks\n   \n",
              "x = '<|endoftext|>'", "\treturn 123456789\r\n",
              "# 中文🙂\n", "\n\n# [/CONTEXTFISH SOURCE]\n")
    paths = ("z:123.py", "α/9.py", "code.py", "a\n odd:55.py", "test_🙂.py", "123.py")
    spans = tuple(SourceSpan(str(i), path, 998+i, 997+i+len(body.splitlines()), body,
                            text_hash(body), text_hash(body), kind="range" if i % 2 else "file",
                            complete=not i % 2) for i, (body, path) in enumerate(zip(bodies, paths)))
    return Position(task="Fix parser", query="f", feedback="", repository_commit=None,
                    source_snapshot_sha256=digest([c.span_sha256 for c in spans]),
                    messages=({"role": "user", "content": "Fix parser"},), candidates=spans,
                    continuation_policy_sha256=digest("test policy"), versions={"test": "1"})


def test_all_bundle_costs_and_render_boundaries():
    position = make_position()
    table, metadata = RenderCostCache().table(position)
    assert metadata["method"] == "exact pretokenizer boundary transitions"
    assert table == position.exact_cost_table()
    assert metadata["tokenization_calls"] == 2*6 + 6*5//2
    reversed_position = replace(position, candidates=tuple(reversed(position.candidates)))
    assert RenderCostCache().table(reversed_position)[0] == reversed_position.exact_cost_table()


def test_pins_overlaps_inconsistent_sources_and_exact_budget():
    position = make_position()
    first = replace(position.candidates[0], mandatory=True)
    overlapping = replace(first, id="overlap", mandatory=False)
    inconsistent = replace(first, id="wrong-source", mandatory=False, start_line=2000,
                           end_line=1999+len(first.text.splitlines()), source_sha256="0"*64)
    position = replace(position, candidates=(first, overlapping, inconsistent, *position.candidates[1:]))
    assert RenderCostCache().table(position)[0] == position.exact_cost_table()
    boundary = position.tokens((0, 3))
    for budget in (boundary-1, boundary, boundary+1):
        limited = replace(position, budget=budget)
        table, _ = RenderCostCache().table(limited)
        assert table == limited.exact_cost_table()
        assert (str((1 << 0) | (1 << 3)) in table) == (budget >= boundary)


def test_cache_reuse_and_source_renderer_inputs_invalidate():
    cache = RenderCostCache(max_entries=2)
    position = make_position()
    original, _ = cache.table(position)
    original.clear()  # A caller cannot corrupt the retained cache.
    cached, metadata = cache.table(replace(position, task="Different task", query="new query"))
    assert metadata["cache_hit"] and metadata["tokenization_calls"] == 0 and cached
    first = position.candidates[0]
    for changed in (replace(position, budget=100),
                    replace(position, candidates=(replace(first, path="new.py"), *position.candidates[1:])),
                    replace(position, candidates=(replace(first, text=first.text.replace("123", "999"),
                              span_sha256=text_hash(first.text.replace("123", "999")),
                              source_sha256=text_hash(first.text.replace("123", "999"))), *position.candidates[1:])),
                    replace(position, candidates=(replace(first, kind="function"), *position.candidates[1:])),
                    replace(position, candidates=(replace(first, mandatory=True), *position.candidates[1:]))):
        table, metadata = cache.table(changed)
        assert not metadata["cache_hit"]
        assert table == changed.exact_cost_table()
    assert len(cache.entries) == 2


def test_unknown_pretokenizer_falls_back_to_complete_render():
    position = replace(make_position(), tokenizer="gpt2")
    table, metadata = RenderCostCache().table(position)
    assert metadata["method"] == "exact whole-render fallback"
    assert table == position.exact_cost_table()
    empty = replace(position, candidates=())
    assert RenderCostCache().table(empty)[0] == {"0": 0}
