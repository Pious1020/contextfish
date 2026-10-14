"""Regressions for search drift and false duplicate detection seen in agent traces."""
from pathlib import Path

from bench.teacher_lab.intent_selector import SearchIntentSelector, visible_lines, already_visible
from bench.teacher_lab.student_selector import SpecificSearchGate
from bench.teacher_lab.compare import tokens


def test_exact_search_definition_beats_related_but_unmatched_helper(tmp_path):
    (tmp_path/'sample.py').write_text('def chunks(xs, n):\n    return list(xs)\n\ndef lazy_chunks(xs, n):\n    yield from chunks(xs, n)\n')
    result=SearchIntentSelector()(tmp_path,'Fix chunks and lazy_chunks boundary behavior',
                                 'def lazy_chunks','sample.py:4: def lazy_chunks(xs, n):')
    assert [c['symbol'] for c in result['selected']]==['lazy_chunks']
    assert result['selected'][0]['start']==4
    assert result['tokens']==tokens(result['attachment'])<=1500


def test_explicit_definition_beats_incidental_reference_at_another_hit(tmp_path):
    (tmp_path/'sample.py').write_text('def wrapper(x):\n    return parse(x)\n\ndef parse(x):\n    return int(x)\n')
    result=SearchIntentSelector()(tmp_path,'Fix wrapper parse conversion','parse',
                                 'sample.py:2: return parse(x)\nsample.py:4: def parse(x):')
    assert [c['symbol'] for c in result['selected']]==['parse']


def test_two_explicitly_queried_definitions_can_share_the_budget(tmp_path):
    (tmp_path/'sample.py').write_text('def eager(x):\n    return list(x)\n\ndef lazy(x):\n    yield from x\n')
    result=SearchIntentSelector()(tmp_path,'Compare eager and lazy','def eager|def lazy',
                                 'sample.py:1: def eager(x):\nsample.py:4: def lazy(x):')
    assert {c['symbol'] for c in result['selected']}=={'eager','lazy'}
    assert result['tokens']<=1500


def test_path_only_glob_defers_even_with_specific_directory_name(tmp_path):
    (tmp_path/'sample.py').write_text('def parse(x):\n    return int(x)\n')
    result=SearchIntentSelector()(tmp_path,'Fix parse','sample/*.py','sample.py')
    assert result['defer'] and not result['selected']


def test_common_lines_in_another_file_do_not_erase_unseen_source(tmp_path):
    (tmp_path/'sample.py').write_text('def parse(x):\n    return int(x)\n')
    selector=SearchIntentSelector()
    previous=['Read file '+str(tmp_path/'other.py')+', lines 1-2\n1: def parse(x):\n2:     return int(x)']
    result=selector(tmp_path,'Fix parse','parse','sample.py:1',previous)
    assert result['selected']
    again=selector(tmp_path,'Fix parse','parse','sample.py:1',[result['attachment']])
    assert not again['selected'] and again['defer']


def test_changed_source_is_not_suppressed_by_stale_read(tmp_path):
    (tmp_path/'sample.py').write_text('def parse(x):\n    return float(x)\n')
    previous=['Read file '+str(tmp_path/'sample.py')+', lines 1-2\n1: def parse(x):\n2:     return int(x)']
    assert SearchIntentSelector()(tmp_path,'Fix parse','parse','sample.py:1',previous)['selected']


def test_outside_path_and_unqualified_line_bags_do_not_count_as_visibility(tmp_path):
    candidate={'path':'sample.py','start':1,'body':'def parse(x):\n    return int(x)'}
    output='Read file /elsewhere/sample.py, lines 1-2\n1: def parse(x):\n2:     return int(x)'
    assert not already_visible(candidate,visible_lines([output],tmp_path))
    assert not already_visible(candidate,visible_lines(['1: def parse(x):\n2:     return int(x)'],tmp_path))


def test_gate_still_rejects_structural_regex(tmp_path):
    selector=SpecificSearchGate(SearchIntentSelector())
    result=selector(tmp_path,'Fix parse','def |class ','sample.py:1')
    assert result['defer'] and not result['selected']


def test_tiny_budget_defers_instead_of_replacing_implementation_with_small_helper(tmp_path):
    (tmp_path/'sample.py').write_text('def parse(x):\n    return int(x)\n')
    result=SearchIntentSelector()(tmp_path,'Fix parse','parse','sample.py:1',budget=1)
    assert result['defer'] and not result['selected'] and not result['attachment']
