"""Integrity checks for shadow teacher data, not coding-performance claims."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

from bench.teacher_lab.compare import admit, candidate_pool, render, safe_file, tokens
from bench.teacher_lab.local_judge import parse_response


class TeacherIntegrityTests(unittest.TestCase):
    def test_rejects_stale_source_before_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'a.py').write_text('def target():\n    return 2\n')
            checkpoint = {'source_file_hashes': {'a.py': sha256(b'old source').hexdigest()}}
            with self.assertRaisesRegex(ValueError, 'source mismatch'):
                candidate_pool(checkpoint, root)

    def test_rejects_escaping_paths_and_symlinks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'repo'
            root.mkdir()
            outside = Path(temp) / 'outside.py'
            outside.write_text('secret')
            (root / 'link.py').symlink_to(outside)
            for path in ('../outside.py', str(outside), 'link.py'):
                self.assertIsNone(safe_file(root, path))

    def test_native_selection_gets_exact_framing_guard(self):
        candidates = [{'id': str(i), 'path': 'a.py', 'start': i * 20 + 1,
                       'end': i * 20 + 10, 'text': 'body ' * 40} for i in range(2)]
        budget = tokens(render(candidates[:1]))
        result = admit(['0', '1'], candidates, budget)
        self.assertEqual(result['selected'], ['0'])
        self.assertEqual(result['dropped_by_common_guard'], ['1'])
        self.assertLessEqual(result['delivered_tokens'], budget)

    def test_duplicate_ranges_do_not_create_duplicate_evidence(self):
        candidates = [{'id': key, 'path': 'a.py', 'start': 1, 'end': 10, 'text': 'code'}
                      for key in ('a', 'b')]
        result = admit(['a', 'a', 'b'], candidates, 1500)
        self.assertEqual(result['selected'], ['a'])
        self.assertEqual(result['dropped_by_common_guard'], ['b'])

    def test_unknown_benchmark_ranges_are_not_fabricated_overlaps(self):
        candidates = [{'id': key, 'path': 'a.py', 'start': 1, 'end': 10,
                       'text': key, 'source_range_known': False} for key in ('a', 'b')]
        self.assertEqual(admit(['a', 'b'], candidates, 1500)['selected'], ['a', 'b'])

    def test_invalid_judge_output_never_becomes_a_label(self):
        valid = dict(no_context_action='search', with_context_action='read', reason='evidence',
                     action_shift=.5, necessity=.5, expected_outcome_uplift=.5,
                     negative_transfer_risk=.1, confidence=.5)
        self.assertEqual(parse_response(json.dumps(valid)), valid)
        for value in (-.1, 1.1, True, '0.5', float('nan')):
            with self.assertRaises(ValueError):
                parse_response(json.dumps(dict(valid, confidence=value)))
        with self.assertRaises(KeyError):
            parse_response('{}')

    def test_upstream_mmkp_counterexample_is_not_claimed_optimal(self):
        upstream = Path('runs/teacher-lab/upstream')
        if not upstream.exists():
            self.skipTest('Optional audited upstream clones unavailable')
        from bench.teacher_lab.compare import load_upstreams
        load_upstreams(upstream, Path('runs/teacher-lab/upstream-lock.json'))
        from _contextfish_scrag.mmkp_selector import select_documents_mmkp
        import numpy as np
        candidates = [{'id': 'low', 'text': 'one two three four five', 'fusion_score': 0., '_emb': np.array([1., 0.])},
                      {'id': 'high', 'text': 'one two three four five', 'fusion_score': 10., '_emb': np.array([0., 1.])}]
        chosen = select_documents_mmkp(candidates, token_budget=6)
        # Exactly one fits, high has greater value, but released reconstruction picks low.
        self.assertEqual([row['id'] for row in chosen], ['low'])
        self.assertGreater(candidates[1]['fusion_score'], candidates[0]['fusion_score'])


if __name__ == '__main__':
    unittest.main()
