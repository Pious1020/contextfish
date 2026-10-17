"""Conservative search-intent baseline, separate from the frozen learned scorer.

Only functions containing an actual search hit compete. Exact queried definitions
take precedence over incidental mentions. This is an admission/ranking heuristic,
not an estimate of causal utility. Historical models and reports stay unchanged.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
import time

from bench.teacher_lab.compare import candidate_pool, admit, render
from bench.teacher_lab.student_features import feature_matrix


def visible_lines(outputs, root):
    """Read only path-qualified, numbered evidence in the current tool history.

    Require both the same path/line number and unchanged source text. A bag of
    common lines from unrelated files must never suppress a candidate.
    """
    visible = {}
    for output in outputs:
        path = None
        for line in output.splitlines():
            header = (re.fullmatch(r'Read file (.+), lines \d+-\d+', line)
                      or re.fullmatch(r'([^\n]+\.py):\d+-\d+', line)
                      or re.fullmatch(r'<path>(.+)</path>', line))
            if header:
                raw = Path(header[1])
                if raw.is_absolute():
                    try:
                        raw = raw.relative_to(root)
                    except ValueError:
                        path = None
                        continue
                path = raw.as_posix() if '..' not in raw.parts else None
                continue
            numbered = re.fullmatch(r'\s*(\d+): ?(.*)', line)
            if path and numbered:
                visible.setdefault(path, {}).setdefault(int(numbered[1]), set()).add(numbered[2])
    return visible


def already_visible(candidate, visible):
    evidence = visible.get(candidate['path'], {})
    return all(text in evidence.get(number, set())
               for number, text in enumerate(candidate['body'].splitlines(), candidate['start'])
               if text.strip())


class SearchIntentSelector:
    version = 'matched-search-definition-v2'

    def __call__(self, workspace, task, query, output, previous_outputs=(), budget=1500):
        tick = time.monotonic()
        root = Path(workspace).resolve()
        checkpoint = {'task': task, 'query': query,
                      'search_output': output.replace(str(root) + '/', '')}
        # Filter before shortlisting: unrelated functions cannot crowd out the
        # implementation at the exact search hit. Path-only globs yield no hits.
        candidates, _ = candidate_pool(checkpoint, root, max_candidates=256, matched_only=True)
        visible = visible_lines(previous_outputs, root)
        candidates = [c for c in candidates if not already_visible(c, visible)]
        base = {'selector': self.version, 'supervision': 'deterministic search intent; no learned utility',
                'attachment': '', 'selected': [], 'tokens': 0, 'candidates': len(candidates)}
        if not candidates:
            return {**base, 'defer': True, 'abstention': 'no unseen source span containing a search hit',
                    'seconds': time.monotonic() - tick}
        query_names = set(re.findall(r'\b[A-Za-z_]\w*\b', query))
        x = feature_matrix(task, query, candidates)
        ranked = sorted(zip(candidates, x), key=lambda pair: (
            -int(pair[0]['symbol'] in query_names),
            -(pair[1][0] + 2 * pair[1][1] + 2 * pair[1][2]),
            pair[0]['tokens'], pair[0]['path'], pair[0]['start']))
        ranking = [{'candidate_id': c['id'], 'path': c['path'], 'symbol': c['symbol'],
                    'start': c['start'], 'end': c['end'],
                    'exact_query_definition': c['symbol'] in query_names,
                    'score': float(row[0] + 2 * row[1] + 2 * row[2])} for c, row in ranked]
        # A search explicitly naming two definitions can receive both. Otherwise
        # attach one matched span; do not fill spare budget with unrelated code.
        proposed = [c for c, _ in ranked if c['symbol'] in query_names][:2]
        if not proposed:
            proposed = [ranked[0][0]]
        decision = admit([c['id'] for c in proposed], candidates, budget)
        scores = {row['candidate_id']: row['score'] for row in ranking}
        selected = [{**c, 'score': scores[c['id']],
                     'span_sha256': sha256(c['body'].encode()).hexdigest()}
                    for c in proposed if c['id'] in decision['selected']]
        return {**base, 'selected': selected, 'attachment': render(selected),
                'tokens': decision['delivered_tokens'], 'ranking': ranking,
                'tokenizer': 'cl100k_base proxy; not provider billing',
                'defer': not bool(selected),
                'abstention': None if selected else 'matched definition exceeds delivery budget',
                'seconds': time.monotonic() - tick}
