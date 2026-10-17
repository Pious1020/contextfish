"""Run real upstream components on a common, source-verified candidate pool.

Upstream variants and adaptations are explicit. Teacher preferences are weak
supervision, never measured intervention benefits. No agent commands execute.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from hashlib import sha256
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import types

import numpy as np
import tiktoken

ENCODING = tiktoken.get_encoding('cl100k_base')
HEADER = '\n\n[CONTEXTFISH SOURCE EXCERPTS: original source at this search; paths and line numbers below]\n'
FOOTER = '\n[/CONTEXTFISH SOURCE EXCERPTS]'


def tokens(text):
    return len(ENCODING.encode(text, disallowed_special=()))


def terms(text):
    return re.findall(r'[A-Za-z_][A-Za-z_0-9]*|\d+', text.lower())


def render(candidates):
    return HEADER + '\n\n'.join(c['text'] for c in candidates) + FOOTER if candidates else ''


def admit(ids, candidates, budget):
    """Exact common tokenizer/framing guard, separately from native selection."""
    by_id = {c['id']: c for c in candidates}
    chosen, dropped = [], []
    for identifier in dict.fromkeys(ids):
        candidate = by_id[identifier]
        overlap = any(c['path'] == candidate['path'] and
                      c.get('source_range_known', True) and candidate.get('source_range_known', True) and
                      c['start'] <= candidate['end'] and candidate['start'] <= c['end'] for c in chosen)
        overlap = overlap or any(c.get('source_sha256') and c['source_sha256'] == candidate.get('source_sha256')
                                 and c['body'] == candidate.get('body') for c in chosen)
        if overlap or tokens(render([*chosen, candidate])) > budget:
            dropped.append(identifier)
        else:
            chosen.append(candidate)
    return {'selected': [c['id'] for c in chosen], 'dropped_by_common_guard': dropped,
            'delivered_tokens': tokens(render(chosen))}


def safe_file(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        return None
    path = root / path
    if not path.is_file() or path.stat().st_size > 1_000_000:
        return None
    if any(parent.is_symlink() for parent in [path, *path.parents] if parent != root and parent.is_relative_to(root)):
        return None
    return path


def candidate_pool(checkpoint, root, max_candidates=15, *, matched_only=False):
    # Verify every source hash recorded at the actual agent checkpoint, even
    # if that original policy did not deliver its selected span.
    for relative, digest in checkpoint.get('source_file_hashes', {}).items():
        path = safe_file(root, relative)
        if not path or sha256(path.read_text().encode()).hexdigest() != digest:
            raise ValueError('Checkpoint/base source mismatch: ' + relative)
    hits, current = {}, None
    for line in checkpoint['search_output'].splitlines():
        match = re.match(r'\s*([^\n]*?\.py)(?::(\d+))?(?::.*)?$', line)
        if match:
            relative = match[1].strip()
            if safe_file(root, relative) is None or (relative not in hits and len(hits) >= 15):
                current = None
                continue
            current = relative
            hits.setdefault(relative, [])
            if match[2]:
                hits[relative].append(int(match[2]))
        elif current and (match := re.match(r'\s*Line (\d+):', line)):
            hits[current].append(int(match[1]))
    q, task = set(terms(checkpoint['query'])), set(terms(checkpoint['task']))
    candidates = []
    for relative, line_hits in hits.items():
        path = safe_file(root, relative)
        raw = path.read_bytes()
        source = raw.decode()
        lines = source.splitlines()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        ranges = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                ranges.append((start, node.end_lineno, node.name))
        # Module constants/imports and non-function match sites remain eligible.
        for line in line_hits:
            if not any(a <= line <= b for a, b, _ in ranges):
                ranges.append((max(1, line - 15), min(len(lines), line + 25), '<module-range>'))
        for start, end, name in ranges:
            body = '\n'.join(lines[start - 1:end])
            text = f'{relative}:{start}-{end}\n' + '\n'.join(f'{n}: {lines[n-1]}' for n in range(start, end + 1))
            containing = any(start <= n <= end for n in line_hits)
            if matched_only and not containing:
                continue
            score = 20 * containing + 10 * len(q & set(terms(name))) + len(q & set(terms(body))) + .1 * len(task & set(terms(body)))
            if score <= 0 or tokens(text) > 1450:
                continue
            candidates.append({'id': sha256((relative + ':' + str(start) + ':' + body).encode()).hexdigest(),
                               'path': relative, 'start': start, 'end': end, 'symbol': name,
                               'body': body, 'text': text, 'tokens': tokens(text),
                               'source_sha256': sha256(raw).hexdigest(), 'lexical_score': score})
    candidates.sort(key=lambda c: (-c['lexical_score'], c['tokens'], c['path'], c['start']))
    return candidates[:max_candidates], list(hits)


def load_upstreams(upstream, lock):
    manifest = json.loads(lock.read_text())
    for row in manifest:
        path = upstream / row['name']
        deployed = path / 'SOURCE_PROVENANCE.json'
        if deployed.exists():
            frozen = json.loads(deployed.read_text())
            if frozen['commit'] != row['commit']:
                raise ValueError('Upstream commit mismatch: ' + row['name'])
            for relative, digest in frozen['files'].items():
                if sha256((path / relative).read_bytes()).hexdigest() != digest:
                    raise ValueError('Modified deployed upstream file: ' + relative)
            continue
        actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != row['commit']:
            raise ValueError('Upstream commit mismatch: ' + row['name'])
        # Untracked files such as bytecode do not change imported source.
        dirty = subprocess.check_output(['git', '-C', str(path), 'diff', 'HEAD', '--name-only'], text=True)
        if dirty.strip():
            raise ValueError('Modified upstream code: ' + row['name'])
    for name in ('aider', 'cicl'):
        sys.path.insert(0, str((upstream / name).resolve()))
    # SCRAG's package is named src, which clashes with repository src layouts.
    package = types.ModuleType('_contextfish_scrag')
    package.__path__ = [str((upstream / 'scrag/src').resolve())]
    sys.modules[package.__name__] = package
    return manifest


def ranking_rows(candidates, scores):
    by_id = {c['id']: c for c in candidates}
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return [{'candidate_id': key, 'path': by_id[key]['path'], 'rank': i + 1, 'score': float(score)}
            for i, (key, score) in enumerate(ranked)]


def lexical_vectors(candidates):
    vocab = sorted({t for c in candidates for t in terms(c['body'])})
    positions = {t: i for i, t in enumerate(vocab)}
    vectors = np.zeros((len(candidates), len(vocab)))
    for row, candidate in enumerate(candidates):
        for term, count in Counter(terms(candidate['body'])).items():
            vectors[row, positions[term]] = count
    if len(candidates):
        df = np.count_nonzero(vectors, axis=0)
        vectors *= np.log((1 + len(candidates)) / (1 + df)) + 1
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors


class QuietIO:
    def read_text(self, name):
        return Path(name).read_text()

    def tool_output(self, *args, **kwargs):
        pass

    tool_warning = tool_output
    tool_error = tool_output


class TokenModel:
    def token_count(self, text):
        return tokens(text)


def run_method(name, checkpoint, candidates, root, budget):
    from cicl_agent.core.schema import ContextUnit, ContextEdge, Task
    from cicl_agent.retrieval.retrievers import BM25Retriever, HybridRetriever
    units = [ContextUnit(c['id'], checkpoint['id'], 'file', c['body'], c['path'],
                         token_cost=c['tokens'], created_at='checkpoint') for c in candidates]
    task = Task(checkpoint['id'], checkpoint['id'], checkpoint['task'] + '\nCurrent search: ' + checkpoint['query'])
    if name == 'bm25':
        scored = BM25Retriever(units).search(task.instruction, top_k=len(units))
        scores = {unit.id: score for unit, score in scored}
        ranking = ranking_rows(candidates, scores)
        ids = [r['candidate_id'] for r in ranking]
        return {'ranking': ranking, 'native_selected': ids, 'scope': 'upstream CICL BM25; common greedy budget packing', **admit(ids, candidates, budget)}
    if name == 'cicl-local':
        from cicl_agent.memory.graph import InstanceContextGraph
        from cicl_agent.selectors.cicl import CICLSelector
        from cicl_agent.causal.scoring import CausalUtilityScorer
        graph = InstanceContextGraph(checkpoint['id'])
        for unit in units:
            graph.add_unit(unit)
        # Syntactic named relationships only; never call these exact call graphs.
        for left in candidates:
            for right in candidates:
                if left['id'] != right['id'] and right['symbol'] != '<module-range>' and re.search(r'\b' + re.escape(right['symbol']) + r'\s*\(', left['body']):
                    graph.add_edge(ContextEdge(left['id'], right['id'], 'syntactic-reference'))
        selector = CICLSelector(graph)
        selected = selector.select(task, budget, history=[])
        retrieved = HybridRetriever(units).search(task, top_k=len(units))
        scorer = CausalUtilityScorer(history=[], allow_gold_labels=False)
        details = [scorer.score(unit, task, retrieval_score=score).to_dict() for unit, score in retrieved]
        scores = {d['context_id']: d['final_score'] for d in details}
        ids = [unit.id for unit in selected]
        return {'ranking': ranking_rows(candidates, scores), 'score_components': details,
                'native_selected': ids, 'scope': 'unmodified upstream deterministic CICL, empty outcome history; NOT an LLM judge',
                **admit(ids, candidates, budget)}
    if name in ('scrag-mmr-lexical', 'scrag-mmkp-lexical'):
        bm25 = BM25Retriever(units).search(task.instruction, top_k=len(units))
        scores = {unit.id: score for unit, score in bm25}
        vectors = lexical_vectors(candidates)
        docs = [{'id': c['id'], 'text': c['text'], 'title': c['path'],
                 '_emb': vectors[i], '_emb_norm': vectors[i], 'fusion_score': scores.get(c['id'], 0.)}
                for i, c in enumerate(candidates)]
        if name == 'scrag-mmkp-lexical':
            module = importlib.import_module('_contextfish_scrag.mmkp_selector')
            chosen = module.select_documents_mmkp(docs, budget)
        else:
            module = importlib.import_module('_contextfish_scrag.selector')
            chosen = module.select_documents(docs, budget)
        ids = [d['id'] for d in chosen]
        # The released optimizer returns a set, not a full marginal ranking.
        return {'ranking': [], 'input_relevance_ranking': ranking_rows(candidates, scores),
                'native_selected': ids, 'native_selected_tokens_cl100k': tokens(render([c for key in ids for c in candidates if c['id'] == key])),
                'native_length_proxy': 'upstream int(whitespace_words * 1.3)',
                'scope': 'unmodified upstream selector; substituted BM25 relevance and lexical TF-IDF vectors; NOT full paper reproduction',
                'source_warning': 'MMKP upstream discards its DP optimum and greedily reconstructs by cluster' if name == 'scrag-mmkp-lexical' else None,
                **admit(ids, candidates, budget)}
    if name == 'aider-repomap':
        from aider.repomap import RepoMap
        paths = sorted({str(root / c['path']) for c in candidates})
        mapper = RepoMap(root=str(root), io=QuietIO(), main_model=TokenModel(), map_tokens=budget, refresh='always')
        try:
            mentioned = set(terms(checkpoint['query']))
            tags = mapper.get_ranked_tags([], paths, set(), mentioned)
            native = mapper.get_repo_map([], paths, mentioned_idents=mentioned) or ''
            file_order = list(dict.fromkeys(tag[0] for tag in tags))
            # Aider exposes ordinal symbol order here, not raw PageRank values.
            ranking = []
            for rank, tag in enumerate(tags, 1):
                ranking.append({'path': tag[0], 'rank': rank, 'symbol': getattr(tag, 'name', None),
                                'line': getattr(tag, 'line', None), 'score': None})
            return {'ranking': [], 'native_symbol_ranking': ranking,
                    'file_ranking': [{'path': p, 'rank': i+1, 'score': None} for i, p in enumerate(file_order)],
                    'native_map': native, 'native_map_tokens_cl100k': tokens(native),
                    'native_selected': [], 'selected': [], 'delivered_tokens': 0,
                    'scope': 'unmodified upstream RepoMap on common candidate files; map/signature representation, not body bundle',
                    'common_budget_pass': tokens(native) <= budget}
        finally:
            if hasattr(mapper.TAGS_CACHE, 'close'):
                mapper.TAGS_CACHE.close()
    raise ValueError(name)


METHODS = ['bm25', 'aider-repomap', 'cicl-local', 'scrag-mmr-lexical', 'scrag-mmkp-lexical']
UNAVAILABLE = {
    'repoformer-retrieval-gate': 'Published personal-reproduction weights located at xiaowu0162/repoformer-1b, but required bigcode/starcoderbase-1b tokenizer returns HTTP 401. Original gate also needs code-completion context, not just a bug-search query.',
    'cat-swe-compressor': 'Context-management policy, not a file ranker; no verified runnable checkpoint/source release located in the paper. Needs a separate history-compression experiment.',
    'cicl-llm-judge': 'Real hosted judge or matching 9B base+adapter not configured. Deterministic fallback is intentionally NOT substituted for a model judgment.',
}


def compare(checkpoints, snapshots, upstream, lock, output, budget=1500, methods=METHODS):
    output.mkdir(parents=True, exist_ok=False)
    manifest = load_upstreams(upstream, lock)
    counts, exclusions, timings = Counter(), [], []
    results = []
    with (output / 'teachers.jsonl').open('w') as writer, (output / 'candidates.jsonl').open('w') as inputs:
        for checkpoint in checkpoints:
            root = (snapshots / checkpoint['task_id']).resolve()
            try:
                started = time.monotonic()
                candidates, hit_paths = candidate_pool(checkpoint, root)
                preparation = time.monotonic() - started
                if not candidates:
                    raise ValueError('No admissible source candidates')
                inputs.write(json.dumps({'checkpoint': checkpoint, 'candidates': candidates,
                                         'hit_paths': hit_paths, 'preparation_seconds': preparation}) + '\n')
            except Exception as error:
                exclusions.append({'checkpoint_id': checkpoint['id'], 'error': str(error)})
                continue
            for method in methods:
                for pass_name in ('cold', 'warm'):
                    started = time.monotonic()
                    row = {'checkpoint_id': checkpoint['id'], 'task_id': checkpoint['task_id'],
                           'method': method, 'pass': pass_name, 'candidate_ids': [c['id'] for c in candidates],
                           'supervision': 'teacher preference only; no observed context intervention effect',
                           'tokenizer': 'cl100k_base proxy; not provider billing', 'budget': budget}
                    try:
                        row.update(run_method(method, checkpoint, candidates, root, budget), status='ok')
                    except Exception as error:
                        row.update(status='failed', error={'type': type(error).__name__, 'message': str(error)[:500]})
                    row['seconds'] = time.monotonic() - started
                    writer.write(json.dumps(row) + '\n')
                    writer.flush()
                    results.append(row)
                    counts[method + ':' + row['status']] += 1
                    timings.append({'method': method, 'pass': pass_name, 'seconds': row['seconds']})
            for method, reason in UNAVAILABLE.items():
                writer.write(json.dumps({'checkpoint_id': checkpoint['id'], 'method': method,
                                         'status': 'unavailable', 'reason': reason, 'supervision': None}) + '\n')
    file_tops = {}
    for row in results:
        if row['status'] == 'ok' and row['pass'] == 'warm':
            ranking = row.get('file_ranking') or row.get('ranking') or row.get('input_relevance_ranking') or []
            if ranking:
                file_tops.setdefault(row['checkpoint_id'], {})[row['method']] = ranking[0]['path']
    report = {'schema': 'contextfish.teacher-comparison.v1', 'upstream': manifest, 'counts': dict(counts),
              'eligible_checkpoints': len(file_tops), 'exclusions': exclusions,
              'distinct_tasks': len({r['task_id'] for r in results}),
              'checkpoints_with_top_file_disagreement': sum(len(set(d.values())) > 1 for d in file_tops.values()),
              'median_seconds': {m + ':' + p: float(np.median([t['seconds'] for t in timings if t['method'] == m and t['pass'] == p])) for m in methods for p in ('cold', 'warm') if any(t['method'] == m and t['pass'] == p for t in timings)},
              'unavailable': UNAVAILABLE,
              'limits': ['reused development checkpoints', 'candidate-pool truncation to 15 source spans',
                         'posthoc shadow comparisons, not randomized policy evaluation',
                         'warm order fixed; cold includes some imports and shared-cache effects',
                         'teacher scores have incompatible scales; no averaging into utility labels',
                         'no real agent received these new teacher bundles',
                         'Aider native map and original-source bundles differ in representation']}
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--snapshots', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoints = [json.loads(line) for line in args.checkpoints.read_text().splitlines() if line.strip()]
    print(json.dumps(compare(checkpoints, args.snapshots, args.upstream, args.lock, args.output), indent=2))
