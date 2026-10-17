"""Scale upstream shadow teachers across a pinned public retrieval benchmark.

Qrels never enter teacher inputs. This is source relevance supervision, not
causal utility, coding-agent evaluation, or an untouched confirmation set.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import re
import tempfile
import time
from urllib.request import urlopen

from bench.teacher_lab.compare import load_upstreams, run_method, tokens

DATASET = 'mteb/SWEbenchVerifiedRR'
REVISION = '373818dbe743204d007c3c27ca091a3349331afa'
METHODS = ['bm25', 'cicl-local', 'scrag-mmr-lexical', 'scrag-mmkp-lexical']


def download(item, cache):
    target = cache / item['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{item["path"]}'
    digest, size = sha256(), 0
    with urlopen(url, timeout=90) as response, target.open('xb') as writer:
        for block in iter(lambda: response.read(1 << 20), b''):
            writer.write(block)
            digest.update(block)
            size += len(block)
            if size > item['size']:
                raise ValueError('Download exceeds pinned metadata size')
    if size != item['size'] or ('lfs' in item and digest.hexdigest() != item['lfs']['oid']):
        raise ValueError('Dataset file integrity mismatch: ' + item['path'])
    return {'path': item['path'], 'size': size, 'sha256': digest.hexdigest()}


def scan_shard(args):
    path, wanted = args
    import pyarrow.parquet as pq
    found = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, use_threads=False):
        for row in batch.to_pylist():
            if row['id'] in wanted:
                found[row['id']] = row
    return found


def compare_case(args):
    case, source = args
    results = []
    for method in METHODS:
        tick = time.monotonic()
        row = {'checkpoint_id': case['checkpoint']['id'], 'method': method,
               'supervision': 'teacher preference on public retrieval candidates; NOT observed intervention value'}
        try:
            row.update(run_method(method, case['checkpoint'], case['candidates'], Path('/tmp'), 1500), status='ok')
        except Exception as error:
            row.update(status='failed', error={'type': type(error).__name__, 'message': str(error)[:500]})
        row['seconds'] = time.monotonic() - tick
        results.append(row)
    return results


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    lock = json.loads(args.lock.read_text())
    if lock['revision'] != REVISION or lock['dataset'] != DATASET:
        raise ValueError('Dataset identity mismatch')
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='contextfish-rr-', dir='/tmp') as temp:
        cache = Path(temp)
        with ThreadPoolExecutor(max_workers=6) as pool:
            downloaded = list(pool.map(lambda item: download(item, cache), lock['files']))
        (args.output / 'dataset-provenance.json').write_text(json.dumps(
            {'dataset': DATASET, 'revision': REVISION, 'files': downloaded}, indent=2))
        print(json.dumps({'stage': 'downloaded', 'bytes': sum(f['size'] for f in downloaded)}), flush=True)
        queries = pq.read_table(cache / 'queries/train-00000-of-00001.parquet').to_pylist()
        ranked = {row['query-id']: row['corpus-ids'][:15] for row in
                  pq.read_table(cache / 'top_ranked/train-00000-of-00001.parquet').to_pylist()}
        wanted = {key for values in ranked.values() for key in values}
        corpus = {}
        with ProcessPoolExecutor(max_workers=6) as pool:
            for found in pool.map(scan_shard, [(path, wanted) for path in sorted((cache / 'corpus').glob('*.parquet'))]):
                corpus.update(found)
        cases, labels = [], []
        with (args.output / 'candidates.jsonl').open('w') as output:
            for query in queries:
                candidates = []
                for identifier in ranked.get(query['id'], []):
                    if identifier not in corpus:
                        continue
                    row = corpus[identifier]
                    key = sha256((query['id'] + '\n' + identifier).encode()).hexdigest()
                    # Upstream corpus ids may contain positive/negative labels;
                    # hashes are the only identifiers presented to teachers.
                    text = str(row['text'])
                    first_line = text.splitlines()[0] if text else ''
                    path_match = re.match(r'^(.+?\.py)(?:/|:|$)', first_line)
                    path = row.get('title') or (path_match[1] if path_match else '<benchmark-source-' + key[:12] + '>')
                    if 'positive' in path.lower() or 'negative' in path.lower():
                        path = '<benchmark-title-redacted>'
                    candidates.append({'id': key, 'path': path, 'body': text, 'text': path + '\n' + text,
                                       'tokens': tokens(path + '\n' + text), 'symbol': '<module-range>',
                                       'start': 1, 'end': len(text.splitlines()), 'source_range_known': False,
                                       'source_sha256': sha256(text.encode()).hexdigest()})
                    labels.append({'query_id': query['id'], 'candidate_id': key, 'corpus_id': identifier})
                if candidates:
                    checkpoint = {'id': 'public-rr/' + query['id'], 'task_id': query['id'],
                                  'task': query['text'], 'query': '',
                                  'source_state': 'public benchmark corpus; not an agent checkpoint'}
                    case = {'checkpoint': checkpoint, 'candidates': candidates}
                    cases.append(case)
                    output.write(json.dumps(case) + '\n')
        # Outcomes are in a separate artifact and are never sent to compare_case.
        qrels = {}
        for batch in pq.ParquetFile(cache / 'qrels/train-00000-of-00001.parquet').iter_batches(8192, use_threads=False):
            for row in batch.to_pylist():
                if row['corpus-id'] in wanted:
                    qrels[row['query-id'], row['corpus-id']] = row['score']
        with (args.output / 'relevance-labels.jsonl').open('w') as output:
            for label in labels:
                label['relevance'] = qrels.get((label['query_id'], label['corpus_id']))
                output.write(json.dumps(label) + '\n')
        print(json.dumps({'stage': 'source_ready', 'queries': len(cases), 'candidates': len(labels)}), flush=True)
        counts = {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=load_upstreams,
                                 initargs=(args.source / 'upstream', args.source / 'upstream-lock.json')) as pool, (args.output / 'teachers.jsonl').open('w') as output:
            futures = [pool.submit(compare_case, (case, args.source)) for case in cases]
            for index, future in enumerate(as_completed(futures), 1):
                for row in future.result():
                    output.write(json.dumps(row) + '\n')
                    key = row['method'] + ':' + row['status']
                    counts[key] = counts.get(key, 0) + 1
                output.flush()
                if index % 25 == 0:
                    print(json.dumps({'stage': 'compared', 'queries_complete': index, 'counts': counts}), flush=True)
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = {'status': 'complete', 'dataset': DATASET, 'revision': REVISION,
               'queries': len(cases), 'candidate_exposures': len(labels), 'counts': counts,
               'wall_seconds': time.monotonic() - started, 'child_cpu_seconds': cpu.ru_utime + cpu.ru_stime,
               'workers': args.workers, 'slurm_job_id': os.getenv('SLURM_JOB_ID'),
               'limits': ['Retrieval benchmark; no coding-agent outcomes',
                          'Top 15 published candidates; no forced inclusion of positives',
                          'Teacher preferences and qrels are separate supervision types',
                          'Upstream models may have trained on this benchmark; no independent transfer claim']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
