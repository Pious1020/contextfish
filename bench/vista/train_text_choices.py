"""Bounded CPU representation experiment on observed next-source choices.

No foundation-model training, source-body semantics, or causal utility claims.
Six prespecified fits compare text features with a dense-only neural control.
Repository partitions match the earlier behavioral baseline; this is reuse of
that development holdout, not a new independent coding-agent evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import threading
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trajectory_choices import extract, FEATURES
from train_choices import batches, digest, download, metadata_at, metrics, monitor, utilization, write_json

BUCKETS = 32768


def encode_text(text, length):
    # Deterministic across hosts/processes; bucket zero is padding only.
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    words = re.findall(r'[a-z0-9]+', text.casefold())
    if len(words) > length:
        words = words[:length // 2] + words[-(length - length // 2):]
    ids = [1 + zlib.crc32(word.encode()) % (BUCKETS - 1) for word in words]
    return ids + [0] * (length - len(ids))


def parse_text_batch(rows):
    result = []
    for row in rows:
        choices, _ = extract(row, include_text=True)
        for c in choices:
            c['task_ids'] = encode_text(c.pop('task_text'), 192)
            c['query_ids'] = encode_text(c.pop('query_text'), 64)
            c['path_ids'] = [encode_text(p or 'CONTEXTFISH_OTHER_ACTION', 48) for p in c['paths']]
            c.pop('x'); c.pop('y')
        result.extend(choices)
    return result


def prepare(paths, output, baseline, workers):
    import numpy as np
    metadata = metadata_at(baseline)
    previous = {m['id']: i for i, m in enumerate(metadata)}
    groups = np.load(baseline / 'groups.npy')
    task = np.zeros((len(metadata), 192), dtype=np.int64)
    query = np.zeros((len(metadata), 64), dtype=np.int64)
    path = np.zeros((int(groups[-1]), 48), dtype=np.int64)
    seen = set()

    def consume(choices):
        for c in choices:
            key = c['id']
            if key not in previous:
                raise RuntimeError('Text extraction changed baseline choice population')
            if key in seen:
                continue
            seen.add(key)
            i = previous[key]
            if c['paths'] != metadata[i]['paths'] or c['split'] != metadata[i]['split']:
                raise RuntimeError('Text/numeric checkpoint alignment mismatch')
            task[i], query[i], path[groups[i]:groups[i+1]] = c['task_ids'], c['query_ids'], c['path_ids']

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        pending = set()
        for batch in batches(paths):
            pending.add(pool.submit(parse_text_batch, batch))
            if len(pending) >= workers * 2:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    consume(future.result())
        for future in as_completed(pending):
            consume(future.result())
    if seen != set(previous):
        raise RuntimeError(f'Missing {len(set(previous) - seen)} baseline choices')
    for name, value in [('task', task), ('query', query), ('path', path)]:
        np.save(output / (name + '.npy'), value)
    for name in ('x.npy', 'y.npy', 'groups.npy', 'split.npy', 'choices.metadata.jsonl.gz'):
        os.link(baseline / name, output / name)
    write_json(output / 'text-dataset.json', {'decisions': len(metadata), 'candidates': int(groups[-1]),
               'text_fields': ['checkpoint task', 'current query', 'exposed candidate path'],
               'future_information': 'next source choice labels only; no patch, grade, later read contents',
               'split': 'repository-disjoint, reused development holdout', 'baseline': str(baseline),
               'numeric_features': list(FEATURES), 'buckets': BUCKETS})


class Data:
    def __init__(self, root):
        import numpy as np
        self.root = Path(root)
        for name in ('x', 'y', 'groups', 'task', 'query', 'path'):
            setattr(self, name, np.load(self.root / (name + '.npy'), mmap_mode='r'))
        self.metadata = metadata_at(self.root)
        self.indices = {name: np.asarray(sorted([i for i,m in enumerate(self.metadata) if m['split']==name],
                                               key=lambda i: self.metadata[i]['id']))
                        for name in ('train', 'validation', 'test')}
        issues = Counter(m['instance'] for m in self.metadata if m['split']=='train')
        self.weight = np.asarray([1/issues[m['instance']] if m['split']=='train' else 1.
                                  for m in self.metadata], dtype=np.float32)
        self.weight /= self.weight[self.indices['train']].mean()
        train_rows = np.concatenate([np.arange(self.groups[i], self.groups[i+1]) for i in self.indices['train']])
        self.mean = np.asarray(self.x[train_rows].mean(axis=0))
        self.scale = np.maximum(self.x[train_rows].std(axis=0), .05)

    def batch(self, ids):
        import numpy as np
        import torch
        counts = np.diff(self.groups)[ids]
        rows = np.concatenate([np.arange(self.groups[i], self.groups[i+1]) for i in ids])
        owner = np.repeat(np.arange(len(ids)), counts)
        position = np.concatenate([np.arange(c) for c in counts])
        return tuple(torch.from_numpy(value) for value in (
            np.asarray((self.x[rows] - self.mean) / self.scale, dtype=np.float32),
            np.asarray(self.task[ids]), np.asarray(self.query[ids]), np.asarray(self.path[rows]),
            owner, position, self.y[rows].astype(np.float32), self.weight[ids], counts))


def predict(model, data, partition, batch_size=256):
    import numpy as np
    import torch
    model.eval()
    scores = np.zeros(len(data.y), dtype=np.float32)
    ids = data.indices[partition]
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            selected = ids[start:start+batch_size]
            x, task, query, path, owner, *_ = data.batch(selected)
            values = model(x, task, query, path, owner).numpy()
            rows = np.concatenate([np.arange(data.groups[i], data.groups[i+1]) for i in selected])
            scores[rows] = values
    return scores


def fit(item):
    root, config, threads, epochs = item
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(threads)
    import numpy as np
    import torch
    from choice_network import ChoiceNetwork, grouped_loss
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    root = Path(root)
    data = Data(root)
    model = ChoiceNetwork(dimension=config['dimension'], text=config['text'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best, stale = -1., 0
    history = []
    started = time.monotonic()
    for epoch in range(epochs):
        model.train()
        ids = rng.permutation(data.indices['train'])
        losses = []
        for start in range(0, len(ids), 128):
            x, task, query, path, owner, position, y, weights, counts = data.batch(ids[start:start+128])
            optimizer.zero_grad(set_to_none=True)
            loss = grouped_loss(model(x, task, query, path, owner), y, owner, position, weights, counts)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite listwise training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        scores = predict(model, data, 'validation')
        validation = metrics(scores, data.y, data.groups, data.metadata, 'validation')
        row = {'epoch': epoch+1, 'loss': float(np.mean(losses)), 'validation': validation,
               'seconds': time.monotonic()-started}
        history.append(row)
        if validation['issue_macro_top1'] > best:
            best, stale = validation['issue_macro_top1'], 0
            torch.save({'state_dict': model.state_dict(), 'config': config,
                        'numeric_mean': data.mean.tolist(), 'numeric_scale': data.scale.tolist()},
                       root / 'models' / (config['name'] + '.pt'))
        else:
            stale += 1
        write_json(root / 'models' / (config['name'] + '.json'),
                   {'status': 'training', 'config': config, 'history': history, 'best_validation_top1': best,
                    'parameters': sum(p.numel() for p in model.parameters()), 'threads': threads})
        print(json.dumps({'model': config['name'], **row}), flush=True)
        if stale >= 3:
            break
    result = {'status': 'complete', 'config': config, 'history': history, 'best_validation_top1': best,
              'parameters': sum(p.numel() for p in model.parameters()), 'threads': threads,
              'seconds': time.monotonic()-started}
    write_json(root / 'models' / (config['name'] + '.json'), result)
    return result


def benchmark_threads(output):
    """Measure complete training steps; reservations are not utilization."""
    import torch
    from choice_network import ChoiceNetwork, grouped_loss
    data = Data(output)
    batch = data.batch(data.indices['train'][:128])
    x, task, query, path, owner, position, y, weights, counts = batch
    measurements = []
    for threads in (1, 4, 8, 16, 24):
        torch.set_num_threads(threads)
        model = ChoiceNetwork()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        for step in range(12):
            if step == 2:
                started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss = grouped_loss(model(x, task, query, path, owner), y, owner, position, weights, counts)
            loss.backward(); optimizer.step()
        seconds = (time.monotonic() - started) / 10
        measurements.append({'threads': threads, 'seconds_per_128_decision_step': seconds})
    chosen = min(measurements, key=lambda row: row['seconds_per_128_decision_step'])['threads']
    write_json(output / 'thread-benchmark.json', {'measurements': measurements, 'chosen_threads': chosen,
               'limitation': 'Single-fit step benchmark; simultaneous fit scaling may differ.'})
    return chosen


def main(args):
    import numpy as np
    project = args.project_root.resolve()
    output = project / 'results' / ('text-training-' + os.environ['SLURM_JOB_ID'])
    output.mkdir(parents=True)
    (output / 'models').mkdir(exist_ok=True)
    stop, state = threading.Event(), {'stage': 'prepare'}
    reporter = threading.Thread(target=monitor, args=(output, stop, state), daemon=True)
    reporter.start()
    status = {'status': 'running', 'stage': 'prepare', 'started': time.time(), 'output': str(output),
              'purpose': 'behavioral representation ablation, not causal utility',
              'fit_workers': args.fit_workers, 'threads_per_fit': args.fit_threads}
    write_json(output / 'summary.json', status)
    try:
        lock = json.loads(Path(__file__).with_name('trajectories.lock.json').read_text())
        cache = project / 'datasets' / 'swe-agent-68195a145086'
        paths = [download(item, lock, cache) for item in lock['files']]
        baseline = project / 'results' / 'training-1073063'
        write_json(output / 'provenance.json', {'dataset_lock': lock, 'source_sha256': digest(Path(__file__)),
                   'extractor_sha256': digest(Path(__file__).parents[1] / 'trajectory_choices.py'),
                   'baseline_report_sha256': digest(baseline / 'training.json'),
                   'baseline_model_sha256': digest(baseline / 'models/gb-leaf15-iter250-l21.0.joblib'),
                   'input_columns': ['instance_id', 'model_name', 'trajectory'],
                   'excluded_transfer_repos': sorted(__import__('trajectory_choices').MUSE_REPOS),
                   'test_policy': 'reused repository-disjoint development test; evaluate selected fit only'})
        prepare(paths, output, baseline, args.parse_workers)
        state['stage'] = status['stage'] = 'fit'
        write_json(output / 'summary.json', status)
        configs = [{'name': f'{"text" if text else "dense"}-d{dimension}-s{seed}',
                    'text': text, 'dimension': dimension, 'seed': seed}
                   for text, dimension in ((False, 32), (True, 32), (True, 64)) for seed in (17, 31)]
        threads = args.fit_threads or benchmark_threads(output)
        workers = min(args.fit_workers, len(configs), max(1, 128 // threads))
        status.update(threads_per_fit=threads, fit_workers=workers)
        write_json(output / 'summary.json', status)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(fit, (str(output), config, threads, args.epochs)) for config in configs]
            fits = [future.result() for future in as_completed(futures)]
        winner = sorted(fits, key=lambda row: (-row['best_validation_top1'], row['config']['name']))[0]
        state['stage'] = status['stage'] = 'evaluate'
        import torch
        import joblib
        from choice_network import ChoiceNetwork
        from threadpoolctl import threadpool_limits
        torch.set_num_threads(threads)
        data = Data(output)
        model = ChoiceNetwork(dimension=winner['config']['dimension'], text=winner['config']['text'])
        saved = torch.load(output / 'models' / (winner['config']['name'] + '.pt'), weights_only=True)
        model.load_state_dict(saved['state_dict'])
        scores = predict(model, data, 'test')
        test = {'selected_neural': metrics(scores, data.y, data.groups, data.metadata, 'test')}
        baseline_model = joblib.load(baseline / 'models/gb-leaf15-iter250-l21.0.joblib')
        baseline_scores = np.zeros(len(data.y), dtype=np.float32)
        rows = np.concatenate([np.arange(data.groups[i], data.groups[i+1]) for i in data.indices['test']])
        with threadpool_limits(limits=threads):
            baseline_scores[rows] = baseline_model.predict_proba(data.x[rows])[:, 1]
        test['existing_hgb'] = metrics(baseline_scores, data.y, data.groups, data.metadata, 'test')
        status.update(status='complete', stage='complete', fits=fits, winner=winner['config'], test=test,
                      finished=time.time(), utilization=utilization(output),
                      deployment='none; selection behavior only, no evidence of net coding savings')
    except BaseException as exc:
        status.update(status='error', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop.set(); reporter.join(timeout=5)
        write_json(output / 'summary.json', status)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--parse-workers', type=int, default=64)
    p.add_argument('--fit-workers', type=int, default=6)
    p.add_argument('--fit-threads', type=int, default=0)
    p.add_argument('--epochs', type=int, default=12)
    main(p.parse_args())
