"""CPU behavioral warm-start, not a causal context-utility model.

Only three public columns are read: instance_id, model_name, trajectory.
Commands and reasoning in trajectories are never executed. Inputs are numeric
past-state/path features. Future source-choice requests supply labels only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from hashlib import sha256
import gzip
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trajectory_choices import FEATURES, extract


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def digest(path):
    value = sha256()
    with path.open('rb') as reader:
        for block in iter(lambda: reader.read(4 << 20), b''):
            value.update(block)
    return value.hexdigest()


def download(item, lock, cache):
    target = cache / Path(item['path']).name
    if target.exists() and target.stat().st_size == item['size'] and digest(target) == item['sha256']:
        return target
    url = f"https://huggingface.co/datasets/{lock['dataset']}/resolve/{lock['revision']}/{item['path']}"
    temporary = target.with_suffix('.part')
    value, size = sha256(), 0
    try:
        with urlopen(url, timeout=60) as response, temporary.open('wb') as writer:
            for block in iter(lambda: response.read(1 << 20), b''):
                size += len(block)
                if size > item['size']:
                    raise ValueError('Download exceeds locked size')
                writer.write(block)
                value.update(block)
        if size != item['size'] or value.hexdigest() != item['sha256']:
            raise ValueError('Dataset hash/size mismatch')
        temporary.replace(target)
        print(json.dumps({'downloaded': target.name, 'bytes': size}), flush=True)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def parse_batch(rows):
    choices, counts = [], Counter()
    for row in rows:
        decisions, stats = extract(row)
        choices.extend(decisions)
        counts.update(stats)
    return choices, dict(counts)


def batches(paths, batch_size=32):
    import pyarrow.parquet as pq
    for path in paths:
        source = pq.ParquetFile(path)
        for batch in source.iter_batches(batch_size=batch_size, columns=['instance_id', 'model_name', 'trajectory'], use_threads=False):
            yield batch.to_pylist()


def extract_dataset(paths, output, workers):
    started = time.monotonic()
    seen, instances, repos, policies = set(), set(), set(), Counter()
    counts = Counter()
    arrays, labels, groups, metadata = [], [], [0], []
    rows_seen = 0
    def consume(result):
        nonlocal rows_seen
        choices, stats = result
        counts.update(stats)
        for choice in choices:
            if choice['id'] in seen:
                counts['duplicate_decisions'] += 1
                continue
            seen.add(choice['id'])
            instances.add(choice['instance'])
            repos.add(choice['repo'])
            policies[choice['policy']] += 1
            arrays.extend(choice.pop('x'))
            labels.extend(choice.pop('y'))
            groups.append(len(labels))
            metadata.append(choice)
            stream.write(json.dumps(choice, separators=(',', ':')) + '\n')
        if len(metadata) // 5000 > consume.last:
            consume.last = len(metadata) // 5000
            print(json.dumps({'stage': 'extract', 'unique_decisions': len(metadata), 'candidate_rows': len(labels)}), flush=True)
    consume.last = 0
    with gzip.open(output / 'choices.metadata.jsonl.gz', 'wt') as stream:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            pending = set()
            for batch in batches(paths):
                rows_seen += len(batch)
                pending.add(pool.submit(parse_batch, batch))
                if len(pending) >= workers * 2:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        consume(future.result())
            for future in as_completed(pending):
                consume(future.result())
    import numpy as np
    # Completion order must not determine learner order or tie-breaking.
    x, y = np.asarray(arrays, dtype=np.float32), np.asarray(labels, dtype=np.uint8)
    del arrays, labels
    weights = np.empty(len(y), dtype=np.float32)
    split = np.empty(len(y), dtype=np.uint8)
    decision_counts = Counter(m['instance'] for m in metadata)
    codes = {'train': 0, 'validation': 1, 'test': 2}
    for m, a, b in zip(metadata, groups, groups[1:]):
        weights[a:b] = 1 / (decision_counts[m['instance']] * (b-a))
        split[a:b] = codes[m['split']]
    # Normalize training weight scale so regularization strengths are interpretable.
    for code in range(3):
        mask = split == code
        if not mask.any():
            raise RuntimeError('A repository partition has no examples')
        weights[mask] /= weights[mask].mean()
    for name, value in [('x', x), ('y', y), ('weights', weights), ('split', split), ('groups', np.asarray(groups, dtype=np.int64))]:
        np.save(output / (name + '.npy'), value)
    summary = {'rows_read': rows_seen, 'unique_decisions': len(metadata), 'candidate_rows': len(y),
               'distinct_issues': len(instances), 'distinct_repositories': len(repos), 'policy_decisions': dict(policies),
               'split_decisions': dict(Counter(m['split'] for m in metadata)),
               'split_repositories': {name: sorted({m['repo'] for m in metadata if m['split']==name}) for name in codes},
               'parse_workers': workers, 'seconds': time.monotonic()-started, 'counts': dict(counts), 'features': list(FEATURES)}
    write_json(output / 'dataset.json', summary)
    return summary


def metrics(scores, y, groups, metadata, partition):
    """Issue-macro next-request top1/MRR, plus conditional source-choice accuracy."""
    by_issue = {}
    for m, a, b in zip(metadata, groups, groups[1:]):
        if m['split'] != partition:
            continue
        order = sorted(range(int(a), int(b)), key=lambda index: (-float(scores[index]), index))
        rank = next(i+1 for i,index in enumerate(order) if y[index])
        entry = by_issue.setdefault(m['instance'], [])
        entry.append((int(bool(y[order[0]])), 1/rank, int(not y[int(b)-1]), int(order[0]==int(b)-1)))
    if not by_issue:
        return {'issues': 0, 'decisions': 0}
    average = lambda values: sum(values)/len(values)
    source = [average([v[0] for v in values if v[2]]) for values in by_issue.values() if any(v[2] for v in values)]
    other = [average([v[0] for v in values if not v[2]]) for values in by_issue.values() if any(not v[2] for v in values)]
    return {'issues': len(by_issue), 'decisions': sum(map(len, by_issue.values())),
            'issue_macro_top1': average([average([v[0] for v in values]) for values in by_issue.values()]),
            'issue_macro_mrr': average([average([v[1] for v in values]) for values in by_issue.values()]),
            'source_choice_top1': average(source) if source else None, 'other_top1': average(other) if other else None}


def metadata_at(root):
    with gzip.open(root / 'choices.metadata.jsonl.gz', 'rt') as reader:
        return [json.loads(line) for line in reader]


def fit_model(item):
    """Independent fits share read-only mmap; native parallelism is bounded."""
    root, name, params, threads = item
    os.environ['OMP_NUM_THREADS'] = str(threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(threads)
    import numpy as np
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    root = Path(root)
    x, y, weights, split, groups = [np.load(root / (n+'.npy'), mmap_mode='r') for n in ('x', 'y', 'weights', 'split', 'groups')]
    metadata = metadata_at(root)
    mask = split == 0
    # Stable row ordering independent of asynchronous extraction completion.
    order = np.concatenate([np.arange(groups[i], groups[i+1]) for i in sorted(range(len(metadata)), key=lambda i: metadata[i]['id']) if metadata[i]['split']=='train'])
    started = time.monotonic()
    with threadpool_limits(limits=threads):
        if name.startswith('linear'):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=params['C'], max_iter=500, random_state=17))
            model.fit(x[order], y[order], logisticregression__sample_weight=weights[order])
        else:
            model = HistGradientBoostingClassifier(early_stopping=False, max_iter=params['iterations'], max_leaf_nodes=params['leaves'],
                                                   l2_regularization=params['l2'], learning_rate=.08, random_state=17)
            model.fit(x[order], y[order], sample_weight=weights[order])
        validation_mask = split == 1
        scores = np.zeros(len(y), dtype=np.float32)
        scores[validation_mask] = model.predict_proba(x[validation_mask])[:, 1]
        evaluation = metrics(scores, y, groups, metadata, 'validation')
        sample = x[validation_mask][:1000]
        timer = time.perf_counter()
        for _ in range(10):
            model.predict_proba(sample)
        inference = (time.perf_counter()-timer)/10
        joblib.dump(model, root / 'models' / (name+'.joblib'), compress=3)
    result = {'name': name, 'parameters': params, 'threads': threads, 'seconds': time.monotonic()-started,
              'validation': evaluation, 'warm_seconds_per_1000_candidates': inference, 'training_candidate_rows': int(mask.sum())}
    write_json(root / 'models' / (name+'.json'), result)
    return result


def select_winner(fits):
    return sorted(fits, key=lambda row: (-row['validation']['issue_macro_top1'], row['warm_seconds_per_1000_candidates'], row['name']))[0]


def train_models(output, workers, threads, reuse_fits=False):
    import numpy as np
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    output.joinpath('models').mkdir(exist_ok=reuse_fits)
    settings = [(f'linear-c{c}', {'C': c}) for c in (.1, 1., 10.)]
    settings += [(f'gb-leaf{leaf}-iter{iterations}-l2{l2}', {'leaves': leaf, 'iterations': iterations, 'l2': l2})
                 for leaf in (7, 15, 31) for iterations in (100, 250) for l2 in (1., 10.)]
    started = time.monotonic()
    benchmark=[]
    if reuse_fits:
        previous=json.loads((output/'thread-benchmark.json').read_text())
        benchmark=previous['measurements'];threads=previous['chosen_threads']
    if threads == 0:
        x,y,weights,split=[np.load(output/(n+'.npy'),mmap_mode='r') for n in ('x','y','weights','split')]
        mask=split==0
        train_x,train_y,train_weights=x[mask],y[mask],weights[mask]
        for count in (1,4,16):
            with threadpool_limits(limits=count):
                probe=HistGradientBoostingClassifier(early_stopping=False,max_iter=40,max_leaf_nodes=15,l2_regularization=1.,random_state=17)
                timer=time.perf_counter()
                probe.fit(train_x,train_y,sample_weight=train_weights)
                benchmark.append({'threads':count,'seconds':time.perf_counter()-timer,'rows':len(train_y),'iterations':40})
        threads=min(benchmark,key=lambda item:item['seconds'])['threads']
        write_json(output/'thread-benchmark.json',{'measurements':benchmark,'chosen_threads':threads,
                   'limitation':'Full training rows, 40 iterations per probe; predicts single-fit speed, not a serial versus parallel campaign speedup.'})
        del train_x,train_y,train_weights,x,y,weights,split,probe
        print(json.dumps({'thread_benchmark':benchmark,'chosen_threads':threads}),flush=True)
    workers=min(workers,len(settings),max(1,128//threads))
    fits = []
    if reuse_fits:
        for name,params in settings:
            result=json.loads((output/'models'/(name+'.json')).read_text())
            if result['parameters']!=params or not (output/'models'/(name+'.joblib')).is_file():
                raise RuntimeError('Cached fit does not match requested configuration')
            fits.append(result)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            pending = [pool.submit(fit_model, (str(output), name, params, threads)) for name,params in settings]
            for future in as_completed(pending):
                result = future.result()
                fits.append(result)
                print(json.dumps({'fit': result}), flush=True)
    # Winner selection reads validation scores only. The test is evaluated once.
    winner = select_winner(fits)
    x, y, split, groups = [np.load(output / (n+'.npy'), mmap_mode='r') for n in ('x', 'y', 'split', 'groups')]
    metadata = metadata_at(output)
    model = joblib.load(output / 'models' / (winner['name']+'.joblib'))
    test_scores = np.zeros(len(y), dtype=np.float32)
    with threadpool_limits(limits=threads):
        test_scores[split==2] = model.predict_proba(x[split==2])[:,1]
    first = x[:,1].copy()  # reciprocal rank; OTHER receives zero.
    lexical = 2*x[:,5] + 2*x[:,7] + 3*x[:,9] + x[:,1] + x[:,6] + x[:,8]
    other = x[:,0].copy()
    results = {'winner_by_validation': winner, 'fits': fits, 'seconds': time.monotonic()-started,
               'fit_workers':workers,'fit_threads':threads,'thread_benchmark':benchmark,'reused_fits':reuse_fits,
               'validation': {}, 'test': {},
               'limitations': 'Observed next open request, not productive source consumption or causal utility. Repository-disjoint source-policy test; no model deployment or new Muse continuations.'}
    for partition in ('validation','test'):
        for name, scores in [('first_result',first),('lexical_path',lexical),('always_other',other)]:
            results[partition][name] = metrics(scores,y,groups,metadata,partition)
    results['test']['selected_model'] = metrics(test_scores,y,groups,metadata,'test')
    write_json(output / 'training.json', results)
    return results


def monitor(output, stop, state):
    with (output / 'resources.jsonl').open('w') as stream:
        while not stop.is_set():
            memory = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
            stream.write(json.dumps({'time': time.time(), 'stage': state['stage'],
                                     'cpu': Path('/proc/stat').read_text().splitlines()[0],
                                     'mem_available': memory.get('MemAvailable'), 'load': os.getloadavg()})+'\n')
            stream.flush()
            stop.wait(5)


def utilization(output):
    rows = [json.loads(line) for line in (output/'resources.jsonl').read_text().splitlines()]
    by_stage = {}
    for a,b in zip(rows,rows[1:]):
        if a['stage'] != b['stage']:
            continue
        x = list(map(int,a['cpu'].split()[1:9])); y = list(map(int,b['cpu'].split()[1:9]))
        delta = [v-u for u,v in zip(x,y)]; total=sum(delta)
        if total:
            by_stage.setdefault(a['stage'],[]).append((100*(total-delta[3]-delta[4])/total, b['time']-a['time']))
    return {stage: {'mean_node_cpu_percent': sum(u*t for u,t in values)/sum(t for u,t in values),
                    'peak_sample_cpu_percent': max(u for u,t in values), 'samples':len(values)} for stage,values in by_stage.items()}


def main(args):
    if not os.environ.get('SLURM_JOB_ID') or platform.machine() != 'aarch64':
        raise RuntimeError('Requires an allocated Vista ARM compute node')
    project = args.project_root.resolve()
    output = project / 'results' / ('training-'+os.environ['SLURM_JOB_ID'])
    output.mkdir(parents=True,exist_ok=False)
    state = {'stage':'download'}
    stop = threading.Event()
    reporter = threading.Thread(target=monitor,args=(output,stop,state),daemon=True)
    reporter.start()
    status = {'status':'running','stage':'download','job':os.environ['SLURM_JOB_ID'],'started':time.time(), 'source':str(Path(__file__).resolve()),
              'parse_workers':args.parse_workers,'fit_workers':args.fit_workers,'fit_threads':args.fit_threads}
    write_json(output/'summary.json',status)
    try:
        lock_path = Path(__file__).with_name('trajectories.lock.json')
        lock = json.loads(lock_path.read_text())
        write_json(output/'dataset.lock.json',lock)
        write_json(output/'provenance.json',{'python':sys.version,'host':platform.node(), 'architecture':platform.machine(),
                   'features_sha256':digest(Path(__file__).resolve().parents[1]/'trajectory_choices.py'),
                   'trainer_sha256':digest(Path(__file__)), 'cpu_affinity':sorted(os.sched_getaffinity(0)),
                   'versions':{name:version(name) for name in ('numpy','scipy','scikit-learn','pyarrow','joblib','threadpoolctl')},
                   'input_columns':['instance_id','model_name','trajectory'], 'target':'next explicit open request or OTHER',
                   'excluded_transfer_repos':sorted(__import__('trajectory_choices').MUSE_REPOS)})
        if args.reuse_run:
            previous=args.reuse_run.resolve()
            if previous.parent!=project/'results':
                raise RuntimeError('Reuse is restricted to this project results directory')
            provenance=json.loads((previous/'provenance.json').read_text())
            if provenance['features_sha256']!=digest(Path(__file__).resolve().parents[1]/'trajectory_choices.py') or json.loads((previous/'dataset.lock.json').read_text())!=lock:
                raise RuntimeError('Reuse source features or dataset do not match')
            if provenance['versions']!={name:version(name) for name in provenance['versions']}:
                raise RuntimeError('Reuse dependency versions do not match')
            for name in ('x.npy','y.npy','weights.npy','split.npy','groups.npy','choices.metadata.jsonl.gz','dataset.json','thread-benchmark.json'):
                os.link(previous/name,output/name)
            (output/'models').mkdir()
            for path in (previous/'models').iterdir():
                if path.is_file() and path.suffix in ('.joblib','.json'):
                    os.link(path,output/'models'/path.name)
            status['resumed_from']=str(previous)
            status['dataset']=json.loads((output/'dataset.json').read_text())
        else:
            cache=project/'datasets'/('swe-agent-'+lock['revision'][:12]);cache.mkdir(parents=True,exist_ok=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                paths=list(pool.map(lambda item:download(item,lock,cache),lock['files']))
            status['stage']=state['stage']='extract'
            write_json(output/'summary.json',status)
            status['dataset']=extract_dataset(paths,output,args.parse_workers)
        write_json(output/'summary.json',status)
        status['stage']=state['stage']='fit'
        write_json(output/'summary.json',status)
        trained=train_models(output,args.fit_workers,args.fit_threads,reuse_fits=bool(args.reuse_run))
        status.update(status='complete',stage='complete',winner=trained['winner_by_validation']['name'],test=trained['test'],
                      fit_threads=trained['fit_threads'],fit_workers=trained['fit_workers'])
    except Exception as error:
        status.update(status='failed',error=str(error))
        (output/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        stop.set();reporter.join()
        status.update(ended=time.time(),resources=utilization(output))
        write_json(output/'summary.json',status)
        print(json.dumps(status),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--parse-workers',type=int,default=96)
    parser.add_argument('--fit-workers',type=int,default=15)
    parser.add_argument('--fit-threads',type=int,default=0,help='0 benchmarks 1/4/16 threads before fitting')
    parser.add_argument('--reuse-run',type=Path,help='Reuse matching feature arrays and completed fits from this project')
    main(parser.parse_args())
