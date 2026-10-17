"""Parallel source-verified upstream teacher comparisons on allocated CPUs."""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import resource
import tarfile
import tempfile
import time

from bench.teacher_lab.compare import compare

INPUT_SHA = '25a7d175326cf6dd0d14f2b6bc91f11643f545cab09814e890608264957162b0'


def extract_sources(archive, destination):
    if sha256(archive.read_bytes()).hexdigest() != INPUT_SHA:
        raise ValueError('Frozen campaign input hash mismatch')
    with tarfile.open(archive) as outer:
        tasks = json.load(outer.extractfile('tasks.json'))['tasks']
        for task in tasks:
            source = outer.extractfile(task['snapshot']).read()
            if sha256(source).hexdigest() != task['snapshot_sha256']:
                raise ValueError('Snapshot hash mismatch: ' + task['id'])
            root = destination / task['id']
            root.mkdir(parents=True)
            with tarfile.open(fileobj=io.BytesIO(source)) as tree:
                # Repository links are unnecessary for these source-only probes.
                for member in tree.getmembers():
                    path = Path(member.name)
                    if path.is_absolute() or '..' in path.parts:
                        raise ValueError('Unsafe archive path')
                    if member.isfile() or member.isdir():
                        tree.extract(member, root, filter='data')
    return tasks


def worker(args):
    checkpoints, snapshots, source, output = args
    started = time.monotonic()
    report = compare(checkpoints, snapshots, source / 'upstream', source / 'upstream-lock.json', output)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    report['worker_usage'] = {'cpu_seconds': usage.ru_utime + usage.ru_stime,
                              'wall_seconds': time.monotonic() - started,
                              'peak_rss_kib': usage.ru_maxrss}
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = args.project / 'teacher-checkpoints-v1.jsonl'
    grouped = defaultdict(list)
    for line in checkpoint_path.read_text().splitlines():
        row = json.loads(line)
        grouped[row['task_id']].append(row)
    started, reports = time.monotonic(), []
    with tempfile.TemporaryDirectory(prefix='contextfish-teacher-snapshots-', dir='/tmp') as temp:
        snapshots = Path(temp)
        tasks = extract_sources(args.project / 'campaign-inputs.tgz', snapshots)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(grouped))) as pool:
            futures = [pool.submit(worker, (rows, snapshots, args.source, args.output / task))
                       for task, rows in grouped.items()]
            for future in as_completed(futures):
                report = future.result()
                reports.append(report)
                print(json.dumps({'completed_tasks': len(reports), 'counts': report['counts']}), flush=True)
    for name in ('teachers.jsonl', 'candidates.jsonl'):
        with (args.output / name).open('wb') as target:
            for task in sorted(grouped):
                target.write((args.output / task / name).read_bytes())
    counts = Counter()
    for report in reports:
        counts.update(report['counts'])
    summary = {'schema': 'contextfish.parallel-teachers.v1', 'counts': dict(counts),
               'checkpoints': sum(len(rows) for rows in grouped.values()),
               'tasks': len(grouped), 'workers': args.workers,
               'wall_seconds': time.monotonic() - started,
               'worker_cpu_seconds': sum(r['worker_usage']['cpu_seconds'] for r in reports),
               'checkpoint_sha256': sha256(checkpoint_path.read_bytes()).hexdigest(),
               'input_sha256': INPUT_SHA, 'snapshots': tasks,
               'slurm_job_id': os.getenv('SLURM_JOB_ID'), 'slurm_step_id': os.getenv('SLURM_STEP_ID'),
               'exclusions': [e for r in reports for e in r['exclusions']],
               'limits': ['Shadow teacher preferences, not measured agent benefits',
                          'Existing collector shares the allocation; wall time is not isolated']}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
