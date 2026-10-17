"""Export bounded checkpoint-only views from existing audited agent evidence.

Never exports credentials, patches, later tool results, or grading text. Source
reconstruction is refused after any potentially mutating earlier tool call.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


def tool_views(body):
    calls = {}
    if isinstance(body.get('input'), list):
        for item in body['input']:
            if not isinstance(item, dict):
                continue
            if item.get('type') == 'function_call':
                calls[item.get('call_id')] = (item.get('name'), item.get('arguments'))
            elif item.get('type') == 'function_call_output':
                name, args = calls.get(item.get('call_id'), (None, None))
                yield item.get('call_id'), name, args, item.get('output', '')
    else:
        for item in body.get('messages', []):
            for call in item.get('tool_calls', []) or []:
                function = call.get('function', {})
                calls[call.get('id')] = (function.get('name'), function.get('arguments'))
            if item.get('role') == 'tool':
                name, args = calls.get(item.get('tool_call_id'), (None, None))
                yield item.get('tool_call_id'), name, args, item.get('content', '')


def as_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return '\n'.join(i.get('text', '') for i in value if isinstance(i, dict))
    return ''


def export(project, tasks, output, limit=100):
    task_by_id = {t['id']: t for t in tasks}
    rows, skipped = [], Counter()
    for directory in sorted((project / 'results').glob('*/attempts/*')):
        if len(rows) >= limit:
            break
        task = next((t for key, t in task_by_id.items() if directory.name.startswith(key + '--')), None)
        if not task or not (directory / 'audit.json').exists():
            continue
        audit = json.loads((directory / 'audit.json').read_text())
        if audit.get('status') != 'complete':
            skipped['audit_not_complete'] += 1
            continue
        wire = directory / 'wire.jsonl'
        if not wire.exists():
            continue
        events = [json.loads(line) for line in wire.read_text().splitlines() if line.strip()]
        event = next((r for r in events if r.get('type') == 'selection'), None)
        if not event:
            skipped['no_checkpoint'] += 1
            continue
        request = directory / f"request-original-{event['requestID']:03}.json"
        raw = request.read_bytes()
        body = json.loads(raw)
        previous, risky = [], False
        for identifier, name, args, text in tool_views(body):
            if identifier == event['call_id']:
                break
            # Shell execution is conservatively unknown, even if it looks like
            # a harmless read. Never execute commands to reconstruct a state.
            if name not in ('read', 'read_file', 'grep', 'glob', 'list', 'ls', 'todoread', 'todowrite'):
                risky = True
            previous.append(as_text(text))
        else:
            skipped['call_not_found'] += 1
            continue
        if risky:
            skipped['potential_precheckpoint_mutation'] += 1
            continue
        origin = json.loads((directory / 'request.json').read_text())
        old_root = origin.get('workspace', '')
        def clean(text):
            return text.replace(old_root + '/', '') if old_root else text
        selection = event.get('selection', {})
        spans = selection.get('selected', [])[:]
        for option in (selection.get('randomization') or {}).get('action_space', []):
            spans.extend(option.get('spans', []))
        hashes = {s['path']: s['source_sha256'] for s in spans if s.get('source_sha256')}
        query = event.get('query', {})
        if isinstance(query, str):
            query = json.loads(query)
        rows.append({
            'schema': 'contextfish.teacher-checkpoint.v1',
            'id': str(directory.relative_to(project)), 'task_id': task['id'],
            'task': task['task'].split('\n\nEnvironment note:', 1)[0],
            'query': str(query.get('pattern', '')), 'search_output': clean(event['original']),
            'previous_outputs': [clean(s) for s in previous],
            'base_commit': task['base_commit'], 'model': origin.get('model'),
            'source_file_hashes': hashes,
            'request_sha256': sha256(raw).hexdigest(),
            'source_state': 'base snapshot; no potentially mutating earlier completed tool calls',
            'split': 'reused development observations; not independent confirmation',
            'delivered_by_original_run': event.get('delivered', False),
        })
    output.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    report = {'exported': len(rows), 'tasks': len({r['task_id'] for r in rows}), 'skipped': dict(skipped)}
    output.with_suffix('.summary.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    document = json.loads(args.tasks.read_text())
    print(json.dumps(export(args.project, document['tasks'], args.output, args.limit)))
