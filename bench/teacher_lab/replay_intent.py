"""Replay recorded development searches; no new agent outcomes or training labels."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from bench.teacher_lab.intent_selector import SearchIntentSelector
from bench.teacher_lab.student_selector import SpecificSearchGate
from bench.teacher_lab.agent_pilot import INPUT_SHA
from bench.vista.campaign import unpack
from bench.opencode_probe_selector import tool_outputs, result_text


def replay(archive, roots, output):
    if sha256(archive.read_bytes()).hexdigest() != INPUT_SHA:
        raise ValueError('Source archive mismatch')
    output.mkdir(parents=True, exist_ok=False)
    rows=[]
    with tempfile.TemporaryDirectory(prefix='contextfish-intent-replay-') as temp:
        temp=Path(temp).resolve(); inputs=temp/'inputs'; unpack(archive, inputs)
        tasks={t['id']: t for t in json.loads((inputs/'tasks.json').read_text())['tasks']}
        bases={}
        for root in roots:
            for attempt in sorted((root/'attempts').iterdir()):
                task_id=attempt.name.rsplit('--',1)[0]
                if task_id not in bases:
                    snapshot=inputs/tasks[task_id]['snapshot']
                    if sha256(snapshot.read_bytes()).hexdigest()!=tasks[task_id]['snapshot_sha256']:
                        raise ValueError('Task snapshot mismatch')
                    bases[task_id]=temp/task_id; unpack(snapshot, bases[task_id])
                base=bases[task_id]
                wire=[json.loads(l) for l in (attempt/'wire.jsonl').read_text().splitlines()]
                decision=next((r for r in wire if r['type']=='selection'),None)
                if decision is None: continue
                request=json.loads((attempt/'request.json').read_text())
                original=json.loads((attempt/f"request-original-{decision['requestID']:03}.json").read_text())
                previous=[]
                for item,key,call_id,_,_ in tool_outputs(original):
                    if call_id==decision['call_id']: break
                    previous.append(result_text(item.get(key)).replace(request['workspace'],str(base)))
                old=decision['selection']['selected']
                for candidate in old:
                    if sha256((base/candidate['path']).read_bytes()).hexdigest()!=candidate['source_sha256']:
                        raise ValueError('Base replay cannot verify previously selected source')
                selector=SpecificSearchGate(SearchIntentSelector())
                new=selector(base,tasks[task_id]['task'],decision['query']['pattern'],
                             decision['original'].replace(request['workspace'],str(base)),previous)
                rows.append({'attempt':str(attempt), 'task':task_id, 'query':decision['query'],
                             'before':[{'path':c['path'],'symbol':c.get('symbol'),'start':c['start'],'end':c['end']} for c in old],
                             'after':new, 'recorded_selected_file_hashes_match_snapshot':True,
                             'limitation':'Base-snapshot search replay, not a restored full checkpoint or new agent continuation.'})
    report={'selector':SearchIntentSelector.version,'source_archive_sha256':INPUT_SHA,
            'replayed_searches':len(rows),'rows':rows,
            'limits':['Reused development traces only; no held-out public test accessed.',
                      'Changed selections are not evidence of usefulness or efficiency.',
                      'No future grades, patches or reads enter selection.']}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'searches':len(rows),'output':str(output)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--roots',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); replay(args.archive,args.roots,args.output)
