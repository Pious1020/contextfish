"""Frozen behavioral transfer evaluation on completed control Muse traces.

Never reads patches, graders, or success labels. Incomplete/provider-failed runs
are excluded and counted. This is not a coding-outcome or intervention study.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trajectory_choices import candidates, decision, normalize
from train_choices import metrics, write_json


def extract_events(request, outcome, events):
    root=request['workspace']
    issue=request['prompt'].split('\n\nExecution environment:',1)[0]
    messages=OrderedDict()
    for event in events:
        part=event.get('part',{})
        identifier=part.get('messageID')
        if not identifier:
            continue
        group=messages.setdefault(identifier,{'finished':False,'tools':OrderedDict()})
        if event.get('type')=='step_finish':
            group['finished']=True
        if event.get('type')=='tool_use' and part.get('state',{}).get('status')=='completed':
            group['tools'][part['id']]=part
    groups=list(messages.values())
    reads, exposures, counts=Counter(),Counter(),Counter()
    choices=[]
    for step, group in enumerate(groups):
        for part in group['tools'].values():
            if part['tool']=='read':
                arguments=part['state']['input']
                path=normalize(arguments.get('path') or arguments.get('filePath'),root,root)
                if path: reads[path]+=1
        current_exposures=[]
        for part in group['tools'].values():
            if part['tool'] not in ('grep','glob'):
                continue
            counts['searches']+=1
            state=part['state']
            query=state['input'].get('pattern')
            exposed=candidates(state.get('output',''),root,root)
            if not query or not exposed or len(exposed)>64:
                counts['unparsed_or_oversize_search']+=1
                continue
            current_exposures.extend(p for p,_ in exposed)
            if step+1>=len(groups) or not groups[step+1]['finished']:
                counts['censored_next_message']+=1
                continue
            chosen=[]
            for following in groups[step+1]['tools'].values():
                if following['tool']=='read':
                    arguments=following['state']['input']
                    path=normalize(arguments.get('path') or arguments.get('filePath'),root,root)
                    if path: chosen.append(path)
            item=decision(outcome['task'],request['model'],query,issue,exposed,chosen,reads,exposures,step,part['tool'])
            item['split']='transfer'
            choices.append(item)
        exposures.update(current_exposures)
    return choices,dict(counts)


def evaluate(campaign, training):
    import numpy as np
    import joblib
    from threadpoolctl import threadpool_limits
    trained=json.loads((training/'training.json').read_text())
    winner=trained['winner_by_validation']['name']
    model=joblib.load(training/'models'/(winner+'.joblib'))
    x,y,groups,metadata=[],[],[0],[]
    counts=Counter()
    manifest=[]
    for path in sorted((campaign/'attempts').glob('*--control--*/outcome.json')):
        outcome=json.loads(path.read_text())
        if not outcome['queue_healthy'] or not outcome['usage_complete']:
            counts['excluded_incomplete_attempts']+=1
            continue
        directory=path.parent
        request_path=directory/'request.json'
        trace_path=directory/'agent.jsonl'
        request=json.loads(request_path.read_text())
        events=[json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        choices,stats=extract_events(request,outcome,events)
        counts.update(stats);counts['included_attempts']+=1
        manifest.append({'attempt':directory.name,'trace_sha256':sha256(trace_path.read_bytes()).hexdigest(),
                         'request_sha256':sha256(request_path.read_bytes()).hexdigest()})
        for item in choices:
            x.extend(item.pop('x'));y.extend(item.pop('y'));groups.append(len(y));metadata.append(item)
    if not x:
        raise RuntimeError('No auditable source-choice transfer examples')
    x=np.asarray(x,dtype=np.float32)
    with threadpool_limits(limits=1):
        selected=model.predict_proba(x)[:,1]
    scores={'selected_model':selected,'first_result':x[:,1], 'always_other':x[:,0],
            'lexical_path':2*x[:,5]+2*x[:,7]+3*x[:,9]+x[:,1]+x[:,6]+x[:,8]}
    report={'winner':winner,'counts':dict(counts),'attempt_manifest':manifest,
            'metrics':{name:metrics(values,y,groups,metadata,'transfer') for name,values in scores.items()},
            'limitation':'Behavioral transfer on reused Muse development tasks, not fresh confirmation, causal utility, correctness or efficiency. No parameters fitted here.'}
    write_json(training/'muse-transfer.json',report)
    print(json.dumps({'muse_transfer':{k:v for k,v in report.items() if k!='attempt_manifest'}}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--training',type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.campaign,args.training)
