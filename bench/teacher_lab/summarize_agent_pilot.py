"""Summarize observed pilot evidence without imputing unknown usage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(root):
    root=Path(root).resolve()
    report=[]
    examples=[]
    for outcome in rows(root/'outcomes.jsonl'):
        evidence=root/'attempts'/(outcome['task']+'--'+outcome['policy'])
        wire=rows(evidence/'wire.jsonl')
        decision=next((r for r in wire if r['type']=='selection'),None)
        summary=json.loads((evidence/'summary.json').read_text())
        request=json.loads((evidence/'request.json').read_text())
        selected=decision['selection']['selected'] if decision and decision['delivered'] else []
        overlaps=[]
        first_edit=None
        if selected:
            workspace=Path(request['workspace']).resolve()
            for event in rows(evidence/'agent.jsonl'):
                part=event.get('part',{})
                if event.get('type')!='tool_use' or event['timestamp']/1000<decision['time']:
                    continue
                if part.get('tool') in ('edit','write') and first_edit is None:
                    first_edit=event['timestamp']/1000-decision['time']
                if part.get('tool')!='read':continue
                args=part.get('state',{}).get('input',{})
                raw=Path(args.get('path',''))
                raw=raw if raw.is_absolute() else workspace/raw
                try:relative=str(raw.resolve().relative_to(workspace))
                except ValueError:continue
                start=max(1,args.get('offset',1));end=start+min(2000,args.get('limit',2000))-1
                for candidate in selected:
                    if relative==candidate['path'] and start<=candidate['end'] and end>=candidate['start']:
                        overlaps.append({'candidate_id':candidate['id'],'path':relative,
                            'selected_range':[candidate['start'],candidate['end']],
                            'read_range':[start,end],
                            'covers_full_selected_range':start<=candidate['start'] and end>=candidate['end'],
                            'seconds_after_delivery':event['timestamp']/1000-decision['time'],
                            'before_first_native_edit_or_write':first_edit is None})
        complete=summary['usage_complete'] and outcome.get('tokens') is not None
        report.append({**outcome,'complete_usage':complete,
            'cache_details_reported':summary['usage_detail_observability']['cache_complete'],
            'reasoning_details_reported':summary['usage_detail_observability']['reasoning_complete'],
            'inserted_tokens_proxy':decision['selection']['tokens'] if selected else 0,
            'delivered_spans':len(selected),'selected_source':[{'path':c['path'],'symbol':c.get('symbol'),
                'start':c['start'],'end':c['end'],'score':c['score']} for c in selected],
            'later_native_read_overlaps':overlaps,'seconds_to_first_native_edit_attempt_after_delivery':first_edit})
        if decision:
            examples.append({'task':outcome['task'],'policy':outcome['policy'],'query':decision['query'],
                'delivered':decision['delivered'],'selection':decision['selection'],
                'labels_separate_from_features':{'grade':outcome['grade'],'calls':outcome['calls'],
                    'usage_complete':complete,'status':outcome['status']},
                'meaning':'A policy outcome and ranking trace, not a per-candidate causal utility label.'})
    output={'attempts':len(report),'independently_passing_patches':sum(r['grade']=='passed' for r in report),
        'complete_usage_attempts':sum(r['complete_usage'] for r in report),
        'censored_attempts':sum(r['status']=='censored' for r in report),'rows':report,
        'limits':[f"{len({r['task'] for r in report})} reused tasks; not correctness parity or independent confirmation.",
                  'Full-task policies, not identical-checkpoint forks.',
                  'Keep hosts separate; do not pool their resource totals as matched replicates.',
                  'Read overlaps are syntactic diagnostics; later edits or shell actions may change source.',
                  'No total-cost percentage is estimated with censored usage.']}
    (root/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    (root/'ranking-examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    result=summarize(parser.parse_args().root)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
