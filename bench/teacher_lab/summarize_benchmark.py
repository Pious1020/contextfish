"""Descriptive trained-policy benchmark, retaining failures and unknown costs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.teacher_lab.summarize_agent_pilot import summarize

POLICIES=('control','bm25f','student')
TOKEN_KEYS=('input_tokens','cached_input_tokens','uncached_input_tokens','output_tokens','total_tokens')


def report(root):
    analysis=summarize(root)
    protocol=json.loads((root/'protocol.json').read_text())
    rows=analysis['rows'];tasks=protocol['tasks']
    summaries={}
    for policy in POLICIES:
        selected=[r for r in rows if r['policy']==policy]
        if not selected:continue
        expected=len(tasks)
        complete=(len(selected)==expected and all(r['complete_usage'] for r in selected))
        tokens={key:sum(r['tokens'][key] for r in selected) for key in TOKEN_KEYS} if complete else None
        seconds=[]; actual_student=[]
        for row in selected:
            evidence=root/'attempts'/(row['task']+'--'+row['policy'])
            seconds.append(json.loads((evidence/'summary.json').read_text())['seconds'])
            wire=[json.loads(l) for l in (evidence/'wire.jsonl').read_text().splitlines()]
            decisions=[r for r in wire if r['type']=='selection']
            if policy=='student':
                for d in decisions:
                    s=d['selection']
                    if s.get('model_sha256'):
                        if s['model_sha256']!=protocol['model_sha256'] or s.get('selector')!='source-student-v1':
                            raise ValueError('Trained arm used a different scorer')
                        actual_student.append({'task':row['task'],'model_config':s['model_config'],
                                               'model_sha256':s['model_sha256'],'delivered':d['delivered']})
        summaries[policy]={'attempts':len(selected),'expected_attempts':expected,
                           'passing_patches':sum(r['grade']=='passed' for r in selected),
                           'completed_agents':sum(r['status']=='complete' for r in selected),
                           'timeouts':sum(r['timed_out'] for r in selected),
                           'complete_usage_attempts':sum(r['complete_usage'] for r in selected),
                           'provider_calls':sum(r['calls'] for r in selected),
                           'agent_seconds_total':sum(seconds),
                           'delivered_attempts':sum(r['delivered'] for r in selected),
                           'tokens_all_attempts':tokens,'verified_trained_selections':actual_student}
    comparisons={}
    for baseline in ('control','bm25f'):
        if 'student' not in summaries or baseline not in summaries:continue
        student,base=summaries['student'],summaries[baseline]
        balanced=student['attempts']==base['attempts']==len(tasks)
        comparisons[baseline]={'balanced_all_tasks':balanced,
           'passing_patch_difference':student['passing_patches']-base['passing_patches'] if balanced else None,
           'calls_percent_change':100*(student['provider_calls']/base['provider_calls']-1) if balanced and base['provider_calls'] else None,
           'agent_seconds_percent_change':100*(student['agent_seconds_total']/base['agent_seconds_total']-1) if balanced else None,
           'token_percent_changes':{k:100*(student['tokens_all_attempts'][k]/base['tokens_all_attempts'][k]-1)
                                    if base['tokens_all_attempts'][k] else None for k in TOKEN_KEYS}
                                  if balanced and student['tokens_all_attempts'] and base['tokens_all_attempts'] else None,
           'token_differences':{k:student['tokens_all_attempts'][k]-base['tokens_all_attempts'][k] for k in TOKEN_KEYS}
                                  if balanced and student['tokens_all_attempts'] and base['tokens_all_attempts'] else None,
           'meaning':'Descriptive total over these reused tasks, not a general efficiency estimate or measured dollar bill.'}
    result={'model':protocol['model'],'model_sha256':protocol['model_sha256'],
            'tasks':tasks,'policies':summaries,'student_vs':comparisons,
            'per_task':[{'task':r['task'],'policy':r['policy'],'grade':r['grade'],'status':r['status'],
                        'calls':r['calls'],'delivered':r['delivered'],'tokens':r['tokens'],
                        'source':r['selected_source'],'read_overlaps':r['later_native_read_overlaps']} for r in rows],
            'limits':['Four reused development tasks from known repositories; no repository-held-out agent claim.',
                      'Keep hosts separate; all costs include failures, with missing usage left unknown.',
                      'Full-task policies with different search trajectories, not exact checkpoint forks.',
                      'The frozen student learns relevance, not conditional causal bundle utility.',
                      'Agent time includes in-loop selection and export, but excludes one-time Python/model startup and benchmark grading.',
                      'A missing or abstaining insertion cannot explain observed gains as context delivery benefits.']}
    (root/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    args=parser.parse_args();result=report(args.root)
    print(json.dumps({'policies':result['policies'],'student_vs':result['student_vs']},indent=2))
