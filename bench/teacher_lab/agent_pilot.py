"""Small real-agent mechanism screen; full-task policies, not exact forks."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vista'))
from bench.teacher_lab.student_selector import StudentSelector, BM25FSelector, SpecificSearchGate
from bench.teacher_lab.intent_selector import SearchIntentSelector
from campaign import unpack, init_tree, grade, source
from contextfish.benchmark import _init_snapshot
from contextfish.runner import collect_patch
from opencode_probe import run, write_json, records
from audit_post_search_study import audit_attempt

INPUT_SHA='25a7d175326cf6dd0d14f2b6bc91f11643f545cab09814e890608264957162b0'
TASKS=['more-itertools-1304','psf__requests-2148']
AVAILABLE_TASKS=[*TASKS,'psf__requests-1963','psf__requests-2317','pytest-dev__pytest-11143']
MODEL='opencode/longcat-2.5-preview-free'


def main(project, artifact, artifact_sha256, output, resume=False, query_gated=False, task_ids=None, policies=None, model=MODEL, issue_only=False):
    # Grading runs git apply from a disposable repository, so evidence and
    # patch paths must remain absolute even when invoked with CLI-relative paths.
    project,artifact,output=project.resolve(),artifact.resolve(),output.resolve()
    output.mkdir(parents=True,exist_ok=resume)
    task_ids=task_ids or TASKS
    policies=policies or ['control','bm25f','student']
    if not model.startswith('opencode/') or not model.endswith('-free'):
        raise ValueError('Explicit native free model required; no paid or automatic fallback')
    if len(task_ids)!=len(set(task_ids)) or len(policies)!=len(set(policies)):
        raise ValueError('Duplicate tasks or policies')
    if not set(task_ids)<=set(AVAILABLE_TASKS) or not set(policies)<=set(['control','bm25f','student','intent']):
        raise ValueError('Unsupported task or policy')
    protocol={'tasks':task_ids,'policies':policies,'model':model,
              'replicates':1,'wall_seconds_per_attempt':240,'seed':173,
              'model_sha256':artifact_sha256,'method':'interleaved full-task continuations; not identical checkpoint forks',
              'scope':'two reused development issues; a mechanism screen, not correctness parity or broad efficiency proof',
              'gates':'Stop on provider or unexplained integrity failure; preserve timeouts and unknown usage as censored.',
              'thresholds':{'bm25f':0.,'student':'0.5 relevance / 0 teacher-preference'},
              'budget_tokens_cl100k':1500,'max_selected_spans':2}
    if query_gated:
        protocol['search_gate']=SpecificSearchGate.version
        protocol['scope']='Targeted development smoke after query-gate repair; not independent outcome confirmation'
    if issue_only:
        protocol['selection_task']='issue text only; execution instructions excluded'
        protocol['scope']=f'{len(task_ids)} reused development issues; frozen trained scorer benchmark, not independent confirmation'
    if 'pytest-dev__pytest-11143' in task_ids:
        protocol['runtime_metadata']={'src/_pytest/_version.py':'Archive build metadata only: version 7.2.0.dev0, version_tuple (7,2,0); shared by every arm before snapshotting.'}
    if 'intent' in policies:
        protocol.update(intent_selector=SearchIntentSelector.version, selection_task='issue text only; execution instructions excluded',
                        scope='Search-intent repair development screen; not a new trained evaluator or independent confirmation')
    if resume:
        if json.loads((output/'protocol.json').read_text())!=protocol:
            raise ValueError('Cannot resume with a different frozen protocol')
    else:write_json(output/'protocol.json',protocol)
    student=StudentSelector(artifact,artifact_sha256)
    bm25f=BM25FSelector()
    outcomes=records(output/'outcomes.jsonl') if resume else []
    keys=[(r['task'],r['policy']) for r in outcomes]
    if len(keys)!=len(set(keys)) or any(t not in task_ids or p not in protocol['policies'] for t,p in keys):
        raise ValueError('Invalid prior attempt keys')
    changed=False
    for row in outcomes:
        if row['model_sha256']!=artifact_sha256 or row['model']!=model or row['http_errors']:
            raise ValueError('Prior attempt has a different model or unresolved provider error')
        evidence=output/'attempts'/(row['task']+'--'+row['policy'])
        audited=audit_attempt(evidence)
        if audited['status'] not in ('complete','censored'):
            raise ValueError('Prior evidence still fails independent audit')
        if audited['status']!=row['audit']:
            # Preserve the failed audit and original outcome. Reconciliation
            # changes neither the agent trajectory nor its measured usage.
            for name in ('outcome','audit'):
                shutil.copy2(evidence/(name+'.json'),evidence/(name+'-before-reconciliation.json'))
            row['audit_reconciliation']={'previous':row['audit'],'current':audited['status'],
                'reason':'Final provider stream verifies the exact canceled tool or unexecuted placeholder.'}
            row['audit']=audited['status'];write_json(evidence/'outcome.json',row)
            write_json(evidence/'audit.json',audited);changed=True
    if changed:
        shutil.copy2(output/'outcomes.jsonl',output/'outcomes-before-reconciliation.jsonl')
        (output/'outcomes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in outcomes))
    with (output/'executions.jsonl').open('a') as stream:
        stream.write(json.dumps({'time':time.time(),'resume':resume,'retained_attempts':len(outcomes),
            'source_archive_sha256':INPUT_SHA,'runner_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
            'auditor_sha256':sha256((Path(__file__).resolve().parents[1]/'audit_post_search_study.py').read_bytes()).hexdigest()})+'\n')
    os.environ.update(GIT_CONFIG_COUNT='2',GIT_CONFIG_KEY_0='gc.auto',GIT_CONFIG_VALUE_0='0',
                      GIT_CONFIG_KEY_1='maintenance.auto',GIT_CONFIG_VALUE_1='false')
    with tempfile.TemporaryDirectory(prefix='contextfish-student-agents-',dir='/tmp') as temp:
        root=Path(temp)
        archive=project/'campaign-inputs.tgz'
        if sha256(archive.read_bytes()).hexdigest()!=INPUT_SHA:
            raise ValueError('Source/grader archive integrity mismatch')
        inputs=root/'inputs';unpack(archive,inputs)
        tasks={r['id']:r for r in json.loads((inputs/'tasks.json').read_text())['tasks']}
        venv=root/'task-venv'
        subprocess.run([sys.executable,'-m','virtualenv','--python','/usr/bin/python3',str(venv)],check=True)
        python=venv/'bin/python'
        subprocess.run([str(python),'-m','pip','install','pytest==7.4.4','attrs','py==1.11.0'],check=True)
        for identifier in task_ids:
            task=tasks[identifier]
            snapshot=inputs/task['snapshot']
            if sha256(snapshot.read_bytes()).hexdigest()!=task['snapshot_sha256']:
                raise ValueError('Snapshot integrity mismatch')
            base=root/'bases'/identifier;unpack(snapshot,base)
            if identifier=='pytest-dev__pytest-11143':
                # Match the independent grader's documented archive-build shim.
                # It changes only the bytecode cache tag, not assertion logic.
                metadata=base/'src/_pytest/_version.py'
                if not metadata.exists():metadata.write_text('version = "7.2.0.dev0"\nversion_tuple = (7, 2, 0)\n')
            init_tree(base)
            task.update(base_path=str(base),runtime=sys.executable if identifier.startswith('more-itertools') else str(python))
            preflight=output/('preflight-resume-'+str(int(time.time())) if resume else 'preflight')/identifier
            check=grade(task,None,root/'preflight'/identifier,preflight,python,inputs/'graders',baseline=True)
            if not check['baseline_valid']:
                raise RuntimeError('Unpatched independent grader preflight failed')
        rng=random.Random(173)
        schedule=[]
        for identifier in task_ids:
            order=list(policies);rng.shuffle(order)
            schedule.extend((identifier,p) for p in order)
        if resume:
            if json.loads((output/'schedule.json').read_text())!=[list(pair) for pair in schedule]:
                raise ValueError('Cannot resume with a different arm order')
        else:write_json(output/'schedule.json',schedule)
        for identifier,policy in schedule:
            if (identifier,policy) in keys:continue
            task=tasks[identifier]
            evidence=output/'attempts'/(identifier+'--'+policy)
            worker=root/'workers'/(identifier+'--'+policy);worker.mkdir(parents=True)
            workspace=worker/'agent';snapshot=_init_snapshot(source(task),workspace)
            temporary=worker/'tmp';temporary.mkdir()
            environment={f'XDG_{name}_HOME':str(worker/'state'/name.lower()) for name in ('CONFIG','CACHE','DATA','STATE')}
            environment.update(TMPDIR=str(temporary),PATH=str(Path(task['runtime']).parent)+os.pathsep+os.environ['PATH'],
                               PYTHONNOUSERSITE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
            prompt=task['task']+'\n\nExecution environment: work only in the current repository. Do not install packages, use network tools, fetch Git history, or commit changes. Use '+task['runtime']+' for Python checks. Preserve existing behavior beyond the requested fix.'
            tick=time.monotonic()
            active_selector=(student if policy=='student' else SearchIntentSelector()
                             if policy=='intent' or (policy=='control' and 'intent' in policies) else bm25f)
            if query_gated:active_selector=SpecificSearchGate(active_selector)
            result=run(workspace,evidence,prompt,arm='control' if policy=='control' else 'augment',timeout=240,
                       model=model,environment_overrides=environment,selector=active_selector,
                       selection_task=task['task'] if issue_only or 'intent' in policies else None)
            if query_gated:write_json(evidence/'search-gate.json',active_selector.decisions)
            (workspace/'.opencode/opencode.json').unlink(missing_ok=True)
            patch=evidence/'agent.patch';captured=collect_patch(workspace,snapshot['snapshot_commit'],patch)
            if captured['status']!='captured':raise RuntimeError('Patch capture failed')
            grading=grade(task,patch,worker/'grader',evidence/'grading',python,inputs/'graders')
            audit=audit_attempt(evidence) if (evidence/'session-export.json').exists() and (result.get('tokens') or result.get('tokens_observed_partial')) else {'status':'unavailable'}
            write_json(evidence/'audit.json',audit)
            complete=bool(result['integrity_pass'] and audit['status']=='complete' and not result['timed_out'] and result['exit_code']==0 and not grading.get('infrastructure_error'))
            wire=records(evidence/'wire.jsonl') if (evidence/'wire.jsonl').exists() else []
            decisions=[r for r in wire if r['type']=='selection']
            tools=Counter(result['tool_calls'])
            row={'task':identifier,'policy':policy,'model':model,'status':'complete' if complete else 'censored' if result['timed_out'] else 'incomplete',
                 'grade':grading['status'],'audit':audit['status'],'timed_out':result['timed_out'],
                 'http_errors':result['http_errors'],'calls':result['provider_requests'],
                 'tokens':result.get('tokens'),'tokens_observed_partial':result.get('tokens_observed_partial'),
                 'tool_calls':dict(tools),'seconds':time.monotonic()-tick,
                 'delivered':any(d.get('delivered') for d in decisions),
                 'selected_spans':sum(len(d['selection'].get('selected',[])) for d in decisions),
                 'selector_seconds':sum(d['selection']['seconds'] for d in decisions),
                 'model_sha256':artifact_sha256}
            write_json(evidence/'outcome.json',row);outcomes.append(row)
            with (output/'outcomes.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            shutil.rmtree(worker)
            if result['http_errors'] or audit['status']=='audit_failure' or grading.get('infrastructure_error') or (not result['core_integrity_pass'] and not result['timed_out']):
                write_json(output/'summary.json',{'status':'halted','reason':'provider/integrity/grading failure','outcomes':outcomes,'protocol':protocol})
                return
    write_json(output/'summary.json',{'status':'complete','outcomes':outcomes,'protocol':protocol,
                                     'limits':[f'{len(outcomes)} attempts across {len(task_ids)} reused tasks','No success-rate or efficiency inference at this sample size','Censored costs are not zero']})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--artifact',type=Path,required=True)
    parser.add_argument('--artifact-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--query-gated',action='store_true')
    parser.add_argument('--tasks',nargs='+',choices=AVAILABLE_TASKS)
    parser.add_argument('--policies',nargs='+',choices=['control','bm25f','student','intent'])
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--issue-only',action='store_true',help='Score issue prose without execution-environment boilerplate')
    args=parser.parse_args()
    main(args.project,args.artifact,args.artifact_sha256,args.output,args.resume,args.query_gated,args.tasks,args.policies,args.model,args.issue_only)
