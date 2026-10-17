"""Real-agent randomized context experiments on audited source snapshots.

The existing eight issues are reused calibration tasks. This campaign cannot
establish broad correctness parity. No gold patch is staged in agent workspaces.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from opencode_probe import run, provider_usage, write_json, records
from audit_post_search_study import audit_attempt
from contextfish.benchmark import _init_snapshot
from contextfish.runner import collect_patch
from campaign import unpack, init_tree, source, grade
from utility_actions import RandomizedSelector
from train_utility import main as train
from model_health import qualified_models, failure_scope, record_failure, ready, next_ready_time

INPUT_SHA='25a7d175326cf6dd0d14f2b6bc91f11643f545cab09814e890608264957162b0'


def trial(task, model, replicate, root, output, graders, attempt_number=1):
    identifier=task['id']+'--'+model.split('/',1)[1]+'--r'+str(replicate)+'--a'+str(attempt_number)
    worker=root/'workers'/identifier
    worker.mkdir(parents=True)
    workspace=worker/'agent'
    evidence=output/'attempts'/identifier
    row={'task':task['id'],'model':model,'replicate':replicate,'attempt_number':attempt_number,'status':'exception',
         'task_distribution':'eight reused calibration tasks; not fresh confirmation',
         'continuation_policy':'post-search-v6-900s-stop2','wall_budget_seconds':900}
    try:
        snapshot=_init_snapshot(source(task),workspace)
        python=Path(task['runtime'])
        state=worker/'state'
        temporary=worker/'tmp';temporary.mkdir()
        environment={f'XDG_{name}_HOME':str(state/name.lower()) for name in ('CONFIG','CACHE','DATA','STATE')}
        environment.update(TMPDIR=str(temporary),PATH=str(python.parent)+os.pathsep+os.environ['PATH'],
                           PYTHONNOUSERSITE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        prompt=task['task']+'\n\nExecution environment: work only in the current repository. Do not install packages, use network tools, fetch Git history, or commit changes. Use '+str(python)+' for Python checks. Preserve existing behavior beyond the requested fix.'
        selector=RandomizedSelector(defer_ineligible=True)
        result=run(workspace,evidence,prompt,arm='augment',timeout=900,model=model,
                   environment_overrides=environment,selector=selector)
        (workspace/'.opencode/opencode.json').unlink(missing_ok=True)
        patch=evidence/'agent.patch'
        captured=collect_patch(workspace,snapshot['snapshot_commit'],patch)
        if captured['status']!='captured':
            raise RuntimeError('Patch collection failed')
        grading=grade(task,patch,worker/'grader',evidence/'grading',python,graders)
        audit=audit_attempt(evidence) if (evidence/'session-export.json').exists() and (result.get('tokens') or result.get('tokens_observed_partial')) else {'status':'unavailable'}
        write_json(evidence/'audit.json',audit)
        row.update(grade=grading['status'],audit=audit['status'],timed_out=result['timed_out'],
                   provider_interrupted=result.get('provider_interrupted',False),
                   agent_exit=result['exit_code'],http_errors=result['http_errors'],
                   tokens=result.get('tokens'),tokens_observed_partial=result.get('tokens_observed_partial'),
                   full_task_seconds=result['seconds'],full_task_calls=result['provider_requests'],
                   usage_detail_observability=result['usage_detail_observability'],
                   randomization=selector.decision,skipped_ineligible_searches=selector.skipped,
                   grading_infrastructure_error=grading['infrastructure_error'])
        row['status']=('complete' if result['integrity_pass'] and audit['status']=='complete' and
                       not result['timed_out'] and result['exit_code']==0 and not grading['infrastructure_error'] else 'incomplete')
        wire=records(evidence/'wire.jsonl') if (evidence/'wire.jsonl').exists() else []
        decision=next((r for r in wire if r['type']=='selection'),None)
        if row['status']=='complete' and decision:
            first=decision['requestID']
            remaining=[r for r in provider_usage(evidence) if int(r['file'].split('-')[1].split('.')[0])>=first]
            usages=[r['usage'] for r in remaining]
            row['outcomes']={'success':int(grading['status']=='passed'),'remaining_calls':len(remaining),
                             'remaining_input':sum(u['input_tokens'] for u in usages),
                             'remaining_output':sum(u['output_tokens'] for u in usages)}
            row['checkpoint']={'requestID':first,'time':decision['time'],'selector_seconds':decision['selection']['seconds']}
        row['halt_queue']=bool(result['http_errors'] or audit['status']=='audit_failure' or grading['infrastructure_error']
                               or (not result['core_integrity_pass'] and not result['timed_out']))
    except Exception as error:
        row.update(error={'type':type(error).__name__,'message':str(error)[:400]},halt_queue=True)
    finally:
        row['ended_at']=time.time()
        evidence.mkdir(parents=True,exist_ok=True)
        write_json(evidence/'outcome.json',row)
        with (output/'dataset.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        shutil.rmtree(worker)
    print(json.dumps({k:row.get(k) for k in ('task','model','replicate','status','grade','halt_queue')}),flush=True)
    return row


def save_state(path, state):
    temporary=path.with_suffix('.tmp')
    write_json(temporary,state)
    temporary.replace(path)


def job_key(item):
    return '|'.join(map(str,item))


def pick_trial(state, now):
    return next((item for item in state['plan'] if job_key(item) not in state['finished']
                 and ready(state['health'],item[1],now)),None)


def accept_outcome(state, item, row, now):
    token=job_key(item)+'|a'+str(row.get('attempt_number',1))
    processed=state.setdefault('processed_outcomes',[])
    if token in processed:
        return
    processed.append(token)
    scope=failure_scope(row)
    if scope=='campaign':
        state.update(status='integrity_halted',reason='Source, telemetry or grading integrity failure; inspect retained attempt')
        return
    if scope=='model':
        record_failure(state['health'],item[1],row.get('http_errors',[]),now)
        state['status']='running'
        return
    state['finished'][job_key(item)]={'status':row['status'],'grade':row.get('grade')}
    state['status']='running'


def schedule_followup(project, source_root, qualifications, campaign, state, begin):
    if len(state['jobs'])>=8 or time.time()-state['created']>=24*3600:
        state.update(status='continuation_limit_reached',reason='Eight-job/24-hour campaign bound reached; evidence retained')
        return
    # Vista's submission wrapper validates these before reading #SBATCH lines.
    partition=os.environ.get('SLURM_JOB_PARTITION','gg')
    if partition not in ('gg','gh-dev'):
        raise RuntimeError('Unsupported continuation partition')
    cpus=72 if partition=='gh-dev' else 144
    command=['sbatch','--parsable','--partition='+partition,'--account=IRI25015','--time=02:00:00',
             '--nodes=1','--ntasks=1','--cpus-per-task='+str(cpus),
             '--dependency=afterany:'+os.environ['SLURM_JOB_ID']]
    if begin and begin>time.time()+1:
        command.append('--begin=now+'+str(max(1,int((begin-time.time()+59)//60)))+'minutes')
    command += [str(source_root/'bench/vista/collect_utility.sbatch'),'--campaign',campaign,'--qualification',*[str(p) for p in qualifications]]
    submitted=subprocess.run(command,cwd=project,capture_output=True,text=True)
    if submitted.returncode:
        raise RuntimeError('Slurm continuation rejected: '+(submitted.stderr or submitted.stdout)[-1500:])
    ids=re.findall(r'^\d+(?:;[^\n]+)?$',submitted.stdout,re.M)
    if len(ids)!=1:
        raise RuntimeError('Could not identify continuation Slurm job')
    state['next_job']={'id':ids[0].split(';')[0],'not_before':begin,'command':command}


def main(project, qualifications, replicates=4, campaign=None):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use an allocated compute node')
    models,health=qualified_models(qualifications,time.time())
    lock=json.loads(Path(__file__).with_name('free_models.lock.json').read_text())
    if not models or any(m not in lock['models'] for m in models):
        raise ValueError('No pinned qualified free coding model')
    campaign=campaign or ('utility-'+os.environ['SLURM_JOB_ID'])
    if not re.fullmatch(r'utility-[0-9]+',campaign):
        raise ValueError('Invalid campaign identifier')
    output=project/'results'/campaign
    output.mkdir(parents=True,exist_ok=True)
    lock_file=(output/'campaign.lock').open('a')
    # Prevent overlapping continuation jobs from duplicating trials.
    fcntl.flock(lock_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source_root=Path(__file__).resolve().parents[2]
    source_manifest=source_root/'SOURCE_MANIFEST.json'
    source_hash=sha256(source_manifest.read_bytes()).hexdigest()
    started=time.monotonic()
    state_path=output/'state.json'
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['source_manifest_sha256']!=source_hash:
            raise RuntimeError('Resume source changed; require a new campaign')
    else:
        state={'created':time.time(),'plan':[],'finished':{},'attempts':{},'health':health,'jobs':[],
               'source_manifest_sha256':source_hash,'qualified_models':models}
    state['jobs'].append(os.environ['SLURM_JOB_ID'])
    state.pop('next_job',None)
    status={'status':'preparing','qualified_models':models,'completed':len(state['finished']),
            'qualifications':[{'path':str(p),'sha256':sha256(p.read_bytes()).hexdigest()} for p in qualifications],
            'boundary':'first candidate-bearing native grep/glob output; assignment independent within each run',
            'comparison':'randomized continuations, not identical-state paired forks',
            'replicates':replicates,'max_concurrency':1,'scope':'reused eight-task calibration pilot, not broad deployment validation'}
    write_json(output/'summary.json',status)
    rows=[]
    if (output/'dataset.jsonl').exists():
        rows=[json.loads(line) for line in (output/'dataset.jsonl').read_text().splitlines() if line.strip()]
        for row in rows:
            accept_outcome(state,[row['task'],row['model'],row['replicate']],row,row.get('ended_at',time.time()))
    def persist():
        status.update(status=state.get('status',status['status']),completed=len(state['finished']),attempts=len(rows),
                      finished_trials=len(state['finished']),complete_attempts=sum(r['status']=='complete' for r in rows),
                      statuses=dict(Counter(r['status'] for r in rows)),health=state['health'],jobs=state['jobs'],
                      next_job=state.get('next_job'),reason=state.get('reason'))
        save_state(state_path,state)
        save_state(output/'summary.json',status)
    persist()
    try:
        with tempfile.TemporaryDirectory(prefix='contextfish-utility-',dir='/tmp') as temporary:
            root=Path(temporary)
            archive=project/'campaign-inputs.tgz'
            if sha256(archive.read_bytes()).hexdigest()!=INPUT_SHA:
                raise RuntimeError('Frozen task input hash mismatch')
            inputs=root/'inputs';unpack(archive,inputs)
            tasks=json.loads((inputs/'tasks.json').read_text())['tasks']
            os.environ.update(GIT_CONFIG_COUNT='2',GIT_CONFIG_KEY_0='gc.auto',GIT_CONFIG_VALUE_0='0',
                              GIT_CONFIG_KEY_1='maintenance.auto',GIT_CONFIG_VALUE_1='false')
            task_venv=root/'task-venv'
            subprocess.run([sys.executable,'-m','virtualenv','--python','/usr/bin/python3',str(task_venv)],check=True)
            python=task_venv/'bin/python'
            subprocess.run([str(python),'-m','pip','install','pytest==7.4.4','attrs','py==1.11.0','pytz','sqlparse==0.3.1','asgiref==3.2.10'],check=True)
            for task in tasks:
                snapshot=inputs/task['snapshot']
                if sha256(snapshot.read_bytes()).hexdigest()!=task['snapshot_sha256']:
                    raise RuntimeError('Source snapshot mismatch')
                base=root/'bases'/task['id'];unpack(snapshot,base);init_tree(base)
                task.update(base_path=str(base),runtime=sys.executable if task['id'].startswith('more-itertools') else str(python))
                check=grade(task,None,root/'preflight'/task['id'],output/'preflight'/task['id'],python,inputs/'graders',baseline=True)
                if not check['baseline_valid']:
                    raise RuntimeError('Independent grader preflight failed: '+task['id'])
            if not state['plan']:
                for rep in range(1,replicates+1):
                    block=[(task['id'],model,rep) for task in tasks for model in models]
                    random.SystemRandom().shuffle(block)
                    state['plan'].extend(block)
                write_json(output/'plan.json',{'task_ids':[t['id'] for t in tasks],'models':models,
                           'trials':state['plan'],'input_sha256':INPUT_SHA,
                           'source_manifest':json.loads(source_manifest.read_text())})
            tasks_by_id={task['id']:task for task in tasks}
            state['status']='running'
            persist()
            while True:
                if time.monotonic()-started>100*60:
                    state.update(status='time_budget_reached',reason='Saved progress before Slurm wall limit')
                    break
                item=pick_trial(state,time.time())
                if item is None:
                    pending=[item for item in state['plan'] if job_key(item) not in state['finished']]
                    state['status']='cooldown' if pending else 'completed'
                    if pending and next_ready_time(state['health'],{i[1] for i in pending},time.time()) is None:
                        state.update(status='provider_exhausted',reason='All remaining models unavailable after bounded attempts; completed data retained')
                    break
                if shutil.disk_usage(root).free < 25*1024**3:
                    raise RuntimeError('Node-local disk below 25 GiB')
                if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>6*1024**3:
                    raise RuntimeError('Evidence exceeded 6 GiB retention bound')
                task_id,model,rep=item
                key=job_key(item)
                number=state['attempts'].get(key,0)+1
                state['attempts'][key]=number
                persist()
                row=trial(tasks_by_id[task_id],model,rep,root,output,inputs/'graders',attempt_number=number)
                rows.append(row)
                accept_outcome(state,item,row,time.time())
                persist()
                if state['status']=='integrity_halted':
                    break
    except Exception as error:
        state.update(status='integrity_halted',reason='Preparation/controller error',error={'type':type(error).__name__,'message':str(error)[:400]})
        status['error']=state['error']
    finally:
        data=output/'dataset.jsonl'
        if data.exists():
            try:
                trained=train([data],output/'training.json')
                status['utility_fit_performed']=trained['trained']
            except Exception as error:
                status['training_error']={'type':type(error).__name__,'message':str(error)[:400]}
        status['seconds']=time.monotonic()-started
        if state.get('status') in ('cooldown','time_budget_reached'):
            pending={item[1] for item in state['plan'] if job_key(item) not in state['finished']}
            begin=next_ready_time(state['health'],pending,time.time())
            if begin is not None:
                try:
                    schedule_followup(project,source_root,qualifications,campaign,state,begin)
                except Exception as error:
                    state.update(status='continuation_submission_failed',reason=str(error)[:400])
        persist()
        lock_file.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--qualification',type=Path,nargs='+',required=True)
    parser.add_argument('--replicates',type=int,default=4)
    parser.add_argument('--campaign')
    args=parser.parse_args()
    main(args.project_root.resolve(),[p.resolve() for p in args.qualification],args.replicates,args.campaign)
