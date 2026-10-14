from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench/vista'))
from model_health import record_failure, ready, next_ready_time, qualified_models, failure_scope


def test_one_throttled_model_does_not_stop_healthy_peer_and_retry_is_delayed():
    health={}
    record_failure(health,'limited',[{'status':429,'retry_after':'1800'}],100)
    assert not ready(health,'limited',101)
    assert ready(health,'healthy',101)
    assert next_ready_time(health,['limited'],101)==1900
    assert ready(health,'limited',1900)


def test_correlated_outage_backs_off_shared_service_and_retries_are_bounded():
    health={}
    record_failure(health,'a',[{'status':429}],100)
    record_failure(health,'b',[{'status':503}],110)
    assert not ready(health,'c',111)
    assert ready(health,'c',1010)
    record_failure(health,'a',[{'status':429}],2000)
    record_failure(health,'a',[{'status':429}],5000)
    assert health['models']['a']['disabled']
    assert next_ready_time(health,['a'],10000) is None


def test_latest_report_failure_preserves_previously_qualified_healthy_models(tmp_path):
    first=tmp_path/'first.json';second=tmp_path/'second.json'
    first.write_text(json.dumps({'qualified_models':['a','b'],'results':[{'model':'a','qualified':True},{'model':'b','qualified':True}]}))
    second.write_text(json.dumps({'qualified_models':[],'halt_reason':'429','results':[{'model':'a','qualified':False,'availability_error':[{'status':429}]}]}))
    os.utime(first,(100,100));os.utime(second,(200,200))
    models,health=qualified_models([second,first],201)
    assert models==['a','b']
    assert not ready(health,'a',201)
    assert ready(health,'b',201)


def test_availability_does_not_hide_source_or_grading_integrity_failure():
    assert failure_scope({'http_errors':[{'status':429}],'halt_queue':True})=='model'
    assert failure_scope({'http_errors':[{'status':429}],'grading_infrastructure_error':True})=='campaign'
    assert failure_scope({'audit':'audit_failure','halt_queue':True})=='campaign'
    assert failure_scope({'audit':'audit_failure','http_errors':[{'status':502}],'halt_queue':True})=='campaign'
    assert failure_scope({'status':'complete','halt_queue':False}) is None


def test_collector_continues_healthy_work_and_resume_does_not_duplicate_outcomes():
    import pytest
    pytest.importorskip('numpy')
    from collect_utility import pick_trial, accept_outcome, job_key
    state={'plan':[['t','limited',1],['t','healthy',1]],'finished':{},'health':{}}
    item=pick_trial(state,100)
    row={'status':'incomplete','http_errors':[{'status':429}],'halt_queue':True,'attempt_number':1}
    accept_outcome(state,item,row,100)
    assert pick_trial(state,101)==['t','healthy',1]
    # This is also the recovery path for an outcome written before a crash.
    accept_outcome(state,item,row,101)
    assert state['health']['models']['limited']['failures']==1
    accept_outcome(state,['t','healthy',1],{'status':'complete','grade':'passed','attempt_number':1},102)
    assert job_key(['t','healthy',1]) in state['finished']
    assert pick_trial(json.loads(json.dumps(state)),103) is None
    assert pick_trial(state,1000)==['t','limited',1]


def test_delayed_continuation_is_durable_and_depends_on_current_job(tmp_path,monkeypatch):
    import pytest
    pytest.importorskip('numpy')
    import collect_utility
    from types import SimpleNamespace
    monkeypatch.setenv('SLURM_JOB_ID','123')
    monkeypatch.delenv('SLURM_JOB_PARTITION',raising=False)
    monkeypatch.setattr(collect_utility.time,'time',lambda:100.)
    calls=[]
    def submit(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='Vista banner\n456\n',returncode=0)
    monkeypatch.setattr(collect_utility.subprocess,'run',submit)
    state={'created':0,'jobs':['123']}
    collect_utility.schedule_followup(tmp_path,tmp_path,[tmp_path/'report.json'],'utility-123',state,1000.)
    assert state['next_job']['id']=='456'
    assert '--dependency=afterany:123' in calls[0]
    assert '--begin=now+15minutes' in calls[0]
    assert '--partition=gg' in calls[0]
    assert '--time=02:00:00' in calls[0]
    assert '--campaign' in calls[0]
    assert state['next_job']['not_before']==1000
    monkeypatch.setenv('SLURM_JOB_PARTITION','gh-dev')
    collect_utility.schedule_followup(tmp_path,tmp_path,[tmp_path/'report.json'],'utility-123',state,1000.)
    assert '--partition=gh-dev' in calls[-1]
    assert '--cpus-per-task=72' in calls[-1]


def test_slurm_rejection_retains_actual_wrapper_diagnostic(tmp_path,monkeypatch):
    import pytest
    pytest.importorskip('numpy')
    import collect_utility
    from types import SimpleNamespace
    monkeypatch.setenv('SLURM_JOB_ID','123')
    monkeypatch.setattr(collect_utility.time,'time',lambda:100.)
    monkeypatch.setattr(collect_utility.subprocess,'run',lambda *a,**k:
                        SimpleNamespace(returncode=1,stderr='Missing explicit partition',stdout=''))
    with pytest.raises(RuntimeError,match='Missing explicit partition'):
        collect_utility.schedule_followup(tmp_path,tmp_path,[],'utility-123',{'created':0,'jobs':['123']},100.)
