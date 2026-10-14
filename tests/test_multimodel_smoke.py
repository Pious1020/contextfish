"""A report exception must quarantine the failing model without losing peers."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench/vista'))
import multimodel_smoke


def test_quarantines_throttled_model_but_qualifies_healthy_peer(tmp_path,monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID','test')
    attempted=[]
    def fail(arm,root,target,model):
        attempted.append(model)
        evidence=target/arm;evidence.mkdir()
        if model=='opencode/big-pickle':
            (evidence/'summary.json').write_text(json.dumps({'http_errors':[{'type':'response','status':429,'requestID':1}]}))
            raise KeyError('missing usage')
        (evidence/'summary.json').write_text(json.dumps({'http_errors':[]}))
        return {'grade_exit':0,'agent_exit':0,'audit_status':'complete','attachment_delivered':arm=='augment'}
    monkeypatch.setattr(multimodel_smoke,'attempt',fail)
    multimodel_smoke.main(tmp_path,['opencode/big-pickle','opencode/cat-jam-free'])
    report=json.loads((tmp_path/'results/multimodel-smoke-test/report.json').read_text())
    assert attempted==['opencode/big-pickle','opencode/cat-jam-free','opencode/cat-jam-free']
    assert report['completed_targets']
    assert report['qualified_models']==['opencode/cat-jam-free']
    assert report['health']['models']['opencode/big-pickle']['cooldown_until']>0
