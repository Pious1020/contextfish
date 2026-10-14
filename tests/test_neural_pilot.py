"""Pilot treatment audits must reject unsupported visibility and changed payloads."""
from copy import deepcopy
import json
import subprocess

import pytest

from bench.neural.pilot_outcomes import POLICY, expected_first_request, visible_candidate_ids, choose_pair
from bench.neural.pilot_endpoints import boundary_reason, review_call_limit
from bench.neural.pilot_campaign import previous_outcome
from bench.neural.repeated import RepeatedIntervention
from contextfish.neural.contract import SourceSpan, text_hash


def test_visible_evidence_requires_exact_lines_in_actual_request(tmp_path):
    body="def f():\n    return 1\n"
    source=SourceSpan("f","module.py",1,2,body,text_hash(body),text_hash(body))
    request={"input":[{"type":"function_call","call_id":"read1","name":"read",
        "arguments":json.dumps({"path":str(tmp_path/"module.py")})},
        {"type":"function_call_output","call_id":"read1",
         "output":f"Read file {tmp_path}/module.py, lines 1-2\n1: def f():\n2:     return 1\n"}]}
    assert visible_candidate_ids(tmp_path,request,[source])==["f"]
    changed=deepcopy(request);changed["input"][1]["output"]=changed["input"][1]["output"].replace("return 1","return 2")
    assert visible_candidate_ids(tmp_path,changed,[source])==[]
    assert visible_candidate_ids(tmp_path,{"input":[]},[source])==[]  # removed by compaction
    changed=deepcopy(request);changed["input"][0]["arguments"]=json.dumps({"path":str(tmp_path/"other.py")})
    assert visible_candidate_ids(tmp_path,changed,[source])==[]


def test_frozen_first_payload_matches_shared_repeated_delivery_and_feasible_pair(tmp_path):
    (tmp_path/"module.py").write_text("def f():\n    return g()\n\ndef g():\n    return 2\n")
    (tmp_path/"test_module.py").write_text("from module import f\n\ndef test_f():\n    assert f() == 2\n")
    for args in (["init","--quiet"],["add","."],["-c","user.name=Test","-c","user.email=test@example.invalid","-c","commit.gpgSign=false","commit","--quiet","-m","base"]):
        subprocess.run(["git","-C",str(tmp_path),*args],check=True,capture_output=True)
    request={"input":[{"type":"function_call","name":"grep","call_id":"one","arguments":'{"pattern":"f"}'},
        {"type":"function_call_output","call_id":"one","output":"module.py:1: def f():\n"}]}
    collected={}
    def selector(position,metadata):
        collected.update(position=position,metadata=metadata)
        a,b,_=choose_pair(position,metadata,"complementary-roles")
        assert position.feasible((a,b))
        return {"selected":[a,b]}
    repeated=RepeatedIntervention(tmp_path,"Fix f()",selector=selector,policy=POLICY)
    actual=deepcopy(request);repeated.apply(actual)
    position=collected["position"]
    selected=[i for i,s in enumerate(position.candidates) if s.id in {x.id for x in repeated.active}]
    assert expected_first_request({"provider_request":request},position,selected)==actual
    assert expected_first_request({"provider_request":request},position,[])==request
    assert "[CONTEXTFISH SOURCE:" not in request["input"][-1]["output"]
    with pytest.raises(ValueError,match="lacks a search"):
        expected_first_request({"provider_request":{"input":[]}},position,[])


def test_call_budget_cannot_mask_session_integrity_failure():
    assert boundary_reason(20,"child","child",20) is None
    assert boundary_reason(21,"child","child",20)=="provider-call limit"
    assert boundary_reason(21,"other","child",20)=="unexpected session"


@pytest.mark.parametrize("solve",[False,True])
def test_complete_budget_review_preserves_failed_and_successful_outcomes(tmp_path,solve):
    original={"policy":{"max_provider_calls":2},"provider_calls":2,"usage_complete":True,
        "usage":[{"output":10},{"output":12}],"errors":["unexpected session or provider-call ceiling"],
        "provider_errors":[],"payload_audit":{"native_provider_records_equal_wire_usage":True},
        "independent_grade":{"valid_results":True,"success":solve},"censored":True,
        "training_admissible":False,"status":"censored: transport/provider stop","arm":"A+B"}
    raw=tmp_path/"summary.json";raw.write_text(json.dumps(original))
    events=[{"type":kind,"requestID":i} for i in (1,2) for kind in ("request","response_end")]
    events.append({"type":"held_request","requestID":3,"dispatched_to_provider":False})
    (tmp_path/"wire.jsonl").write_text("".join(json.dumps(r)+"\n" for r in events))
    (tmp_path/"session-final.json").write_text('{"info":{"id":"child"}}')
    (tmp_path/"checkpoint-routing.jsonl").write_text('{"sessionID":"child"}\n'*3)
    revised=review_call_limit(raw,tmp_path/"reviewed-summary.json")
    assert revised["training_admissible"] and not revised["censored"]
    assert revised["independent_grade"]["success"] is solve
    assert revised["usage"]==original["usage"] and revised["arm"]==original["arm"]
    assert json.loads(raw.read_text())==original
    assert previous_outcome(tmp_path)[1]==revised
    (tmp_path/"checkpoint-routing.jsonl").write_text('{"sessionID":"other"}\n'*3)
    with pytest.raises(ValueError,match="unexpected-session"):
        review_call_limit(raw,tmp_path/"bad-summary.json")
    with pytest.raises(ValueError,match="evidence changed"):
        previous_outcome(tmp_path)


def test_previous_campaign_references_are_reusable_and_hash_checked(tmp_path):
    from hashlib import sha256
    original=tmp_path/"original";original.mkdir()
    summary=original/"summary.json";summary.write_text('{"status":"agent succeeded","plan_sha256":"old"}')
    resumed=tmp_path/"resumed";resumed.mkdir()
    (resumed/"previous-outcome-reference.json").write_text(json.dumps({"summary":str(summary),
        "sha256":sha256(summary.read_bytes()).hexdigest()}))
    assert previous_outcome(resumed)[0]==summary
    summary.write_text('{"status":"changed"}')
    with pytest.raises(ValueError,match="Previous outcome changed"):
        previous_outcome(resumed)
