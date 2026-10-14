"""Causal support and candidate-integrity checks, independent of hosted models."""
import random
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
from vista.utility_actions import RandomizedSelector, action_space, FEATURES
from opencode_probe_selector import Intervention


def test_uniform_support_includes_joint_and_empty_with_only_checkpoint_inputs(tmp_path):
    (tmp_path/"a.py").write_text("def helper(x):\n    return x+1\n\ndef target(x):\n    return helper(x)\n")
    options=action_space(tmp_path,"fix target","target","a.py:4:def target(x):")
    assert [o["action"] for o in options]==["empty","A","B","AB"]
    assert all(o["tokens"] <= 1500 for o in options)
    assert options[0]["features"]==dict.fromkeys(FEATURES,0)
    assert options[-1]["features"]["dependency_pairs"]==1
    outcomes=set()
    for seed in range(40):
        selector=RandomizedSelector(random.Random(seed))
        decision=selector(tmp_path,"fix target","target","a.py:4:def target(x):")["randomization"]
        assert decision["probability"]==.25
        assert sum(o["probability"] for o in decision["action_space"])==1
        outcomes.add(decision["action"])
    assert outcomes=={"empty","A","B","AB"}


def test_ineligible_search_retained_as_no_action_and_never_rerandomized(tmp_path):
    selector=RandomizedSelector(random.Random(0))
    state=Intervention(tmp_path,"task","augment",selector)
    body={"input":[{"type":"function_call","call_id":"s","name":"grep","arguments":'{"pattern":"notfound"}'},
                   {"type":"function_call_output","call_id":"s","output":"No matches"}]}
    selection=state.apply(body)
    assert selection["selection"]["randomization"]["eligible"] is False
    assert selection["selection"]["randomization"]["probability"]==1
    assert not selection["delivered"]
    assert state.apply(body) is None


def test_first_eligible_mode_never_rechecks_old_results_after_workspace_edit(tmp_path):
    selector=RandomizedSelector(random.Random(0),defer_ineligible=True)
    state=Intervention(tmp_path,'fix target','augment',selector)
    body={'input':[{'type':'function_call','call_id':'old','name':'grep','arguments':'{"pattern":"target"}'},
                   {'type':'function_call_output','call_id':'old','output':'a.py:1:def target(x):'}]}
    assert state.apply(body) is None  # source doesn't exist yet
    (tmp_path/'a.py').write_text('def target(x):\n    return x\n')
    assert state.apply(body) is None  # old result is never reinterpreted
    assert selector.skipped==1
    body['input'] += [{'type':'function_call','call_id':'new','name':'grep','arguments':'{"pattern":"target"}'},
                      {'type':'function_call_output','call_id':'new','output':'a.py:1:def target(x):'}]
    chosen=state.apply(body)
    assert chosen['call_id']=='new'
    assert chosen['selection']['randomization']['eligible']
