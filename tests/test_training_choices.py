"""Selection metrics must retain OTHER and group evaluation by issue."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('training_choices', Path(__file__).parents[1]/'bench/vista/train_choices.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_issue_macro_prevents_replicated_issue_dominating():
    metadata = [{'instance':'repeat','split':'test'}]*3 + [{'instance':'unique','split':'test'}]
    groups = [0,2,4,6,8]
    labels = [1,0]*4
    scores = [1,0]*3 + [0,1]
    result=mod.metrics(scores,labels,groups,metadata,'test')
    assert result['issue_macro_top1'] == .5
    assert result['issue_macro_mrr'] == .75
    assert result['decisions'] == 4


def test_other_is_not_silently_removed_from_accuracy():
    metadata=[{'instance':'one','split':'validation'},{'instance':'two','split':'validation'}]
    result=mod.metrics([.9,.1,.1,.9], [0,1,1,0], [0,2,4], metadata,'validation')
    assert result['issue_macro_top1'] == 0
    assert result['source_choice_top1'] == 0
    assert result['other_top1'] == 0


def test_unselected_partition_never_affects_metric():
    metadata=[{'instance':'train','split':'train'},{'instance':'test','split':'test'}]
    result=mod.metrics([1,0,0,1], [1,0,1,0], [0,2,4], metadata,'test')
    assert result['issues']==1
    assert result['issue_macro_top1']==0


def test_winner_uses_validation_and_top_level_latency():
    fast={'name':'fast','validation':{'issue_macro_top1':.7},'warm_seconds_per_1000_candidates':.001}
    slow={'name':'slow','validation':{'issue_macro_top1':.7},'warm_seconds_per_1000_candidates':.01}
    inaccurate={'name':'inaccurate','validation':{'issue_macro_top1':.6},'warm_seconds_per_1000_candidates':.0001}
    assert mod.select_winner([slow,inaccurate,fast]) is fast
