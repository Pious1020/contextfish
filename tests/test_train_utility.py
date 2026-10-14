"""The centered design must identify treatment effects, not task difficulty."""
from pathlib import Path
import sys
import pytest
np = pytest.importorskip('numpy')

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench/vista'))
from train_utility import design, ridge, FEATURES, main


def make_row(action):
    values={'empty':(0,0),'A':(1,0),'B':(1,0),'AB':(1,1)}
    options=[]
    for name,(active,pair) in values.items():
        f=dict.fromkeys(FEATURES,0.)
        f.update(active=float(active),dependency_pairs=float(pair))
        options.append({'action':name,'probability':.25,'features':f})
    return {'randomization':{'action':action,'probability':.25,'action_space':options}}


def test_centering_is_exact_and_pair_effect_is_recovered_amid_large_baseline_variation():
    actions=['empty','A','B','AB']
    x=np.array([design(make_row(a)) for a in actions])
    assert np.allclose(x.mean(axis=0),0)
    # A balanced randomized block with varying task difficulty and known
    # synergy: exact effect recovery is possible without modeling baseline.
    matrix=np.tile(x,(40,1))
    beta=np.zeros(len(FEATURES)); beta[0]=2; beta[6]=5
    baseline=np.repeat(np.arange(40)*10,4)
    outcomes=baseline+matrix@beta
    estimate=ridge(matrix,outcomes,1e-8)
    assert np.allclose(estimate[[0,6]],[2,5],atol=1e-6)
    assert np.allclose(estimate[1:6],0)


def test_rejects_invented_propensities():
    import pytest
    row=make_row('A');row['randomization']['probability']=.7
    with pytest.raises(ValueError,match='support mismatch'):
        design(row)


def test_no_search_runs_and_missing_usage_are_retained_as_exclusions(tmp_path):
    import json
    data=tmp_path/'data.jsonl'
    data.write_text('\n'.join(json.dumps(r) for r in [
        {'status':'complete','randomization':None},
        {'status':'incomplete','randomization':None},
    ]))
    report=main([data],tmp_path/'training.json')
    assert not report['trained']
    assert report['exclusions']=={'no_eligible_bundle':1,'incomplete_before_assignment':1}
    assert report['missing_randomized_outcomes']==0


def test_nonapplicable_runs_cannot_dilute_missing_randomized_outcomes(tmp_path):
    import json
    rows=[{'status':'complete','randomization':None} for _ in range(100)]
    rows.append({'status':'incomplete',**make_row('A')})
    p=tmp_path/'data.jsonl';p.write_text('\n'.join(map(json.dumps,rows)))
    result=main([p],tmp_path/'training.json')
    assert not result['completeness_gate']
    assert result['missing_randomized_outcomes']==1
