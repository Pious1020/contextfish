"""Runtime admission checks independent of fitted ranking quality."""
from hashlib import sha256

import joblib
import numpy as np
import pytest

from bench.teacher_lab.compare import tokens
from bench.teacher_lab.student_features import FEATURES, VERSION
from bench.teacher_lab.student_selector import BM25FSelector, StudentSelector, SpecificSearchGate


class HighProbability:
    def predict_proba(self, x):
        return np.tile([.1, .9], (len(x), 1))


def fixture(tmp_path):
    code='def parse(value):\n    return int(value)\n\ndef other(value):\n    return parse(value) + 1\n'
    (tmp_path/'parser.py').write_text(code)
    artifact=tmp_path/'student.joblib'
    joblib.dump({'model':HighProbability(), 'features':FEATURES, 'feature_version':VERSION,
                 'config':{'kind':'logistic','target':'relevance'}, 'target_meaning':'test fixture'},artifact)
    return artifact,sha256(artifact.read_bytes()).hexdigest()


def test_student_checks_trusted_hash_before_deserialization(tmp_path, monkeypatch):
    artifact,digest=fixture(tmp_path)
    monkeypatch.setattr(joblib,'load',lambda _:pytest.fail('must not deserialize a mismatched artifact'))
    with pytest.raises(ValueError,match='hash mismatch'):
        StudentSelector(artifact,'0'*64)


@pytest.mark.parametrize('kind',['student','bm25f'])
def test_runtime_selection_preserves_source_and_exact_budget(tmp_path,kind):
    artifact,digest=fixture(tmp_path)
    selector=StudentSelector(artifact,digest) if kind=='student' else BM25FSelector()
    result=selector(tmp_path,'Fix parse converting strings','parse',str(tmp_path/'parser.py')+':1: def parse(value):')
    assert 0<len(result['selected'])<=2
    assert result['tokens']==tokens(result['attachment'])<=1500
    for row in result['selected']:
        source=(tmp_path/row['path']).read_bytes()
        assert row['source_sha256']==sha256(source).hexdigest()
        assert row['body']=='\n'.join(source.decode().splitlines()[row['start']-1:row['end']])
    # An already visible exact source range must not be attached again.
    again=selector(tmp_path,'Fix parse converting strings','parse','parser.py:1: def parse(value):',
                   previous_outputs=[result['attachment']])
    assert not again['selected']
    assert not again['attachment']


def test_feature_protocol_rejects_incompatible_artifact(tmp_path):
    artifact,_=fixture(tmp_path)
    bundle=joblib.load(artifact);bundle['feature_version']='wrong'
    joblib.dump(bundle,artifact)
    with pytest.raises(ValueError,match='feature protocol'):
        StudentSelector(artifact,sha256(artifact.read_bytes()).hexdigest())


@pytest.mark.parametrize('query',['**/*.py','**/test_*.py','def |class ','**/__init__.py','.*'])
def test_broad_search_defers_without_consulting_relevance_ranker(tmp_path,query):
    gate=SpecificSearchGate(lambda *a,**k:pytest.fail('broad query must not preload a relevance-ranked source'))
    result=gate(tmp_path,'Fix streaming socket error',query,'requests/sessions.py')
    assert result['defer'] and not result['attachment'] and not result['selected']
    assert gate.decisions[-1]['deferred']


def test_identifier_query_reaches_frozen_ranker(tmp_path):
    calls=[]
    def selector(*args):
        calls.append(args)
        return {'selected':[],'attachment':'','tokens':0,'seconds':0.}
    gate=SpecificSearchGate(selector)
    result=gate(tmp_path,'Fix streaming socket error','def iter_content','requests/models.py:623')
    assert len(calls)==1 and calls[0][2]=='def iter_content'
    assert not result.get('defer')
    assert gate.decisions[-1]['anchors']==['iter_content']
