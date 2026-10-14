"""Leakage and evaluation invariants for the research student."""
import copy
import sys
from pathlib import Path

import numpy as np

from bench.teacher_lab.student_features import FEATURES, feature_matrix
from bench.teacher_lab.train_student import split, query_metrics, teacher_score


def candidates():
    return [{'id':'positive_leak','path':'src/parser.py','body':'def parse(value):\n    return int(value)\n','tokens':20},
            {'id':'negative_leak','path':'tests/test_parser.py','body':'def test_parse():\n    assert parse("2") == 2\n','tokens':22}]


def test_feature_values_ignore_ids_labels_position_and_future_metadata():
    initial=candidates()
    changed=copy.deepcopy(initial)
    for row in changed:
        row.update(id='changed',rank=999,qrel=1,outcome='solved',teacher_score=10000)
    assert np.allclose(feature_matrix('Fix parse accepting invalid values','parse',initial),
                       feature_matrix('Fix parse accepting invalid values','parse',changed))
    original=np.array(feature_matrix('Fix parse accepting invalid values','parse',initial))
    reverse=np.array(feature_matrix('Fix parse accepting invalid values','parse',initial[::-1]))
    assert original.shape==(2,len(FEATURES))
    assert np.isfinite(original).all()
    assert np.allclose(original,reverse[::-1])


def test_repository_groups_do_not_cross_partitions():
    assert split('sympy/sympy')=='validation'
    assert split('sphinx-doc/sphinx')=='test'
    assert split('scikit-learn/scikit-learn')=='test'
    assert split('django/django')=='train'


def test_token_budget_metric_does_not_invent_a_fitting_implementation():
    result=query_metrics([10,1],np.array([1,0]),np.array([.9,.1]),[2000,100])
    assert result['top1']==1
    assert result['budget_positive_recall_proxy']==0


def test_teacher_preference_preserves_negative_judgments():
    row=dict(action_shift=0,necessity=0,expected_outcome_uplift=0,negative_transfer_risk=.8)
    assert teacher_score(row,1000)<0
