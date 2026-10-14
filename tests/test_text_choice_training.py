"""Leakage, alignment, and grouped choice-loss checks for the CPU experiment."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench/vista'))
sys.path.insert(0, str(ROOT / 'bench'))
import trajectory_choices as choices
from train_text_choices import encode_text, BUCKETS


def test_text_inputs_do_not_contain_future_choice_or_patch():
    row = {'instance_id': 'new__repo-1', 'model_name': 'teacher', 'trajectory': [
        {'role': 'user', 'text': 'Fix validator\n(Current directory: /repo)'},
        {'role': 'ai', 'text': '```\nsearch_dir validator\n```'},
        {'role': 'user', 'text': '/repo/a.py\n/repo/b.py'},
        {'role': 'ai', 'text': '```\nopen a.py\n```'}]}
    first = choices.extract(row, include_text=True)[0][0]
    row['trajectory'][-1]['text'] = '```\nopen b.py\n```'
    row['trajectory'].append({'role': 'user', 'text': 'FUTURE_SECRET_IMPLEMENTATION'})
    row['generated_patch'] = 'SECRET_PATCH'
    second = choices.extract(row, include_text=True)[0][0]
    assert first['y'] != second['y']
    assert {k: first[k] for k in ('task_text', 'query_text', 'paths', 'x')} == {
        k: second[k] for k in ('task_text', 'query_text', 'paths', 'x')}
    assert 'SECRET' not in first['task_text'] + first['query_text']
    default = choices.extract(row)[0][0]
    assert second['id'] == default['id']
    assert 'task_text' not in default


def test_text_hashing_keeps_prefix_suffix_and_padding_contract():
    assert encode_text('HttpResponse validate', 8)[:3] == encode_text('http response validate', 8)[:3]
    result = encode_text('start middle middle middle end', 2)
    assert result == encode_text('start end', 2)
    assert encode_text('', 4) == [0] * 4
    assert all(0 < i < BUCKETS for i in encode_text('one two three', 3))


def test_listwise_loss_compares_only_exposed_choices_with_other():
    torch = pytest.importorskip('torch')
    from choice_network import grouped_loss
    scores = torch.tensor([0., 0., 8.], requires_grad=True)
    # Two separate checkpoints, with two and one alternatives respectively.
    loss = grouped_loss(scores, torch.tensor([0., 1., 1.]), torch.tensor([0, 0, 1]),
                        torch.tensor([0, 1, 0]), torch.ones(2), torch.tensor([2, 1]))
    assert float(loss.detach()) == pytest.approx(math.log(2) / 2)
    loss.backward()
    assert scores.grad.tolist() == pytest.approx([.25, -.25, 0.])


def test_text_network_has_finite_gradients_for_variable_candidate_pools():
    torch = pytest.importorskip('torch')
    from choice_network import ChoiceNetwork, grouped_loss
    torch.set_num_threads(1)
    model = ChoiceNetwork(buckets=128, dimension=8)
    owner = torch.tensor([0, 0, 1, 1, 1])
    scores = model(torch.randn(5, 22), torch.tensor([[1, 2, 0], [3, 4, 5]]),
                   torch.tensor([[1, 0], [2, 0]]), torch.tensor([[1, 0]] * 5), owner)
    loss = grouped_loss(scores, torch.tensor([0., 1., 1., 0., 0.]), owner,
                        torch.tensor([0, 1, 0, 1, 2]), torch.ones(2), torch.tensor([2, 3]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
