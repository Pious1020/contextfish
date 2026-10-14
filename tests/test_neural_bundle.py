"""The v2 network contract: real source gradients, exact states, export parity."""
from dataclasses import replace
import itertools

import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from contextfish.neural.contract import Position, SourceSpan, Exposure, digest, text_hash
from contextfish.neural.engine import run_engine
from contextfish.neural.model import BundleNetwork
from contextfish.neural.runtime import NeuralEvaluator, encode_text
from contextfish.neural.tokenizer import SourceTokenizer

torch.set_num_threads(2)

BODIES = (
    "def parse_count(value):\n    return int(value) if value else 0\n",
    "def parse_count(value):\n    return None if value == '0' else int(value)\n",
    "def test_zero():\n    assert parse_count('0') == 0\n",
    "def caller(text):\n    return parse_count(text) + 1\n",
    "def other(items):\n    return sorted(items)\n",
)


@pytest.fixture(scope="module")
def tokenizer():
    return SourceTokenizer.train([{"text": body, "split": "train", "repository": "fixture/development",
                                   "source_sha256": text_hash(body)} for body in BODIES])


def make_position(bodies=BODIES):
    candidates = tuple(SourceSpan(str(i), f"source_{i}.py", 1, len(body.splitlines()), body,
                                  text_hash(body), text_hash(body), kind="test" if i == 2 else "function")
                       for i, body in enumerate(bodies))
    return Position(task="Fix parse_count returning None for zero counts", query="parse_count",
                    feedback="TypeError in caller for zero", repository_commit=None,
                    source_snapshot_sha256=digest([c.source_sha256 for c in candidates]),
                    messages=({"role": "user", "content": "Fix zero counts"},), candidates=candidates,
                    continuation_policy_sha256=digest({"policy": "development-repeated-v1"}),
                    versions={"agent": "test", "harness": "v2"}, visibility="known")


@pytest.fixture(scope="module")
def evaluator(tokenizer):
    torch.manual_seed(317)
    return NeuralEvaluator(BundleNetwork(), tokenizer)


def test_parameter_count_and_full_body_backward(tokenizer):
    torch.manual_seed(10)
    model = BundleNetwork()
    assert model.parameter_count == 4_640_070
    assert 4_000_000 <= model.parameter_report()["total"] <= 6_000_000
    a, windows = encode_text(model, tokenizer, BODIES[0])
    b, _ = encode_text(model, tokenizer, BODIES[1])
    assert not torch.allclose(a, b, atol=1e-6), "Different bodies sharing a signature must be represented differently"
    prepared = model.condition(a, torch.stack((a,b)), a, torch.zeros(2,12), torch.zeros(2,2,8), torch.zeros(12))
    output = prepared.evaluate(model.head, (0,1), 180)
    ids = torch.tensor([tokenizer.windows(BODIES[0])[0].ids])
    target = ids[0,1].clone()
    ids[0,1] = 2
    masked = model.encoder.masked_logits(ids, (torch.tensor([0]),torch.tensor([1])))
    loss = (output - torch.tensor([1.,4.,2.,3.,1.,5.])).square().mean() + torch.nn.functional.cross_entropy(masked,target[None])
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.encoder.embedding.weight.grad.abs().sum() > 0
    assert windows[-1]["token_end"] == len(tokenizer.tokenizer.encode(BODIES[0]).ids)


def test_tokenizer_partition_and_untruncated_windows(tokenizer, tmp_path):
    with pytest.raises(ValueError,match="training partition"):
        SourceTokenizer.train([{"text":"def wrong(): pass", "split":"test"}])
    text = BODIES[0] * 100
    windows = tokenizer.windows(text)
    assert len(windows) > 1 and windows[0].token_start == 0
    assert windows[-1].token_end == len(tokenizer.tokenizer.encode(text).ids)
    assert all(not w.truncated and w.source_sha256 == text_hash(text) for w in windows)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    assert SourceTokenizer.load(path).sha256 == tokenizer.sha256


def test_position_integrity_visibility_and_immutability():
    position = make_position()
    assert Position.from_dict(position.to_dict()).identity == position.identity
    with pytest.raises(TypeError):
        position.messages[0]["content"] = "different"
    with pytest.raises(ValueError,match="hash mismatch"):
        replace(position.candidates[0],text=BODIES[0].replace("else 0", "else 9"))
    with pytest.raises(ValueError,match="unknown"):
        replace(position,visibility="unknown",visible=(Exposure("x.py",1,1,"x\n",text_hash("x\n")),))
    duplicate = replace(position.candidates[0], id="duplicate")
    overlap = replace(position,candidates=(*position.candidates,duplicate))
    assert not overlap.feasible((0,5))
    assert position.feasible(()) and position.tokens(()) == 0
    assert position.tokens((0,2)) == position.tokens((2,0))


def test_delta_full_and_undo(evaluator):
    position = make_position()
    prepared,_ = evaluator.prepare(position)
    acc = prepared.accumulator()
    for i in (3,0,2):
        acc.add(i)
        selected = tuple(acc.selected)
        torch.testing.assert_close(acc.evaluate(evaluator.model.head,position.tokens(selected)),
                                   prepared.evaluate(evaluator.model.head,selected,position.tokens(selected)),atol=1e-6,rtol=1e-6)
    acc.remove(0)
    acc.add(1)  # swap represented by reversible removal/addition
    torch.testing.assert_close(acc.evaluate(evaluator.model.head,position.tokens((1,2,3))),
                               prepared.evaluate(evaluator.model.head,(3,2,1),position.tokens((1,2,3))),atol=1e-6,rtol=1e-6)
    for i in (1,2,3): acc.remove(i)
    torch.testing.assert_close(acc.evaluate(evaluator.model.head,0),prepared.evaluate(evaluator.model.head,(),0),atol=1e-6,rtol=1e-6)


def test_cache_invalidation_and_manifest_refusal(evaluator, tokenizer):
    position = make_position()
    old,_ = evaluator.prepare(position)
    assert evaluator.prepare(position)[0] is old
    changed = replace(position,task=position.task+" instead preserve exceptions")
    new,_ = evaluator.prepare(changed)
    assert new is not old and not torch.equal(new.sources,old.sources)
    edited = BODIES[0].replace("else 0","else -1")
    body = replace(position.candidates[0],text=edited,source_sha256=text_hash(edited),span_sha256=text_hash(edited))
    changed = replace(position,candidates=(body,*position.candidates[1:]),source_snapshot_sha256=text_hash(edited))
    assert not torch.equal(evaluator.prepare(changed)[0].sources,old.sources)
    with pytest.raises(ValueError,match="manifest mismatch"):
        NeuralEvaluator(evaluator.model,tokenizer,{**evaluator.manifest,"kind":"logistic-relevance"})
    with pytest.raises(ValueError,match="manifest mismatch"):
        NeuralEvaluator(evaluator.model,tokenizer,{**evaluator.manifest,"tokenizer_sha256":"stale"})
    with pytest.raises(ValueError,match="manifest mismatch"):
        NeuralEvaluator(evaluator.model,tokenizer,{**evaluator.manifest,"head_version":"0"*64})
    with pytest.raises(ValueError,match="manifest mismatch"):
        NeuralEvaluator(evaluator.model,tokenizer,{**evaluator.manifest,"encoder_version":"0"*64})
    independent = NeuralEvaluator(BundleNetwork(),tokenizer)
    independent.prepare(position)
    with torch.no_grad(): independent.model.head.layers[0].bias.add_(.01)
    with pytest.raises(ValueError,match="Stale neural cache"):
        independent.prepare(position)


def test_engine_fp32_parity_and_exhaustive_optimum(evaluator):
    position = make_position()
    export = evaluator.export(position,max_nodes=100000,deadline_ms=30000,max_depth=4)
    masks = sorted(map(int,export["bundle_costs"]))
    check = run_engine({**export,"operation":"evaluate","masks":masks})
    prepared,_ = evaluator.prepare(position)
    predictions = {}
    max_error = 0.
    for row in check["evaluations"]:
        mask = row["mask"]
        selected = [i for i in range(len(position.candidates)) if mask & (1<<i)]
        expected = prepared.evaluate(evaluator.model.head,selected,position.tokens(selected)).detach()
        actual = torch.tensor(row["prediction"])
        max_error = max(max_error,float((expected-actual).abs().max()))
        predictions[mask] = row["absolute_objective"]
    assert max_error < 2e-6, max_error
    searched = run_engine(export)
    assert abs(predictions[searched["mask"]] - max(predictions.values())) < 2e-6
    assert predictions[searched["mask"]] >= predictions[searched["greedy_mask"]] - 2e-6
    assert searched["principal_variation"][-1]["kind"] == "finish"
    assert searched["neural_trace"] and searched["upstream_revision"] == "31275420c720e98fa5061c4e2a0bb4e716a85561"
    tight = run_engine({**export,"limits":{"max_nodes":0,"deadline_ms":0,"max_depth":4}})
    assert tight["mask"] == tight["greedy_mask"] and position.feasible([i for i in range(5) if tight["mask"]&(1<<i)])
    with pytest.raises(ValueError,match="Benchmark model hash mismatch"):
        run_engine(export,expected_model_sha256="0"*64)
    with pytest.raises(ValueError,match="corrupted checkpoint projections"):
        run_engine({**export,"projections":{**export["projections"],"state":[0.]*128}})
    with pytest.raises(ValueError,match="Invalid requested bundle mask"):
        run_engine({**export,"operation":"evaluate","masks":[1<<32]})
