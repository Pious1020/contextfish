"""Leakage boundaries and recoverable training for the unattended source job."""
from hashlib import sha256
import json

import pytest

from bench.neural.collect_sources import PARTITIONS, partition
from bench.neural.overnight import bound_records, repository_choices
from bench.neural.prepare_corpus import prepare


def row(repo, text, path="source.py"):
    return {"repository": repo, "base_commit": "1" * 40, "path": path, "git_blob": "2" * 40,
            "text": text, "source_sha256": sha256(text.encode()).hexdigest(),
            "split": partition(repo, json.loads(PARTITIONS.read_text())), "verified_checkpoint_source": True,
            "task_ids": [], "checkpoints": []}


def test_expansion_respects_reservation_and_previous_repositories():
    lock = json.loads(PARTITIONS.read_text())
    records = [row("development/" + str(i), "x=1\n") for i in range(20)]
    excluded = {r["repository"] for r in records[:4]}
    selected = repository_choices(records, excluded, train_count=3, validation_count=2)
    assert not ({r["repository"] for r in selected} & excluded)
    assert len({r["repository"] for r in selected}) == len(selected)
    assert all(sum(r["split"] == s for r in selected) <= n for s, n in (("train", 3), ("validation", 2)))
    reserved = row(lock["confirmation_reserved_repositories"][0], "x=1\n")
    with pytest.raises(ValueError, match="Reserved"):
        repository_choices([reserved], set())


def test_budget_keeps_whole_bodies_and_observed_sources_first():
    from types import SimpleNamespace
    tokenizer = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text: SimpleNamespace(ids=list(text))))
    observed = {**row("development/a", "12345"), "split": "train", "checkpoints": [{"prefix": "verified"}]}
    other = {**row("development/b", "12345678"), "split": "train"}
    val = {**row("development/c", "abc"), "split": "validation"}
    retained, report = bound_records([other, val, observed], tokenizer, limits={"train": 8, "validation": 3})
    assert observed in retained and other not in retained and val in retained
    assert report["reference_token_counts"] == {"train": 5, "validation": 3}
    assert retained[0]["text"] == "12345"


def test_merging_again_preserves_ambiguous_source_provenance(tmp_path):
    original = row("development/source", "def a():\n    return 1\n")
    original["duplicate_sources"] = [
        {k: original[k] for k in ("repository", "base_commit", "path", "git_blob")},
        {**{k: original[k] for k in ("repository", "base_commit", "path", "git_blob")}, "path": "copied.py"},
    ]
    source = tmp_path / "already-frozen.jsonl"
    source.write_text(json.dumps(original) + "\n")
    prepare([source], tmp_path / "merged")
    merged = json.loads((tmp_path / "merged/corpus.jsonl").read_text())
    assert {o["path"] for o in merged["duplicate_sources"]} == {"source.py", "copied.py"}


def test_recovery_contains_real_encoder_update_and_no_utility_update(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from bench.neural.train import train
    from contextfish.neural.model import BundleNetwork
    torch.set_num_threads(2)
    rows = [row("development/" + str(i), f"def parse_{i}(value):\n    return int(value) + {i}\n") for i in range(10)]
    assert {r["split"] for r in rows} == {"train", "validation"}
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))
    train(corpus, tmp_path / "fit", epochs=1, max_steps=1, recovery_interval=1)
    saved = torch.load(tmp_path / "fit/recovery.pt", weights_only=True)
    torch.manual_seed(317)
    initial = BundleNetwork().state_dict()
    assert any(not torch.equal(v, initial[k]) for k, v in saved["state_dict"].items() if k.startswith("encoder."))
    assert all(torch.equal(v, initial[k]) for k, v in saved["state_dict"].items() if not k.startswith("encoder."))
    assert saved["updates"] == 1 and saved["next_batch_start"] == 8
    assert saved["mask_rng_state"].numel() and saved["optimizer"]["state"]
