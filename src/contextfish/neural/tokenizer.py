"""Train-partition byte-level BPE with explicit full-body window provenance."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

SPECIAL = ["<pad>", "<unk>", "<mask>"]
VOCABULARY_SIZE = 65_536
WINDOW_VERSION = "body-windows-256-stride-192-v1"


@dataclass(frozen=True)
class Window:
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    source_sha256: str
    ids: tuple[int, ...]
    truncated: bool = False


class SourceTokenizer:
    def __init__(self, tokenizer, provenance):
        self.tokenizer, self.provenance = tokenizer, provenance
        if provenance.get("partition") != "train" or tokenizer.get_vocab_size() > VOCABULARY_SIZE:
            raise ValueError("Tokenizer requires train-only vocabulary provenance")
        # Source literals such as '<pad>' are ordinary bytes, never control IDs.
        self.tokenizer.encode_special_tokens = True
        self.sha256 = sha256(tokenizer.to_str().encode()).hexdigest()

    @classmethod
    def train(cls, records):
        records = list(records)
        if not records or any(r.get("split") != "train" for r in records):
            raise ValueError("Vocabulary fitting accepts the training partition only")
        if any(not r.get("text") or not r.get("source_sha256") for r in records):
            raise ValueError("Verified source text and hashes are required")
        if any(sha256(r["text"].encode()).hexdigest() != r["source_sha256"] for r in records):
            raise ValueError("Vocabulary source content hash mismatch")
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=VOCABULARY_SIZE, min_frequency=2,
                                     special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tok.train_from_iterator((r["text"] for r in records), trainer)
        provenance = {"partition": "train", "requested_vocabulary_size": VOCABULARY_SIZE,
                      "fitted_vocabulary_size": tok.get_vocab_size(),
                      "source_hashes": sorted({r["source_sha256"] for r in records}),
                      "repositories": sorted({r["repository"] for r in records}),
                      "tasks": sorted({r.get("task_id", "") for r in records}),
                      "records": len(records), "window_version": WINDOW_VERSION}
        return cls(tok, provenance)

    def save(self, path):
        Path(path).write_text(json.dumps({"tokenizer": json.loads(self.tokenizer.to_str()),
                                         "provenance": self.provenance}, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        bundle = json.loads(Path(path).read_text())
        return cls(Tokenizer.from_str(json.dumps(bundle["tokenizer"])), bundle["provenance"])

    def windows(self, text, *, width=256, stride=192):
        if width < 8 or not 0 < stride <= width:
            raise ValueError("Invalid source window geometry")
        encoded = self.tokenizer.encode(text)
        if not encoded.ids:
            raise ValueError("Source/task bodies cannot be empty")
        windows = []
        for start in range(0, len(encoded.ids), stride):
            end = min(start + width, len(encoded.ids))
            windows.append(Window(start, end, encoded.offsets[start][0], encoded.offsets[end - 1][1],
                                  sha256(text.encode()).hexdigest(), tuple(encoded.ids[start:end])))
            if end == len(encoded.ids):
                break
        return windows
