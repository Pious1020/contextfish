"""Full source/task CNN, symmetric pairs, and signed nonlinear outcome heads."""
from __future__ import annotations

from dataclasses import dataclass
import itertools

import torch
from torch import nn
from torch.nn import functional as F

from . import ARCHITECTURE_VERSION, MODEL_KIND
from .tokenizer import VOCABULARY_SIZE

SOURCE_FEATURES, RELATION_FEATURES, STATE_FEATURES = 12, 8, 12
SOURCE_DIM, PAIR_DIM = 128, 64


class SourceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCABULARY_SIZE, 64, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(64, 64, k, padding=k // 2) for k in (3, 5, 7))
        self.pool = nn.Linear(384, SOURCE_DIM)
        # Tied-vocabulary masked-token training; no extra giant decoder table.
        self.mask_projection = nn.Linear(192, 64)

    def token_features(self, ids):
        x = self.embedding(ids).transpose(1, 2)
        return torch.cat([F.silu(conv(x)) for conv in self.convolutions], dim=1).transpose(1, 2)

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(-1)
        tokens = self.token_features(ids)
        mean = (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = tokens.masked_fill(~mask, torch.finfo(tokens.dtype).min).max(1).values
        return torch.tanh(self.pool(torch.cat((mean, maximum), -1)))

    def masked_logits(self, ids, positions, vocabulary=None):
        tokens = self.mask_projection(self.token_features(ids)[positions])
        weights = self.embedding.weight if vocabulary is None else self.embedding.weight[vocabulary]
        logits = F.linear(tokens, weights)
        if vocabulary is None:
            logits[..., :3] = -1e9  # padding/unknown/mask are never source targets
        return logits


class BundleHead(nn.Module):
    """All search-node neural work is confined to this small exported head."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(322, 192), nn.SiLU(),
                                    nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 6))

    def forward(self, state, sources, pairs, cost_count):
        raw = self.layers(torch.cat((state, sources, pairs, cost_count), dim=-1))
        return torch.cat((raw[..., :1].sigmoid(), F.softplus(raw[..., 1:])), dim=-1)


class BundleNetwork(nn.Module):
    kind = MODEL_KIND
    architecture = ARCHITECTURE_VERSION

    def __init__(self):
        super().__init__()
        self.encoder = SourceEncoder()
        self.source_projection = nn.Sequential(nn.Linear(396, 192), nn.SiLU(), nn.Linear(192, SOURCE_DIM))
        self.pair_projection = nn.Sequential(nn.Linear(520, 192), nn.SiLU(), nn.Linear(192, PAIR_DIM))
        self.state_projection = nn.Sequential(nn.Linear(268, 128), nn.Tanh())
        self.head = BundleHead()
        assert 4_000_000 <= self.parameter_count <= 6_000_000, self.parameter_count

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def parameter_report(self):
        return {"total": self.parameter_count,
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "frozen": sum(p.numel() for p in self.parameters() if not p.requires_grad),
                "by_block": {name: sum(p.numel() for p in module.parameters())
                             for name, module in self.named_children()}}

    def condition(self, task, sources, visible, source_features, relation_features, state_features):
        n = len(sources)
        tasks = task.expand(n, -1)
        a = self.source_projection(torch.cat((tasks, sources, tasks * sources, source_features), -1))
        if n:
            left = sources[:, None, :].expand(n, n, -1)
            right = sources[None, :, :].expand(n, n, -1)
            task_pairs = task.expand(n, n, -1)
            symmetric = torch.cat((left + right, (left - right).abs(), left * right,
                                   task_pairs, relation_features), -1)
            r = self.pair_projection(symmetric)
            r = r * (1 - torch.eye(n, device=r.device)[:, :, None])
        else:
            r = sources.new_zeros((0, 0, PAIR_DIM))
        state = self.state_projection(torch.cat((task, visible, state_features), -1))
        return Prepared(state, a, r)


@dataclass
class Prepared:
    state: torch.Tensor
    sources: torch.Tensor
    pairs: torch.Tensor

    def normalize(self, selected):
        ids = tuple(selected)
        if any(type(i) is not int or not 0 <= i < len(self.sources) for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Duplicate or unknown selected source index")
        return tuple(sorted(ids))

    def full(self, selected):
        selected = self.normalize(selected)
        a = self.sources[list(selected)].sum(0) if selected else self.sources.new_zeros(SOURCE_DIM)
        ij = list(itertools.combinations(selected, 2))
        r = sum((self.pairs[i, j] for i, j in ij), self.pairs.new_zeros(PAIR_DIM))
        return a, r

    def evaluate(self, head, selected, cost):
        a, r = self.full(selected)
        return head(self.state, a, r, a.new_tensor([cost / 1500, len(selected) / 4]))

    def accumulator(self, selected=()):
        ids = tuple(sorted(selected))
        a, r = self.full(ids)
        return Accumulator(self, set(ids), a, r)


@dataclass
class Accumulator:
    prepared: Prepared
    selected: set[int]
    sources: torch.Tensor
    pairs: torch.Tensor

    def add(self, i):
        self.prepared.normalize((i,))
        if i in self.selected:
            raise ValueError("Candidate already selected")
        self.pairs = self.pairs + sum((self.prepared.pairs[i, j] for j in self.selected),
                                      self.prepared.pairs.new_zeros(PAIR_DIM))
        self.sources = self.sources + self.prepared.sources[i]
        self.selected.add(i)

    def remove(self, i):
        self.prepared.normalize((i,))
        if i not in self.selected:
            raise ValueError("Candidate not selected")
        self.selected.remove(i)
        self.sources = self.sources - self.prepared.sources[i]
        self.pairs = self.pairs - sum((self.prepared.pairs[i, j] for j in self.selected),
                                      self.prepared.pairs.new_zeros(PAIR_DIM))

    def evaluate(self, head, cost):
        return head(self.prepared.state, self.sources, self.pairs,
                    self.sources.new_tensor([cost / 1500, len(self.selected) / 4]))
