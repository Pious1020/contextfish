"""Small task/query/path behavioral ranker; source bodies are not available."""
import torch
from torch import nn


class ChoiceNetwork(nn.Module):
    def __init__(self, features=22, buckets=32768, dimension=64, text=True):
        super().__init__()
        self.text = text
        self.embedding = nn.EmbeddingBag(buckets, dimension, mode="mean", padding_idx=0) if text else None
        width = features + (5 * dimension if text else 0)
        self.head = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, numeric, task, query, paths, owner):
        inputs = [numeric]
        if self.text:
            t, q, p = self.embedding(task)[owner], self.embedding(query)[owner], self.embedding(paths)
            inputs.extend((t, q, p, t * p, q * p))
        return self.head(torch.cat(inputs, dim=-1)).squeeze(-1)


def grouped_loss(scores, target, owner, position, group_weights, counts):
    """Listwise likelihood, equally weighting positive alternatives in a group."""
    logits = scores.new_full((len(counts), int(counts.max())), float('-inf'))
    logits[owner, position] = scores
    logp = logits.log_softmax(dim=-1)[owner, position]
    positives = target.new_zeros(len(counts)).index_add_(0, owner, target)
    losses = scores.new_zeros(len(counts)).index_add_(0, owner, -logp * target / positives[owner])
    return (losses * group_weights).mean()
