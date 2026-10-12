"""Immutable observable checkpoints and hard source/delivery constraints.

No grades, reference patches, future reads, or inferred hidden model state belong
in a position. An empty optional action retains any mandatory source spans.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import itertools
import json
from pathlib import PurePosixPath
from typing import Any

import tiktoken

POSITION_SCHEMA = "contextfish.position.v2"
SELECT_SCHEMA = "contextfish.select.v2"
RENDER_VERSION = "contextfish.canonical-source.v2.1"
MAX_CANDIDATES, MAX_SELECTED = 32, 4
RESOURCE_NAMES = ("uncached_input", "cached_input", "output", "model_calls", "elapsed_seconds")


class FrozenDict(dict):
    def _immutable(self, *args, **kwargs):
        raise TypeError("Checkpoint mappings are immutable")
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def freeze(value):
    if isinstance(value, dict):
        return FrozenDict((k, freeze(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(freeze(v) for v in value)
    return value


def digest(value: Any) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def text_hash(text: str) -> str:
    return sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class SourceSpan:
    id: str
    path: str
    start_line: int
    end_line: int
    text: str
    source_sha256: str
    span_sha256: str
    kind: str = "function"
    complete: bool = True
    mandatory: bool = False
    edges: tuple[str, ...] = ()
    edges_known: bool = False

    def __post_init__(self):
        object.__setattr__(self, "edges", tuple(self.edges))
        path = PurePosixPath(self.path)
        if path.is_absolute() or ".." in path.parts or not self.id or not self.path:
            raise ValueError("Source requires a nonempty ID and repository-relative path")
        if self.start_line < 1 or self.end_line < self.start_line or not self.text:
            raise ValueError("Source body and valid range are mandatory")
        if len(self.text.splitlines()) != self.end_line - self.start_line + 1:
            raise ValueError("Source body/range line count mismatch")
        if text_hash(self.text) != self.span_sha256:
            raise ValueError("Source body hash mismatch")
        if len(self.source_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.source_sha256):
            raise ValueError("Full source SHA-256 is mandatory")
        if self.kind not in {"file", "function", "method", "test", "range"}:
            raise ValueError("Unknown source span kind")
        if self.kind == "range" and self.complete:
            raise ValueError("Explicit ranges must be marked incomplete")


@dataclass(frozen=True)
class Exposure:
    """One exact body in the actual request, or a separately recorded old exposure."""
    path: str
    start_line: int
    end_line: int
    text: str
    span_sha256: str

    def __post_init__(self):
        if text_hash(self.text) != self.span_sha256:
            raise ValueError("Exposure body hash mismatch")
        if self.start_line < 1 or len(self.text.splitlines()) != self.end_line - self.start_line + 1:
            raise ValueError("Exposure range mismatch")


@dataclass(frozen=True)
class Position:
    task: str
    query: str
    feedback: str
    repository_commit: str | None
    source_snapshot_sha256: str
    messages: tuple[dict, ...]
    candidates: tuple[SourceSpan, ...]
    continuation_policy_sha256: str
    versions: dict[str, str]
    visible: tuple[Exposure, ...] = ()
    historical: tuple[Exposure, ...] = ()
    visibility: str = "unknown"
    decision_index: int = 0
    previous_pack_ids: tuple[str, ...] = ()
    remaining: dict[str, float | None] = field(default_factory=dict)
    budget: int = 1500
    budget_scope: str = "active_contextfish"
    tokenizer: str = "cl100k_base"
    intervention_boundary: str = "post-search/pre-provider"

    def __post_init__(self):
        object.__setattr__(self, "messages", freeze(self.messages))
        for name in ("candidates", "visible", "historical", "previous_pack_ids"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "versions", freeze(self.versions))
        object.__setattr__(self, "remaining", freeze(self.remaining))
        if not self.task or not self.messages or not self.continuation_policy_sha256:
            raise ValueError("Task, actual ordered provider messages and continuation policy are required")
        if self.visibility not in {"known", "unknown"} or (self.visibility == "unknown" and self.visible):
            raise ValueError("Unreliable visibility must be explicitly unknown")
        if len(self.candidates) > MAX_CANDIDATES or len({c.id for c in self.candidates}) != len(self.candidates):
            raise ValueError("At most 32 uniquely identified candidates are allowed")
        if self.decision_index < 0 or not 0 < self.budget <= 1500:
            raise ValueError("Invalid decision index or delivery budget")
        if self.budget_scope not in {"active_contextfish", "per_decision"}:
            raise ValueError("Explicit repeated-decision budget scope is required")
        if len(self.source_snapshot_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.source_snapshot_sha256):
            raise ValueError("Immutable dirty-source snapshot identity is required")
        ids = {c.id for c in self.candidates}
        if any(set(c.edges) - ids for c in self.candidates):
            raise ValueError("Structural edge references unknown candidates")
        # Fail before search when the required source cannot be delivered.
        if not self.feasible(self.required):
            raise ValueError("Mandatory spans violate source, overlap, count or rendered-budget constraints")

    @property
    def required(self):
        return tuple(i for i, c in enumerate(self.candidates) if c.mandatory)

    @property
    def identity(self):
        return digest(self.to_dict())

    def to_dict(self):
        return {"schema": POSITION_SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        if data.pop("schema", None) != POSITION_SCHEMA:
            raise ValueError("Expected contextfish.position.v2")
        data["candidates"] = tuple(SourceSpan(**{**c, "edges": tuple(c.get("edges", ()))}) for c in data["candidates"])
        for key in ("visible", "historical"):
            data[key] = tuple(Exposure(**e) for e in data.get(key, ()))
        for key in ("messages", "previous_pack_ids"):
            data[key] = tuple(data.get(key, ()))
        return cls(**data)

    def render(self, selected):
        return render(tuple(self.candidates[i] for i in self.normalize(selected)))

    def normalize(self, selected):
        ids = tuple(sorted(selected))
        if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < len(self.candidates) for i in ids):
            raise ValueError("Duplicate or unknown selected candidate")
        return ids

    def tokens(self, selected):
        return len(tiktoken.get_encoding(self.tokenizer).encode(self.render(selected), disallowed_special=()))

    def feasible(self, selected):
        ids = self.normalize(selected)
        if len(ids) > MAX_SELECTED or not set(self.required) <= set(ids):
            return False
        for i, j in itertools.combinations(ids, 2):
            a, b = self.candidates[i], self.candidates[j]
            if a.path == b.path:
                if a.source_sha256 != b.source_sha256 or max(a.start_line, b.start_line) <= min(a.end_line, b.end_line):
                    return False
        return self.tokens(ids) <= self.budget

    def exact_cost_table(self):
        """Reference feasibility table; measured preprocessing, never hidden overhead.

        Complete rendered costs avoid pretending BPE tokenization is additive.
        The production renderer/cost cache can replace this implementation only
        after equivalent feasibility checks and end-to-end timing measurements.
        """
        costs = {}
        for size in range(MAX_SELECTED + 1):
            for ids in itertools.combinations(range(len(self.candidates)), size):
                if self.feasible(ids):
                    costs[str(sum(1 << i for i in ids))] = self.tokens(ids)
        return costs


def render(spans):
    if not spans:
        return ""
    parts = ["[CONTEXTFISH SOURCE: original repository text; partial ranges are labeled]\n"]
    for c in sorted(spans, key=lambda s: (s.path, s.start_line, s.end_line, s.id)):
        partial = " partial" if not c.complete else " complete"
        parts.append(f"\n{c.path}:{c.start_line}-{c.end_line} [{c.kind}{partial}]\n")
        parts.append(c.text)
        parts.append("\n")
    parts.append("[/CONTEXTFISH SOURCE]")
    return "".join(parts)
