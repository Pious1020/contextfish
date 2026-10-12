"""V2 CLI pack: identical evaluator/search/admission used by the agent adapter."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .contract import Position, text_hash
from .runtime import NeuralEvaluator
from .selection import neural_select


def pack(workspace, position_file, checkpoint, *, method="engine", expected_model_sha256=None,
         task=None, budget=1500, deadline_ms=50, max_nodes=10000):
    position = Position.from_dict(json.loads(Path(position_file).read_text()))
    if task is not None and task != position.task:
        raise ValueError("CLI task differs from the captured position")
    if budget != position.budget:
        raise ValueError("CLI budget differs from the captured position")
    root = Path(workspace).resolve()
    # A captured position is immutable; a changed checkout requires rebuilding
    # it and reconditioning rather than returning stale original-source text.
    for source in position.candidates:
        path = root / source.path
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file() or text_hash(path.read_text()) != source.source_sha256:
            raise ValueError("Captured source changed; rebuild the position before packing")
    evaluator = NeuralEvaluator.load(checkpoint)
    if expected_model_sha256 is not None and evaluator.model_sha256 != expected_model_sha256:
        raise ValueError("CLI benchmark model hash mismatch")
    selection = neural_select(evaluator, position, method=method, deadline_ms=deadline_ms, max_nodes=max_nodes)
    chosen = selection["selected"]
    return {"schema": "contextfish.pack.v2", "position_sha256": position.identity,
            "model": evaluator.manifest, "selection": selection,
            "text": position.render(chosen), "tokens": position.tokens(chosen), "budget": position.budget,
            "selected": [asdict(position.candidates[i]) for i in chosen],
            "warnings": [selection["admission"]] if not chosen else [],
            "stats": {"source_encoding": evaluator.stats, "selection_seconds": selection["seconds"]}}
