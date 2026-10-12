"""Versioned cold source encoding, checkpoint conditioning, and FP32 export."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
import math
import re
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from . import ARCHITECTURE_VERSION, FEATURE_VERSION, MODEL_KIND
from .contract import RESOURCE_NAMES, digest, text_hash
from .model import SOURCE_DIM, SOURCE_FEATURES, RELATION_FEATURES
from .render_costs import RenderCostCache
from .tokenizer import WINDOW_VERSION


def weights_hash(model):
    h = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def component_versions(model):
    return {"encoder_version": weights_hash(model.encoder),
            "head_version": digest({name: weights_hash(module) for name, module in model.named_children() if name != "encoder"})}


def encode_text(model, tokenizer, text):
    """All windows are encoded, including the last one; none silently truncate."""
    windows = tokenizer.windows(text)
    device = model.encoder.embedding.weight.device
    ids = pad_sequence([torch.tensor(w.ids, dtype=torch.long, device=device) for w in windows], batch_first=True)
    vectors = model.encoder(ids)
    previous_end = 0
    lengths = []
    for window in windows:
        lengths.append(window.token_end - previous_end)
        previous_end = window.token_end
    weights = vectors.new_tensor(lengths)
    vector = (vectors * weights[:, None]).sum(0) / weights.sum()
    return vector, [{k: v for k, v in asdict(w).items() if k != "ids"} for w in windows]


def words(text):
    return set(re.findall(r"[A-Za-z_]\w*|\d+|[^\w\s]", text))


def observable_features(position):
    candidates = position.candidates
    n = len(candidates)
    source_features = torch.zeros((n, SOURCE_FEATURES))
    relations = torch.zeros((n, n, RELATION_FEATURES))
    query, task = words(position.query), words(position.task)
    for i, c in enumerate(candidates):
        body = words(c.text)
        # Exact same path, range and body only. Historical evidence is separate.
        visible = any(e.path == c.path and e.start_line == c.start_line and
                      e.end_line == c.end_line and e.span_sha256 == c.span_sha256 for e in position.visible)
        source_features[i] = torch.tensor([
            position.tokens((i,)) / 1500, math.log1p(c.end_line - c.start_line + 1) / 8,
            float(c.complete), float(c.kind == "test"), float(c.kind in {"function", "method"}),
            float(c.kind == "file"), float(c.kind == "range"), float(visible),
            len(query & words(c.path)) / max(1, len(query)),
            len(task & body) / max(1, len(task)), len(c.edges) / 32,
            float(c.id in position.previous_pack_ids)])
        for j, d in enumerate(candidates):
            relations[i, j] = torch.tensor([
                float(c.path == d.path),
                float(c.path == d.path and max(c.start_line, d.start_line) <= min(c.end_line, d.end_line)),
                float(c.span_sha256 == d.span_sha256), float((c.kind == "test") != (d.kind == "test")),
                float(d.id in c.edges or c.id in d.edges), float(c.edges_known and d.edges_known),
                len(body & words(d.text)) / max(1, len(body | words(d.text))),
                float(c.source_sha256 == d.source_sha256)])
    remaining = position.remaining
    state = torch.tensor([
        float(position.visibility == "known"), len(position.visible) / 32, len(position.historical) / 128,
        math.log1p(position.decision_index) / 8, len(position.task) / 40000,
        len(position.query) / 4000, len(position.feedback) / 16000,
        float(remaining.get("model_calls") is not None), (remaining.get("model_calls") or 0) / 100,
        float(remaining.get("elapsed_seconds") is not None), (remaining.get("elapsed_seconds") or 0) / 900,
        position.budget / 1500])
    return source_features, relations, state


class NeuralEvaluator:
    """Inference-only cache; changing any network weight requires a new instance."""
    @classmethod
    def load(cls, checkpoint, tokenizer_path=None):
        from pathlib import Path
        from .model import BundleNetwork
        from .tokenizer import SourceTokenizer
        checkpoint = Path(checkpoint)
        value = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = BundleNetwork()
        model.load_state_dict(value["state_dict"], strict=True)
        tokenizer = SourceTokenizer.load(tokenizer_path or checkpoint.parent / "tokenizer.json")
        return cls(model, tokenizer, value["manifest"])

    def __init__(self, model, tokenizer, manifest=None, max_sources=512):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.model_sha256 = weights_hash(model)
        self.manifest = manifest or {
            "kind": MODEL_KIND, "architecture": ARCHITECTURE_VERSION,
            "parameters": model.parameter_count, "model_sha256": self.model_sha256,
            "tokenizer_sha256": tokenizer.sha256, "feature_version": FEATURE_VERSION,
            **component_versions(model),
            "training_target": "untrained/plumbing-only", "status": "implemented",
            "calibrated": False, "supported_max_spans": 0,
        }
        expected = {"kind": MODEL_KIND, "architecture": ARCHITECTURE_VERSION,
                    "parameters": model.parameter_count, "model_sha256": self.model_sha256,
                    "tokenizer_sha256": tokenizer.sha256, "feature_version": FEATURE_VERSION,
                    **component_versions(model)}
        if any(self.manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Model kind/hash/architecture/tokenizer/feature manifest mismatch")
        if not self.manifest.get("encoder_version") or not self.manifest.get("head_version"):
            raise ValueError("Explicit encoder and head versions required")
        self.max_sources = max_sources
        self.source_cache, self.conditioned_cache = OrderedDict(), OrderedDict()
        self.render_cost_cache = RenderCostCache()
        self.stats = {"source_encodings": 0, "source_hits": 0, "conditioned_hits": 0,
                      "cold_encoding_seconds": 0., "conditioning_seconds": 0.}

    def assert_frozen(self):
        if weights_hash(self.model) != self.model_sha256:
            raise ValueError("Stale neural cache: model changed; construct a new evaluator")

    @torch.inference_mode()
    def source(self, text):
        key = (text_hash(text), self.manifest["encoder_version"], self.tokenizer.sha256, WINDOW_VERSION)
        if key in self.source_cache:
            self.stats["source_hits"] += 1
            self.source_cache.move_to_end(key)
            return self.source_cache[key]
        start = time.perf_counter()
        value = encode_text(self.model, self.tokenizer, text)
        self.stats["source_encodings"] += 1
        self.stats["cold_encoding_seconds"] += time.perf_counter() - start
        self.source_cache[key] = value
        if len(self.source_cache) > self.max_sources:
            self.source_cache.popitem(last=False)
        return value

    @torch.inference_mode()
    def prepare(self, position):
        self.assert_frozen()
        key = (position.identity, self.model_sha256, self.tokenizer.sha256,
               self.manifest["head_version"], FEATURE_VERSION)
        if key in self.conditioned_cache:
            self.stats["conditioned_hits"] += 1
            return self.conditioned_cache[key]
        start = time.perf_counter()
        previous_encoding_seconds = self.stats["cold_encoding_seconds"]
        task, _ = self.source(position.task + "\nSEARCH: " + position.query + "\nFEEDBACK: " + position.feedback)
        sources, provenance = [], []
        for c in position.candidates:
            vector, windows = self.source(c.text)
            sources.append(vector)
            provenance.append({"id": c.id, "path": c.path, "source_sha256": c.source_sha256,
                               "span_sha256": c.span_sha256, "windows": windows})
        sources = torch.stack(sources) if sources else task.new_zeros((0, SOURCE_DIM))
        visible = ([self.source(e.text)[0] for e in position.visible] if position.visibility == "known" else [])
        visible = torch.stack(visible).mean(0) if visible else task.new_zeros(SOURCE_DIM)
        sf, rf, state = observable_features(position)
        prepared = self.model.condition(task, sources, visible, sf.to(task), rf.to(task), state.to(task))
        self.stats["conditioning_seconds"] += time.perf_counter() - start - (self.stats["cold_encoding_seconds"] - previous_encoding_seconds)
        result = prepared, provenance
        self.conditioned_cache[key] = result
        if len(self.conditioned_cache) > 32:
            self.conditioned_cache.popitem(last=False)
        return result

    @torch.inference_mode()
    def evaluate(self, position, selected):
        selected = position.normalize(selected)
        prepared, _ = self.prepare(position)
        values = prepared.evaluate(self.model.head, selected, position.tokens(selected)).tolist()
        return {"success_probability": values[0], "remaining_resources": dict(zip(RESOURCE_NAMES, values[1:])),
                "model": dict(self.manifest), "feasible": position.feasible(selected),
                "support": {"supported": len(selected) <= self.manifest["supported_max_spans"],
                            "calibrated": self.manifest["calibrated"]}}

    @torch.inference_mode()
    def export(self, position, *, correctness_value=1., resource_weights=(0., 0., 0., 0., 0.),
               max_nodes=10000, deadline_ms=50, max_depth=4):
        self.assert_frozen()
        if len(resource_weights) != 5 or any(not math.isfinite(x) or x < 0 for x in resource_weights):
            raise ValueError("Five nonnegative finite resource weights required")
        if not math.isfinite(correctness_value) or correctness_value < 0:
            raise ValueError("Invalid correctness value")
        prepared, provenance = self.prepare(position)
        start = time.perf_counter()
        costs, cost_metadata = self.render_cost_cache.table(position)
        cost_seconds = time.perf_counter() - start
        layers = [{"weight": layer.weight.tolist(), "bias": layer.bias.tolist()}
                  for layer in self.model.head.layers if isinstance(layer, torch.nn.Linear)]
        projections = {"state": prepared.state.tolist(), "sources": prepared.sources.tolist(),
                       "pairs": prepared.pairs.tolist()}
        return {"schema": "contextfish.select.v2", "model": dict(self.manifest),
                "position_sha256": position.identity, "projections_sha256": digest(projections),
                "continuation_policy_sha256": position.continuation_policy_sha256,
                "feature_version": FEATURE_VERSION, "projections": projections, "layers": layers,
                "candidates": [asdict(c) for c in position.candidates], "bundle_costs": costs,
                "required_mask": sum(1 << i for i in position.required), "budget": position.budget,
                "objective": {"correctness_value": correctness_value, "resource_weights": list(resource_weights)},
                "limits": {"max_nodes": max_nodes, "deadline_ms": deadline_ms, "max_depth": max_depth},
                "preprocessing": {"cost_table_seconds": cost_seconds, "render_costs": cost_metadata, **self.stats},
                "source_window_provenance": provenance}
