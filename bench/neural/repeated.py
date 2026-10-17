"""Repeated post-search decisions applied to actual full provider requests.

The hosted model is never called by bundle search. Transport attachments are
replaced at the next eligible search; historical tool results remain unchanged.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from opencode_probe_selector import result_text, tool_outputs
from contextfish.neural.candidates import position_from_request
from contextfish.neural.contract import Exposure, text_hash
from contextfish.neural.selection import lexical_select


class RepeatedIntervention:
    def __init__(self, workspace, task, *, selector=lexical_select, candidate_limit=32, evidence=None, policy=None):
        self.workspace, self.task = Path(workspace), task
        self.selector, self.candidate_limit = selector, candidate_limit
        self.evidence = Path(evidence) if evidence else None
        self.policy = policy or {"version": "repeated-lexical-structural-v2", "boundary": "every new completed grep/glob step", "budget_scope": "active_contextfish"}
        self.seen, self.historical = set(), []
        self.active, self.anchor, self.attachment = (), None, ""
        self.original, self.decisions = None, 0

    def apply(self, body):
        if body.get("previous_response_id"):
            raise ValueError("Active-pack replacement requires an audited full request; retained provider state unsupported")
        started = time.perf_counter()
        views = list(tool_outputs(body))
        # Native OpenCode history does not contain relay attachments. A supplied
        # already-augmented body must match the exact prior attachment.
        for item, key, identifier, _, _ in views:
            if identifier == self.anchor and item.get(key) == self.original + self.attachment:
                item[key] = deepcopy(self.original)
        new = [(item, key, identifier, name, args) for item, key, identifier, name, args in views
               if name in {"grep", "glob"} and identifier not in self.seen]
        self.seen.update(identifier for _, _, identifier, _, _ in views)
        event = None
        if new:
            for source in self.active:
                exposure = Exposure(source.path, source.start_line, source.end_line, source.text, source.span_sha256)
                if exposure not in self.historical:
                    self.historical.append(exposure)
            # Parallel searches completed in the same step form one decision.
            queries = []
            for _, _, _, _, args in new:
                args = json.loads(args) if isinstance(args, str) else args
                queries.append(str(args.get("pattern", "")))
            position, metadata = position_from_request(self.workspace, self.task, "\n".join(queries), deepcopy(body),
                continuation_policy=self.policy, decision_index=self.decisions, previous_pack_ids=tuple(s.id for s in self.active),
                historical=tuple(self.historical), limit=self.candidate_limit)
            selection = self.selector(position, metadata)
            chosen = tuple(selection["selected"])
            if not position.feasible(chosen):
                raise ValueError("Selector returned an infeasible source bundle")
            self.active = tuple(position.candidates[i] for i in chosen)
            self.attachment = position.render(chosen)
            item, key, self.anchor, _, _ = new[-1]
            if not isinstance(item.get(key), str):
                raise ValueError("Source attachment requires the audited textual search output")
            self.original = item[key]
            self.decisions += 1
            event = {"decision_index": self.decisions - 1, "call_ids": [v[2] for v in new], "position_sha256": position.identity,
                     "selection": selection, "delivery_tokens": position.tokens(chosen), "candidate_metadata": metadata,
                     "seconds": time.perf_counter() - started, "budget_scope": "active_contextfish"}
            if self.evidence:
                self.evidence.mkdir(parents=True, exist_ok=True)
                (self.evidence / f"position-{self.decisions:03d}.json").write_text(json.dumps(position.to_dict(), indent=2) + "\n")
                (self.evidence / f"selection-{self.decisions:03d}.json").write_text(json.dumps(event, indent=2) + "\n")
                (self.evidence / f"pack-{self.decisions:03d}.txt").write_text(self.attachment)
        # Never redispatch source made stale by a tool edit, even without a new
        # search. The next eligible search can propose the edited source anew.
        if any(not (self.workspace / s.path).is_file() or text_hash((self.workspace / s.path).read_text()) != s.source_sha256 for s in self.active):
            self.active, self.attachment = (), ""
            event = {**(event or {}), "source_integrity": "active attachment invalidated by source edit"}
        for item, key, identifier, _, _ in views:
            if identifier == self.anchor and self.attachment:
                if item.get(key) != self.original:
                    raise ValueError("Original search observation changed; stale attachment refused")
                item[key] = self.original + self.attachment
                return event
        # Compaction removed the anchor: no attachment is claimed visible.
        if self.attachment:
            event = {**(event or {}), "visibility": "active source anchor absent from actual request"}
        return event
