"""Checkpoint-only randomized original-source bundles with exact support logs.

No outcome, patch, future read or grading input is accepted by this module.
This collects effects at first grep/glob output, not identical-state forks.
"""
from __future__ import annotations

import random
import re
import time

from opencode_probe_selector import select as lexical_select, tokens, words
from opencode_probe_structural import select as structural_select, HEADER, FOOTER

FEATURES = ["active", "span_count", "tokens_k", "lexical_score", "query_coverage",
            "task_coverage", "dependency_pairs", "same_file_pairs", "symbol_overlap", "visible_line_overlap"]


def render(spans):
    return HEADER + "\n\n".join(c["text"] for c in spans) + FOOTER if spans else ""


def features(spans, task, query, previous):
    task_words, query_words = words(task), words(query)
    identifiers = [words(c["text"]) for c in spans]
    all_words = set().union(*identifiers) if identifiers else set()
    known_lines = {re.sub(r"^\s*\d+[:|\t ]+", "", line).strip() for old in previous for line in old.splitlines() if line.strip()}
    source_lines = {re.sub(r"^\s*\d+[:|\t ]+", "", line).strip() for c in spans for line in c["text"].splitlines()[1:] if line.strip()}
    pairs = [(i,j) for i in range(len(spans)) for j in range(i+1,len(spans))]
    values = [float(bool(spans)), float(len(spans)), tokens(render(spans))/1000,
              sum(c.get("score",0) for c in spans)/50,
              len(query_words & all_words)/max(1,len(query_words)),
              len(task_words & all_words)/max(1,len(task_words)),
              sum(bool(spans[j].get("relation")) for i,j in pairs),
              sum(spans[i]["path"] == spans[j]["path"] for i,j in pairs),
              sum(len(identifiers[i]&identifiers[j])/max(1,min(len(identifiers[i]),len(identifiers[j]))) for i,j in pairs),
              len(source_lines & known_lines)/max(1,len(source_lines))]
    return dict(zip(FEATURES,values))


def action_space(workspace, task, query, output, previous=(), budget=1500):
    lexical = lexical_select(workspace,task,query,output,previous,budget)
    structural = structural_select(workspace,task,query,output,previous,budget)
    anchor = (structural["selected"] or lexical["selected"] or [None])[0]
    pool = structural["selected"][1:] + lexical["selected"]
    neighbor = next((c for c in pool if anchor and
                     (c["path"] != anchor["path"] or c["end"] < anchor["start"] or c["start"] > anchor["end"])),None)
    bundles = [("empty",[])]
    if anchor:
        bundles.append(("A",[anchor]))
    if neighbor:
        bundles.append(("B",[neighbor]))
        if tokens(render([anchor,neighbor])) <= budget:
            bundles.append(("AB",[anchor,neighbor]))
    return [{"action": name,"spans": spans,"attachment": render(spans),"tokens": tokens(render(spans)),
             "features": features(spans,task,query,previous)} for name,spans in bundles]


class RandomizedSelector:
    def __init__(self, rng=None, defer_ineligible=False):
        # Production collection never uses a predictable hash of task/model as
        # its assignment. Tests can inject an independently seeded RNG.
        self.rng = rng or random.SystemRandom()
        self.decision = None
        self.defer_ineligible = defer_ineligible
        self.skipped = 0

    def __call__(self, workspace, task, query, output, previous=()):
        if self.decision is not None:
            raise RuntimeError("Randomization must occur once per continuation")
        started = time.monotonic()
        options = action_space(workspace,task,query,output,previous)
        if self.defer_ineligible and len(options)==1:
            self.skipped += 1
            return {'attachment':'','selected':[],'tokens':0,'defer':True}
        index = self.rng.randrange(len(options))
        chosen = options[index]
        probability = 1/len(options)
        self.decision = {"schema": "contextfish.utility-randomization.v1", "action": chosen["action"],
                         "probability": probability,"action_space": [{**o,"probability":probability} for o in options],
                         "feature_names": FEATURES,"assignment": "uniform independent random at post-search boundary",
                         "eligible": len(options)>1,"time":time.time()}
        self.decision['prior_ineligible_searches']=self.skipped
        return {"selector": "randomized-checkpoint-bundles-v1", "attachment": chosen["attachment"],
                "tokens":chosen["tokens"],"tokenizer":"cl100k_base proxy; provider usage is authoritative",
                "selected":chosen["spans"],"randomization":self.decision,"seconds":time.monotonic()-started}
