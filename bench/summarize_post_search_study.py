"""All-attempt paired reporting; no inferred zero usage or price assumptions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from opencode_probe import ROOT, records, write_json


def summarize(plan_path, output):
    plan = json.loads(Path(plan_path).read_text())
    output = Path(output)
    outcomes = []
    for task in plan["tasks"]:
        for arm in plan["arms"]:
            evidence = output / task["id"] / arm
            path = evidence / "outcome.json"
            if not path.exists():
                continue
            row = json.loads(path.read_text())
            metadata = json.loads((evidence / "request.json").read_text())
            wire = records(evidence / "wire.jsonl") if (evidence / "wire.jsonl").exists() else []
            decision = next((r for r in wire if r["type"] == "selection"), None)
            row["selected_spans"] = [{k: s[k] for k in ("path", "start", "end", "score")} for s in decision["selection"]["selected"]] if decision else []
            row["search_query"] = decision["query"] if decision else None
            repeats = []
            if decision and decision["delivered"]:
                selected_paths = {s["path"] for s in decision["selection"]["selected"]}
                workspace = Path(metadata["workspace"])
                for event in records(evidence / "agent.jsonl"):
                    part = event.get("part", {})
                    state = part.get("state", {})
                    if event.get("type") != "tool_use" or part.get("tool") != "read" or state.get("time", {}).get("start", 0) < decision["time"] * 1000:
                        continue
                    path_string = state.get("input", {}).get("path", "")
                    candidate = Path(path_string)
                    if not candidate.is_absolute():
                        candidate = workspace / candidate
                    try:
                        relative = str(candidate.relative_to(workspace))
                    except ValueError:
                        continue
                    if relative in selected_paths:
                        repeats.append({"path": relative, "input": state.get("input"), "note": "Parent-file reread; may request additional surrounding evidence"})
            row["parent_file_reads_after_attachment"] = repeats
            outcomes.append(row)
    write_json(output / "results.json", {"schema": "contextfish.post-search-results.v1", "planned_pairs": len(plan["tasks"]), "outcomes": outcomes})
    fields = ["task", "arm", "grade", "integrity_pass", "requests", "reads", "seconds", "attached", "attachment_tokens", "input_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens", "total_tokens"]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in outcomes:
            writer.writerow({k: row.get(k, (row.get("tokens") or {}).get(k)) for k in fields})
    lines = ["# Post-search development feasibility results", "", "Small paired full-task policy study; not identical checkpoint replay or held-out confirmation.", "", "| Task | Arm | Graded | Calls | Reads | Total tokens | Uncached input | Seconds | Attached tokens |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in outcomes:
        token = row.get("tokens") or {}
        lines.append(f"| {row['task']} | {row['arm']} | {row['grade']} | {row['requests']} | {row['reads']} | {token.get('total_tokens', 'unavailable')} | {token.get('uncached_input_tokens', 'unavailable')} | {row['seconds']:.1f} | {row['attachment_tokens']} |")
    pairs = []
    starts = []
    for task in plan["tasks"]:
        group = {r["arm"]: r for r in outcomes if r["task"] == task["id"]}
        if len(group) == 2:
            pairs.append(group)
            first = [json.loads((output / task["id"] / arm / "request-original-001.json").read_text()) for arm in plan["arms"]]
            for payload in first:
                payload.pop("prompt_cache_key", None)
            starts.append({"task": task["id"], "first_request_equal_ignoring_prompt_cache_key": first[0] == first[1]})
    write_json(output / "paired-starts.json", starts)
    lines += ["", f"Completed outcomes: {len(outcomes)} / {2 * len(plan['tasks'])}. Complete task pairs: {len(pairs)}.", ""]
    if starts:
        different = [s["task"] for s in starts if not s["first_request_equal_ignoring_prompt_cache_key"]]
        lines += [f"First model requests match across {sum(s['first_request_equal_ignoring_prompt_cache_key'] for s in starts)}/{len(starts)} pairs after excluding only the per-session prompt-cache key. Nonmatching pairs: {', '.join(different) or 'none'}. Resuming after an interruption can use a new disposable directory, changing environment text. Later stochastic search prefixes can diverge in every pair. Alternating arm order does not eliminate cache/timing variance.", ""]
    if pairs:
        lines += ["All complete task pairs below retain timeout attempts and their independently graded partial patches. Requests count attempted model requests, including retries/interrupted calls; it is not a claim about billed calls.", "", "| All-pair metric | Control | Augment |", "|---|---:|---:|"]
        for label, function in (("Graded patches passing", lambda r: int(r["grade"] == "passed")), ("Completed agent processes", lambda r: int(r["agent_exit"] == 0 and not r["timed_out"])), ("Model requests", lambda r: r["requests"]), ("Read calls", lambda r: r["reads"]), ("Agent seconds", lambda r: r["seconds"])):
            values = [sum(function(p[arm]) for p in pairs) for arm in plan["arms"]]
            lines.append(f"| {label} | {values[0]:.1f} | {values[1]:.1f} |")
        lines += [""]
    valid = [p for p in pairs if all(p[a]["integrity_pass"] and p[a].get("tokens") for a in plan["arms"])]
    if valid:
        lines += [f"Paired complete-token-usage subset: {len(valid)} tasks; failed correctness grades remain included. Timeout tool events can remain censored even when all provider usage is available.", ""]
        totals = {}
        for arm in plan["arms"]:
            rows = [p[arm] for p in valid]
            totals[arm] = {"solves": sum(r["grade"] == "passed" for r in rows), "calls": sum(r["requests"] for r in rows), "reads": sum(r["reads"] for r in rows), "seconds": sum(r["seconds"] for r in rows), **{k: sum(r["tokens"][k] for r in rows) for k in ("total_tokens", "uncached_input_tokens", "cached_input_tokens", "output_tokens")}}
        write_json(output / "paired-totals.json", totals)
        lines += ["| Metric | Control | Augment | Change |", "|---|---:|---:|---:|"]
        for key in totals["control"]:
            c, a = totals["control"][key], totals["augment"][key]
            change = f"{a - c:+.1f}" if key == "solves" else (f"{100*(a/c-1):+.1f}%" if c else "undefined")
            lines.append(f"| {key} | {c:.1f} | {a:.1f} | {change} |")
        lines += ["", "Price sensitivity below is illustrative, not Muse billing or a correctness-adjusted utility claim. Unit cost = uncached input + α × cached input + β × output (reasoning already included).", "", "| α (cached input) | β (output) | Augment vs control |", "|---:|---:|---:|"]
        for alpha in (0, 0.1, 1):
            for beta in (1, 4):
                costs = {arm: t["uncached_input_tokens"] + alpha*t["cached_input_tokens"] + beta*t["output_tokens"] for arm, t in totals.items()}
                lines.append(f"| {alpha} | {beta} | {100*(costs['augment']/costs['control']-1):+.1f}% |")
    treatment_rows = [r for r in outcomes if r["arm"] == "augment"]
    lines += ["", f"Actual attachments in treatment: {sum(r['attached'] for r in treatment_rows)} / {len(treatment_rows)} attempts.", "", "## Delivered evidence and subsequent file reads", ""]
    for row in treatment_rows:
        lines.append(f"- {row['task']}: query `{json.dumps(row['search_query'], ensure_ascii=False)}`; selected `{json.dumps(row['selected_spans'])}`; subsequent reads of attached parent files: {len(row['parent_file_reads_after_attachment'])}.")
    censored = [r for r in outcomes if not r.get("tokens")]
    lines += ["", "## Incomplete usage", ""]
    for row in censored:
        lines.append(f"- {row['task']} / {row['arm']}: complete usage unavailable; observed partial components `{json.dumps(row.get('tokens_observed_partial'))}`. No finite upper bound is inferred from observed calls.")
    audit_path = output / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        statuses = {status: sum(r["status"] == status for r in audit["results"]) for status in ("complete", "censored", "audit_failure")}
        lines += ["", "## Independent audit", "", f"Audited {audit['attempts']} attempts: `{json.dumps(statuses)}`. All-raw-checks pass: {audit['pass']}; no unexplained integrity failures: {audit.get('no_integrity_failures')}. Pytest augmentation retains complete provider usage, but its export-only final aborted shell call is verified against the final provider response and reported as censored tool telemetry. Requests 1963 augmentation has incomplete terminal usage. Neither timeout was replaced."]
    lines += ["", "## Interpretation limits", "", "Single attempts per policy/task and reused Python development issues cannot establish correctness parity, stable savings, or transfer to other agents. Agent search prefixes differ. Complete token totals include every captured model call and repeated prompt exposure; cached input and reasoning are not counted twice. Missing usage is unavailable, and no complete all-roster cost conclusion is possible when usage is censored. Protocol amendment 1 retained a timeout after an isolated recovered upstream read failure without rerunning it. Timing includes the local audit transport and logging, but excludes independent grading and source setup. Any pre-import/tokenizer startup is outside that timer and must be included in deployment accounting. Parent-file rereads are diagnostics, not proof that attached evidence was ignored. The local token cap uses cl100k_base as an explicit proxy, not a verified Muse tokenizer.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"outcomes": len(outcomes), "pairs": len(pairs), "valid_pairs": len(valid), "report": str(output / "REPORT.md")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=ROOT / "bench/post-search-probe-plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/post-search-probe/study")
    args = parser.parse_args()
    summarize(args.plan, args.output)
