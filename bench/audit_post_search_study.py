"""Independent reconciliation of wire, session export, CLI events, and payloads."""
from __future__ import annotations

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path

from opencode_probe import ROOT, records, provider_usage, write_json, missing_usage_explained
from opencode_probe_selector import rewrite_attachment


def terminal_tool_call_ids(raw):
    """Only IDs from a completed Responses or Chat tool-call turn."""
    response_ids=set()
    chat_ids={}
    chat_finished=False
    for line in raw.splitlines():
        if not line.startswith('data: '):continue
        try:event=json.loads(line[6:])
        except json.JSONDecodeError:continue
        if event.get('type')=='response.completed':
            response_ids.update(p['call_id'] for p in event.get('response',{}).get('output',[])
                                if p.get('type')=='function_call')
        for choice in event.get('choices',[]) or []:
            if choice.get('index',0)!=0:continue
            for call in (choice.get('delta') or {}).get('tool_calls',[]) or []:
                if not call.get('id'):continue
                index=call.get('index',0)
                previous=chat_ids.get(index,'')
                if call['id']!=previous:chat_ids[index]=previous+call['id']
            if choice.get('finish_reason')=='tool_calls':chat_finished=True
    return response_ids | (set(chat_ids.values()) if chat_finished else set())


def aborted_chat_placeholder_ids(raw, exported_tools):
    """Verify incomplete streamed calls that never acquired inputs or ran.

    These explain a timeout-only export placeholder, never a completed action
    or reported usage. Full calls use terminal_tool_call_ids instead.
    """
    announced={}
    for line in raw.splitlines():
        if not line.startswith('data: '):continue
        try:event=json.loads(line[6:])
        except json.JSONDecodeError:continue
        for choice in event.get('choices',[]) or []:
            if choice.get('index',0)!=0:continue
            for call in (choice.get('delta') or {}).get('tool_calls',[]) or []:
                data=announced.setdefault(call.get('index',0),{'id':'','name':'','arguments':''})
                for key,value in [('id',call.get('id')),('name',(call.get('function') or {}).get('name'))]:
                    if value and value!=data[key]:data[key]+=value
                data['arguments']+=(call.get('function') or {}).get('arguments') or ''
    allowed=set()
    for data in announced.values():
        try:json.loads(data['arguments'])
        except json.JSONDecodeError:pass
        else:continue  # Not an incomplete placeholder.
        for part in exported_tools:
            state=part.get('state',{})
            if (data['id'] and data['name'] and part['id']==data['id'] and part.get('name')==data['name']
                    and part.get('executed') is False and not part.get('time',{}).get('ran')
                    and state.get('input')=={} and state.get('status')=='error'
                    and state.get('error',{}).get('type')=='aborted'):
                allowed.add(data['id'])
    return allowed


def cancelled_tools_reconcile(cli_ids, exported_tools, final_provider_ids, timed_out):
    """Only accept export-only aborted tools requested by the final response."""
    if not timed_out:
        return False
    extra = [p for p in exported_tools if p["id"] not in cli_ids]
    if not extra:
        return False
    return sorted(cli_ids) == sorted(p["id"] for p in exported_tools if p not in extra) and all(
        p["id"] in final_provider_ids and p.get("executed") is False
        and p.get("state", {}).get("status") == "error"
        and p["state"].get("error", {}).get("type") == "aborted"
        for p in extra
    )


def audit_attempt(evidence):
    evidence = Path(evidence)
    request = json.loads((evidence / "request.json").read_text())
    summary = json.loads((evidence / "summary.json").read_text())
    export = json.loads((evidence / "session-export.json").read_text())
    events, wire = records(evidence / "agent.jsonl"), records(evidence / "wire.jsonl")
    original_prompt = export["messages"][0].get("text")
    cli_calls = [e["part"]["id"] for e in events if e.get("type") == "tool_use"]
    export_tools = [part for message in export["messages"] for part in message.get("content", []) if part.get("type") == "tool"]
    export_calls = [p["id"] for p in export_tools]
    usage = provider_usage(evidence)
    raw_usage = [r["usage"] for r in usage]
    tokens = export["info"]["tokens"]
    totals = summary.get("tokens") or summary.get("tokens_observed_partial")
    expected = ({"input": totals["uncached_input_tokens"], "output": totals["output_tokens"] - totals["reasoning_tokens_included_in_output"], "reasoning": totals["reasoning_tokens_included_in_output"], "cache": {"read": totals["cached_input_tokens"], "write": 0}} if totals else None)
    checks = {"prompt_identity": original_prompt == request["prompt"], "session_identity": export["info"]["id"] == summary["sessions"][0], "tool_ids_agree": sorted(cli_calls) == sorted(export_calls), "session_usage_equals_provider": tokens == expected, "provider_completion_count": len(raw_usage) == summary["provider_requests"], "wire_usage_arithmetic": all(u["total_tokens"] == u["input_tokens"] + u["output_tokens"] for u in raw_usage)}
    selection = next((r for r in wire if r["type"] == "selection"), None)
    request_checks = []
    for r in wire:
        if r["type"] != "request":
            continue
        raw = (evidence / f"request-original-{r['requestID']:03}.json").read_bytes()
        original = json.loads(raw)
        intended = copy.deepcopy(original)
        if request["arm"] == "augment" and selection and r["requestID"] >= selection["requestID"]:
            rewrite_attachment(intended,selection['call_id'],selection['original'],selection['selection']['attachment'])
        request_checks.append(intended == r["request"] and sha256(raw).hexdigest() == r["original_sha256"])
    checks["only_intended_payload_changes"] = bool(request_checks) and all(request_checks)
    final_ids = set()
    if not checks["tool_ids_agree"]:
        last=next((r for r in reversed(wire) if r['type']=='request'),None)
        raw=evidence/f"response-{last['requestID']:03}.txt" if last else None
        if raw and raw.exists():
            final_ids=terminal_tool_call_ids(raw.read_text())
            if summary['timed_out']:
                final_ids |= aborted_chat_placeholder_ids(raw.read_text(),export_tools)
    aborted = cancelled_tools_reconcile(cli_calls, export_tools, final_ids, summary["timed_out"])
    censorable = {"provider_completion_count"} | ({"tool_ids_agree"} if aborted else set())
    explained = missing_usage_explained(evidence, usage)
    structural = all(v for k,v in checks.items() if k not in {'provider_completion_count'})
    if not totals:
        # With zero terminal usage, retain only a confirmed zero exported
        # accumulator. It says nothing about unreported provider billing.
        structural = all(v for k,v in checks.items() if k not in {'provider_completion_count','session_usage_equals_provider'}) and tokens == {'input':0,'output':0,'reasoning':0,'cache':{'read':0,'write':0}}
    status = ("provider_unavailable" if explained and structural else "complete" if all(checks.values()) else
              "censored" if summary["timed_out"] and all(v for k,v in checks.items() if k not in censorable) else "audit_failure")
    return {"evidence": str(evidence), "pass": all(checks.values()), "status": status, "checks": checks,
            "missing_usage_explained_by_provider_errors": explained,
            "unreported_provider_billing": "unknown" if not checks['provider_completion_count'] else "none",
            "terminal_cancelled_tools_reconciled": aborted, "provider_calls": len(raw_usage), "cli_step_finish_events": sum(e.get("type") == "step_finish" for e in events), "usage_explanation": "OpenCode session input excludes cache; session output excludes reasoning. Provider input/output include those components. CLI step_finish events can omit the final text-only call; provider terminal usage and session export are the complete sources. At a wall timeout, export can retain a final provider-requested aborted tool that CLI never emitted; it is verified separately and remains censored tool telemetry."}


def main(output):
    output = Path(output)
    rows = [audit_attempt(p.parent) for p in sorted(output.glob("*/*/outcome.json"))]
    result = {"attempts": len(rows), "pass": bool(rows) and all(r["pass"] for r in rows), "no_integrity_failures": bool(rows) and all(r["status"] != "audit_failure" for r in rows), "results": rows}
    write_json(output / "audit.json", result)
    print(json.dumps({"attempts": len(rows), "pass": result["pass"], "no_integrity_failures": result["no_integrity_failures"], "statuses": {s: sum(r["status"] == s for r in rows) for s in ("complete", "censored", "audit_failure")}, "failed": [r for r in rows if r["status"] == "audit_failure"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "runs/post-search-probe/study")
    main(parser.parse_args().output)
