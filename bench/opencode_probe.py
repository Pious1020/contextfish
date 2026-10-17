"""Bounded OpenCode experiment runner; all subprocess input is explicit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from opencode_probe_proxy import ProbeProxy
from opencode_probe_proxy import stream_errors
from opencode_probe_selector import rewrite_attachment

ROOT = Path(__file__).resolve().parents[1]
MODEL = "opencode/muse-spark-1.3-contributor-free"
OPENCODE = Path(os.environ.get("CONTEXTFISH_OPENCODE", str(Path.home() / ".opencode/bin/opencode"))).expanduser()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def records(path):
    result = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def provider_usage(evidence):
    """Normalize terminal usage while retaining missing-detail observability."""
    terminal = []
    for path in sorted(Path(evidence).glob("response-*.txt")):
        chat_terminal = None
        for line in path.read_text(errors="replace").splitlines():
            if not line.startswith("data: "):
                continue
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if event.get("type") in ("response.completed", "response.failed", "response.incomplete"):
                raw = event.get("response", {}).get("usage")
                if raw is None:
                    # An error terminal without accounting is not observed
                    # zero usage and must not erase preceding accounted calls.
                    continue
                terminal.append({"file": path.name, "type": event["type"], "usage": raw, "model": event.get("response", {}).get("model"),
                                 "cache_details_reported": bool(raw and 'cached_tokens' in (raw.get('input_tokens_details') or {})),
                                 "reasoning_details_reported": bool(raw and 'reasoning_tokens' in (raw.get('output_tokens_details') or {}))})
            elif event.get('usage') and 'prompt_tokens' in event['usage']:
                raw=event['usage']
                usage={'input_tokens':raw.get('prompt_tokens',0),'output_tokens':raw.get('completion_tokens',0),
                       'total_tokens':raw.get('total_tokens'),
                       'input_tokens_details':{'cached_tokens':(raw.get('prompt_tokens_details') or {}).get('cached_tokens',0)},
                       'output_tokens_details':{'reasoning_tokens':(raw.get('completion_tokens_details') or {}).get('reasoning_tokens',0)}}
                chat_terminal={'file':path.name,'type':'chat.usage','usage':usage,'raw_usage':raw,'model':event.get('model'),
                               'cache_details_reported':'cached_tokens' in (raw.get('prompt_tokens_details') or {}),
                               'reasoning_details_reported':'reasoning_tokens' in (raw.get('completion_tokens_details') or {})}
        if chat_terminal:
            terminal.append(chat_terminal)
    return terminal


def provider_stream_errors(evidence):
    errors = []
    for path in sorted(Path(evidence).glob('response-*.txt')):
        request_id = int(path.stem.split('-')[1])
        errors.extend({**error, 'requestID': request_id} for error in stream_errors(path.read_bytes()))
    return errors


def cli_provider_errors(events):
    """Provider failures emitted before the local proxy receives a request.

    Preserve only structured provider errors. Harness/configuration errors must
    still fail closed rather than masquerading as temporary provider trouble.
    """
    errors = []
    for event in events:
        error = event.get('error') if event.get('type') == 'error' else None
        if not isinstance(error, dict) or not str(error.get('type', '')).startswith('provider.'):
            continue
        status = error.get('status')
        if isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599:
            errors.append({'type': 'cli_provider_error', 'status': status,
                           'error_type': error['type'], 'requestID': None})
    return errors


def missing_usage_explained(evidence, usage=None):
    """Every request without usage must have its own explicit upstream error.

    This explains missingness; it never substitutes a zero bill or a completed
    outcome for the unavailable request.
    """
    evidence = Path(evidence)
    wire = records(evidence / 'wire.jsonl')
    requests = {r['requestID'] for r in wire if r['type'] == 'request'}
    usage = provider_usage(evidence) if usage is None else usage
    finished = {int(r['file'].split('-')[1].split('.')[0]) for r in usage}
    failed = {r['requestID'] for r in provider_stream_errors(evidence)}
    failed.update(r['requestID'] for r in wire if r['type'] == 'transport_error' or
                  (r['type'] == 'response' and r.get('status', 0) >= 400))
    missing = requests - finished
    return bool(missing) and missing <= failed


def run(workspace, evidence, prompt, *, arm="control", timeout=240, environment_overrides=None, selector=None, model=MODEL, selection_task=None):
    workspace, evidence = Path(workspace).resolve(), Path(evidence).resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ)
    environment.update(environment_overrides or {})
    environment.update(
        PWD=str(workspace),
        CONTEXTFISH_EVIDENCE=str(evidence),
        CONTEXTFISH_WORKSPACE=str(workspace),
        CONTEXTFISH_ARM=arm,
        CONTEXTFISH_PYTHON=sys.executable,
        CONTEXTFISH_PROMPT=prompt,
    )
    config_path = workspace / ".opencode/opencode.json"
    config_path.parent.mkdir(exist_ok=True)
    if config_path.exists():
        raise ValueError("Refusing to overwrite existing workspace OpenCode config")
    if not model.startswith('opencode/'):
        raise ValueError('Probe requires an explicitly named native OpenCode model')
    model_id=model.split('/',1)[1]
    argv = [str(OPENCODE), "run", "--standalone", "--format", "json", "--auto", "--model", model, "--title", "Contextfish post-search probe"]
    request_record = {"model": model, "prompt": prompt, "arm": arm, "workspace": str(workspace), "timeout": timeout, "argv": argv}
    if selection_task is not None:
        request_record['selection_task'] = selection_task
    write_json(evidence / "request.json", request_record)
    started = time.monotonic()
    timed_out = False
    interrupted = {'provider': False}
    transport = ProbeProxy(evidence, workspace, arm, prompt if selection_task is None else selection_task, selector=selector, model=model_id)
    with transport as proxy, (evidence / "agent.jsonl").open("w") as stdout, (evidence / "agent.stderr").open("w") as stderr:
        write_json(config_path, {"plugins": [{"package": str(ROOT / "bench/opencode_probe_plugin"), "options": {"evidence": str(evidence), "proxy": proxy, 'modelID':model_id}}]})
        process = subprocess.Popen(argv, cwd=workspace, env=environment, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, text=True, start_new_session=True)
        watchdog_stop = threading.Event()
        def watch_provider():
            while not watchdog_stop.wait(.25):
                if process.poll() is not None:
                    return
                if transport.availability_stop.is_set():
                    interrupted['provider'] = True
                    transport.cancel()
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    return
        watchdog = threading.Thread(target=watch_provider, daemon=True)
        watchdog.start()
        try:
            process.communicate(input=prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            transport.cancel()
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        finally:
            watchdog_stop.set()
            watchdog.join(timeout=1)
    events = records(evidence / "agent.jsonl")
    sessions = sorted({e["sessionID"] for e in events if e.get("sessionID")})
    summary = {"exit_code": process.returncode, "timed_out": timed_out, "provider_interrupted": interrupted['provider'], "seconds": time.monotonic() - started, "sessions": sessions, "model": model, "arm": arm}
    if len(sessions) == 1:
        exported = subprocess.run([str(OPENCODE), "session", "export", "--standalone", sessions[0]], cwd=workspace, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        (evidence / "export.stderr").write_text(exported.stderr)
        if exported.returncode == 0:
            (evidence / "session-export.json").write_text(exported.stdout)
            data = json.loads(exported.stdout)
            summary["export_session_exact"] = data.get("info", {}).get("id") == sessions[0]
            first = data["messages"][0]
            text = first.get("text")
            if text is None:
                text = "".join(p.get("text", "") for p in first.get("parts", []) if p.get("type") == "text")
            summary["export_prompt_exact"] = text == prompt
            summary["export_prompt_length"] = len(text)
            summary["expected_prompt_length"] = len(prompt)
            summary["export_prompt_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    boundary_path = evidence / "boundary.jsonl"
    boundary = records(boundary_path) if boundary_path.exists() else []
    wire = records(evidence / "wire.jsonl") if (evidence / "wire.jsonl").exists() else []
    requests = [r for r in wire if r["type"] == "request"]
    finishes = provider_usage(evidence)
    summary['usage_detail_observability'] = {
        'cache_complete': bool(finishes) and all(r['cache_details_reported'] for r in finishes),
        'reasoning_complete': bool(finishes) and all(r['reasoning_details_reported'] for r in finishes),
        'missing_details_policy': 'Zero defaults support export reconciliation only; missing components are unknown for pricing, not observed zeros.',
    }
    summary.update(plugin_loaded=any(r["type"] == "plugin_loaded" for r in boundary), provider_requests=len(requests), provider_finishes=len(finishes), usage=[r.get("usage") for r in finishes], tool_calls=[e.get("part", {}).get("tool") for e in events if e.get("type") == "tool_use"], selection=[r for r in wire if r["type"] == "selection"], http_errors=[r for r in wire if r["type"] == "transport_error" or (r["type"] == "response" and r.get("status", 0) >= 400)])
    summary['http_errors'].extend(provider_stream_errors(evidence))
    summary['http_errors'].extend(cli_provider_errors(events))
    summary["model_verified"] = bool(requests) and all(r["request"].get("model") == model_id for r in requests)
    summary["usage_complete"] = bool(requests) and len(requests) == len(finishes) and all(r.get("usage") is not None for r in finishes)
    # Preserve raw components; these relations must hold before normalization.
    usages = summary["usage"]
    valid = bool(usages) and all(u and u.get("total_tokens") == u.get("input_tokens", 0) + u.get("output_tokens", 0) and 0 <= u.get("input_tokens_details", {}).get("cached_tokens", 0) <= u.get("input_tokens", 0) and 0 <= u.get("output_tokens_details", {}).get("reasoning_tokens", 0) <= u.get("output_tokens", 0) for u in usages)
    summary["usage_relations_valid"] = valid
    first_body=requests[0]['request'] if requests else {}
    if 'messages' in first_body:
        first_user=next((m for m in first_body['messages'] if m.get('role')=='user'),{})
        content=first_user.get('content','')
        wire_prompt=content if isinstance(content,str) else ''.join(p.get('text','') for p in content if p.get('type')=='text')
    else:
        first_user = next((i for i in first_body.get("input", []) if i.get("type") == "message" and i.get("role") == "user"), {})
        wire_prompt = "".join(p.get("text", "") for p in first_user.get("content", []) if p.get("type") == "input_text")
    summary["wire_prompt_exact"] = wire_prompt == prompt
    selection = next((r for r in wire if r["type"] == "selection"), None)
    payloads_valid = True
    for request in requests:
        expected = json.loads((evidence / f"request-original-{request['requestID']:03}.json").read_text())
        if arm == "augment" and selection and request["requestID"] >= selection["requestID"]:
            rewrite_attachment(expected,selection['call_id'],selection['original'],selection['selection']['attachment'])
        payloads_valid = payloads_valid and expected == request["request"]
    summary["payload_changes_exact"] = payloads_valid
    if valid:
        summary["tokens"] = {key: sum(u.get(key, 0) for u in usages) for key in ("input_tokens", "output_tokens", "total_tokens")}
        summary["tokens"]["cached_input_tokens"] = sum(u.get("input_tokens_details", {}).get("cached_tokens", 0) for u in usages)
        summary["tokens"]["uncached_input_tokens"] = summary["tokens"]["input_tokens"] - summary["tokens"]["cached_input_tokens"]
        summary["tokens"]["reasoning_tokens_included_in_output"] = sum(u.get("output_tokens_details", {}).get("reasoning_tokens", 0) for u in usages)
    summary["integrity_pass"] = bool(summary.get("export_prompt_exact") and summary.get("export_session_exact") and summary["wire_prompt_exact"] and payloads_valid and summary["model_verified"] and summary["plugin_loaded"] and summary["usage_complete"] and valid and not summary["http_errors"])
    summary["core_integrity_pass"] = bool(summary.get("export_prompt_exact") and summary.get("export_session_exact") and summary["wire_prompt_exact"] and payloads_valid and summary["model_verified"] and summary["plugin_loaded"] and valid and not summary["http_errors"])
    if not summary["usage_complete"] and summary.get("tokens"):
        summary["tokens_observed_partial"] = summary.pop("tokens")
    write_json(evidence / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--arm", choices=["control", "augment"], default="control")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    print(json.dumps(run(args.workspace, args.evidence, args.prompt, arm=args.arm, timeout=args.timeout, model=args.model), indent=2))


if __name__ == "__main__":
    main()
