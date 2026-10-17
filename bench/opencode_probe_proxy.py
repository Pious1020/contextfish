"""Loopback-only, fixed-upstream model transport audit. Never log headers."""
from __future__ import annotations

from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
from pathlib import Path
import re
import threading
import time

from opencode_probe_selector import Intervention


def stream_errors(raw):
    """Recognize explicit API errors, including errors inside HTTP-200 SSE."""
    text = raw.decode('utf-8', errors='replace')
    payloads = [line[5:].strip() for line in text.splitlines() if line.startswith('data:')]
    if text.lstrip().startswith('{'):
        payloads.append(text)
    result = []
    for value in payloads:
        try:
            event = json.loads(value)
        except (ValueError, TypeError):
            continue
        if not isinstance(event, dict):
            continue
        error = event.get('error')
        if event.get('type') == 'response.failed':
            error = (event.get('response') or {}).get('error') or error
        if not isinstance(error, dict) or not error:
            continue
        status = error.get('status') or error.get('code')
        try:
            status = int(status)
        except (ValueError, TypeError):
            match = re.search(r'\[([45]\d\d)\]', str(error.get('message', '')))
            status = int(match.group(1)) if match else None
        if status is not None and not 400 <= status <= 599:
            status = None
        result.append({'type': 'provider_stream_error', 'status': status,
                       'error_type': str(error.get('type', 'unknown'))[:80]})
    return result


class ProbeProxy:
    def __init__(self, evidence, workspace, arm, task, selector=None, model='muse-spark-1.3-contributor-free', boundary=None, cache_key=None, intervention=None):
        self.evidence = Path(evidence)
        self.workspace = Path(workspace)
        self.arm = arm
        self.task = task
        self.lock = threading.Lock()
        self.counter = 0
        self.cancelled = threading.Event()
        self.availability_stop = threading.Event()
        self.consecutive_provider_failures = 0
        self.intervention = intervention or Intervention(workspace, task, arm, selector=selector)
        self.custom_intervention = intervention is not None
        self.boundary = boundary
        self.cache_key = cache_key
        self.boundary_release = threading.Event()
        probe = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path not in ("/v1/responses", "/v1/chat/completions"):
                    self.send_error(403)
                    return
                if probe.availability_stop.is_set():
                    self.send_error(503, 'Local probe stopped after repeated upstream errors')
                    return
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 32 * 1024 * 1024:
                    self.send_error(413)
                    return
                raw = self.rfile.read(size)
                body = json.loads(raw)
                if body.get("model") != model:
                    self.send_error(403)
                    return
                with probe.lock:
                    probe.counter += 1
                    request_id = probe.counter
                original_hash = sha256(raw).hexdigest()
                (probe.evidence / f"request-original-{request_id:03}.json").write_bytes(raw)
                session_id = self.headers.get("x-contextfish-session-id")
                if probe.cache_key is not None and "prompt_cache_key" in body:
                    key = probe.cache_key(session_id)
                    if key is not None and key != body["prompt_cache_key"]:
                        probe.log({"type": "transport_metadata_override", "requestID": request_id,
                                   "field": "prompt_cache_key", "before": body["prompt_cache_key"], "after": key})
                        body["prompt_cache_key"] = key
                        raw = json.dumps(body, separators=(",", ":")).encode()
                # Native checkpoint hooks supply only this public session ID.
                # No authentication header is passed to a callback or logged.
                if probe.boundary is not None and probe.boundary(request_id, body, session_id):
                    probe.log({"type": "held_request", "requestID": request_id, "path": self.path,
                               "original_sha256": original_hash, "sha256": sha256(raw).hexdigest(),
                               "request": body, "dispatched_to_provider": False})
                    probe.boundary_release.wait(timeout=300)
                    try:
                        self.send_error(409, "Local checkpoint boundary; no inference dispatched")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    self.close_connection = True
                    return
                selection = probe.intervention.apply(body)
                if selection:
                    probe.log({"type": "selection", "requestID": request_id, **selection})
                if probe.custom_intervention or (probe.arm == "augment" and probe.intervention.attachment):
                    raw = json.dumps(body, separators=(",", ":")).encode()
                probe.log({"type": "request", "requestID": request_id, "path": self.path, "original_sha256": original_hash, "sha256": sha256(raw).hexdigest(), "request": body})
                connection = http.client.HTTPSConnection("opencode.ai", timeout=120)
                headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding", "x-contextfish-session-id")}
                headers["Accept-Encoding"] = "identity"
                headers["Content-Length"] = str(len(raw))
                chunks = []
                phase = 'upstream_request'
                status = None
                upstream_transport_failure = False
                try:
                    connection.request("POST", "/inference" + self.path, body=raw, headers=headers)
                    phase = 'upstream_headers'
                    response = connection.getresponse()
                    status = response.status
                    response_record={"type": "response", "requestID": request_id, "status": response.status}
                    # Whitelist this public scheduling hint, never auth headers.
                    retry_after=next((v for k,v in response.getheaders() if k.lower()=='retry-after'),None)
                    if retry_after is not None:
                        response_record['retry_after']=retry_after
                    probe.log(response_record)
                    phase = 'client_headers'
                    self.send_response(response.status)
                    for key, value in response.getheaders():
                        if key.lower() not in ("connection", "transfer-encoding", "content-length", "content-encoding"):
                            self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        phase = 'upstream_read'
                        chunk = response.read1(65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        phase = 'client_write'
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    response_bytes = b"".join(chunks)
                    (probe.evidence / f"response-{request_id:03}.txt").write_bytes(response_bytes)
                    probe.log({"type": "response_end", "requestID": request_id, "bytes": len(response_bytes)})
                except Exception as error:
                    # Killing our CLI at its wall budget resets its socket.
                    # That is censored local execution, not provider downtime.
                    kind = ('cancelled_transport' if probe.cancelled.is_set() else
                            'client_disconnect' if phase.startswith('client_') else 'transport_error')
                    upstream_transport_failure = kind == 'transport_error'
                    probe.log({"type": kind, "requestID": request_id, "phase": phase, "error": str(error)})
                    self.close_connection = True
                finally:
                    # Keep received SSE bytes even when the client disappears;
                    # missing terminal usage remains explicitly incomplete.
                    if chunks:
                        (probe.evidence / f"response-{request_id:03}.txt").write_bytes(b''.join(chunks))
                    errors = stream_errors(b''.join(chunks))
                    for error in errors:
                        probe.log({**error, 'requestID': request_id})
                    failed = upstream_transport_failure or bool(errors) or bool(status and status >= 400)
                    with probe.lock:
                        if failed:
                            probe.consecutive_provider_failures += 1
                        elif not probe.cancelled.is_set():
                            probe.consecutive_provider_failures = 0
                        if probe.consecutive_provider_failures >= 2:
                            probe.availability_stop.set()
                    connection.close()
                    self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def log(self, record):
        with self.lock:
            with (self.evidence / "wire.jsonl").open("a") as stream:
                stream.write(json.dumps({"time": time.time(), **record}) + "\n")

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *args):
        self.boundary_release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def cancel(self):
        self.cancelled.set()
