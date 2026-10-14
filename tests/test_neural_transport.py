"""Real loopback checkpoint transport never dispatches held requests upstream."""
import http.client
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from opencode_probe_proxy import ProbeProxy


def test_held_request_preserves_content_and_logs_only_cache_override(tmp_path, monkeypatch):
    seen = []
    def boundary(identifier, body, session):
        seen.append((identifier, body, session))
        return True
    def reject_upstream(*args, **kwargs):
        raise AssertionError("Held checkpoint contacted hosted provider")
    monkeypatch.setattr(http.client, "HTTPSConnection", reject_upstream)
    body = {"model": "muse-spark-1.3-contributor-free", "prompt_cache_key": "native-child",
            "input": [{"type": "message", "role": "user", "content": "original task"}]}
    proxy = ProbeProxy(tmp_path, tmp_path, "control", "task", boundary=boundary,cache_key=lambda _:"prefix-key")
    proxy.boundary_release.set()
    with proxy:
        connection = http.client.HTTPConnection("127.0.0.1", proxy.server.server_port, timeout=5)
        connection.request("POST", "/v1/responses", json.dumps(body),
                           {"Authorization": "private-header-never-log", "x-contextfish-session-id": "public-session"})
        response = connection.getresponse()
        assert response.status == 409
        response.read()
        connection.close()
    assert seen == [(1, {**body, "prompt_cache_key": "prefix-key"}, "public-session")]
    assert json.loads((tmp_path / "request-original-001.json").read_text()) == body
    wire = (tmp_path / "wire.jsonl").read_text()
    assert "private-header-never-log" not in wire
    events = [json.loads(row) for row in wire.splitlines()]
    assert [e["type"] for e in events] == ["transport_metadata_override", "held_request"]
    assert events[-1]["dispatched_to_provider"] is False
