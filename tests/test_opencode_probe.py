"""Probe contract checks: stale evidence, scope, persistence, and usage."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from opencode_probe import provider_usage, provider_stream_errors, missing_usage_explained, cli_provider_errors
from opencode_probe_selector import Intervention, select, tokens
from opencode_probe_proxy import ProbeProxy, stream_errors
from run_post_search_study import provider_healthy
from audit_post_search_study import cancelled_tools_reconcile, terminal_tool_call_ids, aborted_chat_placeholder_ids


def test_cli_provider_rendering_failure_is_accounted_before_proxy_request():
    events = [{'type': 'error', 'error': {'type': 'provider.invalid-request', 'status': 400,
                                         'message': 'prompt_rendering_failed'}}]
    assert cli_provider_errors(events) == [{'type': 'cli_provider_error', 'status': 400,
                                            'error_type': 'provider.invalid-request', 'requestID': None}]
    assert not cli_provider_errors([{'type': 'error', 'error': {'type': 'harness.invalid-state', 'status': 500}}])
    assert not cli_provider_errors([{'type': 'error', 'error': {'type': 'provider.error', 'status': True}}])


def test_only_final_provider_requested_aborted_tools_explain_timeout_mismatch():
    done = {"id": "done"}
    aborted = {"id": "pending", "executed": False, "state": {"status": "error", "error": {"type": "aborted"}}}
    assert cancelled_tools_reconcile(["done"], [done, aborted], {"pending"}, True)
    assert not cancelled_tools_reconcile(["done"], [done, aborted], set(), True)
    assert not cancelled_tools_reconcile(["done"], [done, aborted], {"pending"}, False)
    assert not cancelled_tools_reconcile(["done", "lost"], [done, aborted], {"pending"}, True)
    changed = copy.deepcopy(aborted)
    changed["state"]["error"]["type"] = "other"
    assert not cancelled_tools_reconcile(["done"], [done, changed], {"pending"}, True)


def test_chat_cancelled_tool_requires_a_finished_tool_call_turn():
    chunks=[{'choices':[{'index':0,'delta':{'tool_calls':[{'index':0,'id':'call_pending'}]}}]},
            {'choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]}]
    encode=lambda values:''.join('data: '+json.dumps(v)+'\n\n' for v in values)
    assert terminal_tool_call_ids(encode(chunks))=={'call_pending'}
    assert not terminal_tool_call_ids(encode(chunks[:1]))
    chunks[-1]['choices'][0]['finish_reason']='stop'
    assert not terminal_tool_call_ids(encode(chunks))


def test_terminal_response_tools_keep_exact_ids():
    raw='data: '+json.dumps({'type':'response.completed','response':{'output':[
        {'type':'function_call','call_id':'response_tool'},{'type':'message','content':[]}]}})+'\n\n'
    assert terminal_tool_call_ids(raw)=={'response_tool'}


def test_partial_chat_placeholder_requires_matching_name_no_inputs_and_no_execution():
    raw='data: '+json.dumps({'choices':[{'index':0,'delta':{'tool_calls':[
        {'index':0,'id':'partial','function':{'name':'read','arguments':'{"path": "/tmp'}}]}}]})+'\n\n'
    part={'id':'partial','name':'read','executed':False,'state':{
        'input':{},'status':'error','error':{'type':'aborted'}},'time':{'created':1,'completed':2}}
    assert aborted_chat_placeholder_ids(raw,[part])=={'partial'}
    for key,value in [('name','shell'),('executed',True),('time',{'ran':1})]:
        changed=copy.deepcopy(part);changed[key]=value
        assert not aborted_chat_placeholder_ids(raw,[changed])
    changed=copy.deepcopy(part);changed['state']['input']={'path':'/tmp'}
    assert not aborted_chat_placeholder_ids(raw,[changed])


@pytest.fixture
def repository(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/calc.py").write_text("def divide(a, b):\n    return a / b\n\ndef unrelated():\n    return 3\n")
    return tmp_path


def request(root):
    return {"input": [
        {"type": "function_call", "name": "grep", "call_id": "search-1", "arguments": json.dumps({"pattern": "divide"})},
        {"type": "function_call_output", "call_id": "search-1", "output": f"Found 1 matches\n{root}/src/calc.py:\n  Line 1: def divide(a, b):\n"},
    ]}


def test_preserves_control_and_changes_only_tool_output(repository):
    original = request(repository)
    control = copy.deepcopy(original)
    assert Intervention(repository, "division", "control").apply(control)["selection"]["selected"]
    assert control == original
    augmented = copy.deepcopy(original)
    decision = Intervention(repository, "division", "augment").apply(augmented)
    assert decision["delivered"]
    assert augmented["input"][0] == original["input"][0]
    assert augmented["input"][1]["output"].startswith(original["input"][1]["output"])
    assert "return a / b" in augmented["input"][1]["output"]


def test_persists_once_without_selecting_future_evidence(repository):
    state = Intervention(repository, "division", "augment")
    first = request(repository)
    state.apply(first)
    (repository / "src/calc.py").write_text("def divide(a, b):\n    return 999\n")
    next_request = request(repository)
    state.apply(next_request)
    assert next_request == first
    state.apply(next_request)
    assert next_request == first
    next_request["input"][1]["output"] = "changed result"
    with pytest.raises(ValueError, match="stale"):
        state.apply(next_request)


def test_rejects_outside_paths_and_symlinks(repository, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "bad.py"
    outside.write_text("def divide(a, b):\n    return 99\n")
    (repository / "link.py").symlink_to(outside)
    (repository / "linked").symlink_to(outside.parent, target_is_directory=True)
    for path in (outside, repository / "link.py", repository / "linked/bad.py"):
        assert not select(repository, "divide", "divide", str(path))["selected"]


def test_budget_includes_framing_and_rejects_already_visible(repository):
    output = f"{repository}/src/calc.py:\n Line 1: def divide(a, b):"
    result = select(repository, "divide", "divide", output)
    assert result["tokens"] == tokens(result["attachment"])
    assert result["tokens"] <= 1500
    assert not select(repository, "divide", "divide", output, budget=1)["selected"]
    assert not select(repository, "divide", "divide", output, previous_outputs=["1: def divide(a, b):\n2:     return a / b"])["selected"]


def test_usage_is_terminal_only_and_preserves_nested_components(tmp_path):
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "input_tokens_details": {"cached_tokens": 7}, "output_tokens_details": {"reasoning_tokens": 2}}
    events = [{"type": "response.created", "response": {"usage": None}}, {"type": "response.completed", "response": {"usage": usage}}]
    (tmp_path / "response-001.txt").write_text("\n\n".join("data: " + json.dumps(e) for e in events))
    assert [r["usage"] for r in provider_usage(tmp_path)] == [usage]


def test_chat_tool_output_changes_only_content_and_persists(repository):
    body = {"messages": [
        {"role": "assistant", "tool_calls": [{"id": "search-1", "type": "function", "function": {"name": "grep", "arguments": '{"pattern":"divide"}'}}]},
        {"role": "tool", "tool_call_id": "search-1", "content": request(repository)["input"][1]["output"]},
    ]}
    original = copy.deepcopy(body)
    state = Intervention(repository, "divide", "augment")
    decision = state.apply(body)
    assert decision["delivered"]
    assert body["messages"][0] == original["messages"][0]
    assert body["messages"][1]["content"] == original["messages"][1]["content"] + decision["selection"]["attachment"]
    repeated = copy.deepcopy(original)
    assert state.apply(repeated) is None
    assert repeated == body
    state.apply(repeated)
    assert repeated == body


def test_chat_usage_keeps_final_chunk_and_marks_unknown_cache(tmp_path):
    chunks = [
        {"choices": [{"delta": {"content": "done"}}]},
        {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
    ]
    path = tmp_path / "response-001.txt"
    path.write_text("\n\n".join("data: " + json.dumps(c) for c in chunks) + "\n\ndata: [DONE]\n")
    usage, = provider_usage(tmp_path)
    assert usage["usage"]["total_tokens"] == 15
    assert not usage["cache_details_reported"]
    assert not usage["reasoning_details_reported"]
    chunks[-1]["usage"].update(prompt_tokens_details={"cached_tokens": 7}, completion_tokens_details={"reasoning_tokens": 2})
    path.write_text("\n".join("data: " + json.dumps(c) for c in chunks))
    usage, = provider_usage(tmp_path)
    assert usage["cache_details_reported"] and usage["reasoning_details_reported"]
    assert usage["usage"]["input_tokens_details"]["cached_tokens"] == 7
    assert usage["usage"]["output_tokens_details"]["reasoning_tokens"] == 2


def test_queue_stops_unrecovered_or_repeated_failures(tmp_path):
    timeout = {"type": "transport_error", "error": "The read operation timed out", "requestID": 1}
    (tmp_path / "wire.jsonl").write_text(json.dumps({"type": "response_end", "requestID": 2}) + "\n")
    assert provider_healthy({"http_errors": [timeout]}, tmp_path)
    assert not provider_healthy({"http_errors": [timeout, timeout]}, tmp_path)
    assert not provider_healthy({"http_errors": [{"type": "response", "status": 429}]}, tmp_path)
    (tmp_path / "wire.jsonl").write_text("")
    assert not provider_healthy({"http_errors": [timeout]}, tmp_path)


@pytest.mark.parametrize("arm", ["control", "augment"])
def test_wire_transport_preserves_response_and_auth_without_logging_secret(repository, tmp_path_factory, monkeypatch, arm):
    import http.client
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    evidence = tmp_path_factory.mktemp("wire")
    sent = []
    response_body = b'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}}\n\n'

    class Response:
        status = 200
        pending = response_body

        def getheaders(self):
            return [("Content-Type", "text/event-stream")]

        def read1(self, size):
            value, self.pending = self.pending, b""
            return value

    class Connection:
        def __init__(self, host, timeout):
            assert host == "opencode.ai"

        def request(self, method, path, body, headers):
            sent.append((path, body, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    payload = {"model": "muse-spark-1.3-contributor-free", **request(repository)}
    raw = json.dumps(payload).encode()
    with ProbeProxy(evidence, repository, arm, "divide") as address:
        req = urllib.request.Request(address + "/responses", data=raw, headers={"Authorization": "Bearer unit-test-secret", "Content-Type": "application/json"})
        with opener.open(req, timeout=5) as response:
            assert response.read() == response_body
    assert sent[0][0] == "/inference/v1/responses"
    assert sent[0][2]["Authorization"] == "Bearer unit-test-secret"
    if arm == "control":
        assert sent[0][1] == raw
    else:
        modified = json.loads(sent[0][1])
        assert modified["input"][1]["output"].startswith(payload["input"][1]["output"])
        modified["input"][1]["output"] = payload["input"][1]["output"]
        assert modified == payload
    assert all("unit-test-secret" not in path.read_text() for path in evidence.iterdir())


@pytest.mark.parametrize('cancelled', [False, True])
def test_received_stream_survives_interruption_without_false_provider_blame(repository, tmp_path, monkeypatch, cancelled):
    import http.client
    import urllib.request
    evidence = tmp_path / 'partial-evidence'
    evidence.mkdir()
    probe = ProbeProxy(evidence, repository, 'control', 'divide')
    partial = b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'

    class Response:
        status = 200
        reads = 0

        def getheaders(self):
            return [('Content-Type', 'text/event-stream')]

        def read1(self, size):
            self.reads += 1
            if self.reads == 1:
                return partial
            if cancelled:
                probe.cancel()
            raise ConnectionResetError('interrupted stream')

    class Connection:
        def __init__(self, *a, **k): pass
        def request(self, *a, **k): pass
        def getresponse(self): return Response()
        def close(self): pass

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    monkeypatch.setattr(http.client, 'HTTPSConnection', Connection)
    with probe as address:
        payload = {'model': 'muse-spark-1.3-contributor-free', **request(repository)}
        req = urllib.request.Request(address+'/responses', data=json.dumps(payload).encode())
        with opener.open(req, timeout=5) as response:
            assert response.read() == partial
    events = [json.loads(line) for line in (evidence/'wire.jsonl').read_text().splitlines()]
    assert events[-1]['type'] == ('cancelled_transport' if cancelled else 'transport_error')
    assert (evidence/'response-001.txt').read_bytes() == partial
    assert not any(e['type']=='response_end' for e in events)


def test_error_inside_http_200_is_not_silent_missing_usage(tmp_path):
    error=b'data: {"error":{"type":"server_error","message":"Streaming response failed: [503] temporarily overloaded"}}\n\n'
    assert stream_errors(error)==[{'type':'provider_stream_error','status':503,'error_type':'server_error'}]
    assert not stream_errors(b'data: {"choices":[{"delta":{"content":"error: [503]"}}]}\n\n')
    (tmp_path/'response-002.txt').write_bytes(error)
    (tmp_path/'wire.jsonl').write_text('\n'.join(json.dumps({'type':'request','requestID':i}) for i in (1,2)))
    usage=[{'file':'response-001.txt'}]
    assert missing_usage_explained(tmp_path,usage)
    assert provider_stream_errors(tmp_path)[0]['requestID']==2
    # An additional unexplained request must still invalidate accounting.
    with (tmp_path/'wire.jsonl').open('a') as f:f.write('\n'+json.dumps({'type':'request','requestID':3}))
    assert not missing_usage_explained(tmp_path,usage)


def test_failed_response_without_usage_remains_unaccounted(tmp_path):
    (tmp_path/'response-001.txt').write_text('data: '+json.dumps({'type':'response.completed','response':{'usage':{'input_tokens':10,'output_tokens':5,'total_tokens':15}}})+'\n')
    (tmp_path/'response-002.txt').write_text('data: '+json.dumps({'type':'response.failed','response':{'usage':None,'error':{'type':'server_error','message':'[503] overloaded'}}})+'\n')
    (tmp_path/'wire.jsonl').write_text('\n'.join(json.dumps({'type':'request','requestID':i}) for i in (1,2)))
    usage=provider_usage(tmp_path)
    assert len(usage)==1 and usage[0]['usage']['total_tokens']==15
    assert missing_usage_explained(tmp_path,usage)


@pytest.mark.parametrize('explicit_error,bad_prompt,expected', [
    (True,False,'provider_unavailable'), (False,False,'audit_failure'), (True,True,'audit_failure')])
def test_explained_provider_loss_never_hides_payload_integrity(tmp_path,explicit_error,bad_prompt,expected):
    from hashlib import sha256
    from audit_post_search_study import audit_attempt
    body={'messages':[{'role':'user','content':'task'}]}
    raw=json.dumps(body).encode()
    wire=[]
    for i in (1,2):
        (tmp_path/f'request-original-{i:03}.json').write_bytes(raw)
        wire.append({'type':'request','requestID':i,'original_sha256':sha256(raw).hexdigest(),'request':body})
    (tmp_path/'wire.jsonl').write_text('\n'.join(map(json.dumps,wire)))
    (tmp_path/'agent.jsonl').write_text('')
    (tmp_path/'request.json').write_text(json.dumps({'prompt':'task','arm':'control'}))
    tokens={'input':10,'output':5,'reasoning':0,'cache':{'read':0,'write':0}}
    (tmp_path/'session-export.json').write_text(json.dumps({'info':{'id':'s','tokens':tokens},'messages':[{'text':'wrong' if bad_prompt else 'task'}]}))
    (tmp_path/'summary.json').write_text(json.dumps({'sessions':['s'],'provider_requests':2,'timed_out':False,'tokens_observed_partial':{'uncached_input_tokens':10,'output_tokens':5,'reasoning_tokens_included_in_output':0,'cached_input_tokens':0}}))
    (tmp_path/'response-001.txt').write_text('data: '+json.dumps({'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15}})+'\n')
    if explicit_error:
        (tmp_path/'response-002.txt').write_text('data: {"error":{"type":"server_error","message":"[503] overloaded"}}\n')
    report=audit_attempt(tmp_path)
    assert report['status']==expected
    assert not report['pass']
    assert report['unreported_provider_billing']=='unknown'


def test_proxy_stops_forwarding_after_two_hidden_upstream_errors(repository,tmp_path,monkeypatch):
    import http.client
    import urllib.request
    import urllib.error
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    evidence=tmp_path/'error-evidence';evidence.mkdir()
    error=b'data: {"error":{"type":"server_error","message":"[503] overloaded"}}\n\n'
    calls=[]
    class Response:
        status=200
        def __init__(self):self.pending=error
        def getheaders(self):return [('Content-Type','text/event-stream')]
        def read1(self,n):value,self.pending=self.pending,b'';return value
    class Connection:
        def __init__(self,*a,**k):pass
        def request(self,*a,**k):calls.append(True)
        def getresponse(self):return Response()
        def close(self):pass
    monkeypatch.setattr(http.client,'HTTPSConnection',Connection)
    probe=ProbeProxy(evidence,repository,'control','divide')
    with probe as address:
        for _ in range(2):
            req=urllib.request.Request(address+'/responses',data=json.dumps({'model':'muse-spark-1.3-contributor-free',**request(repository)}).encode())
            with opener.open(req,timeout=5) as response:assert response.read()==error
        assert probe.availability_stop.wait(2)
        with pytest.raises(urllib.error.HTTPError) as failure:
            opener.open(req,timeout=5)
        assert failure.value.code==503
    assert len(calls)==2
    assert len(provider_stream_errors(evidence))==2


def test_runner_interrupts_retrying_agent_after_hidden_provider_failures(repository,tmp_path,monkeypatch):
    import http.client
    import opencode_probe
    fake=tmp_path/'fake-opencode'
    fake.write_text('#!'+sys.executable+'\n'+'''import json,os,time,urllib.request
from pathlib import Path
prompt=input()
cfg=json.loads(Path('.opencode/opencode.json').read_text())
address=cfg['plugins'][0]['options']['proxy']+'/responses'
payload={'model':'muse-spark-1.3-contributor-free','messages':[{'role':'user','content':prompt}]}
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(2):
    with opener.open(urllib.request.Request(address,data=json.dumps(payload).encode())) as r:r.read()
time.sleep(30)
''')
    fake.chmod(0o700)
    error=b'data: {"error":{"type":"server_error","message":"[503] overloaded"}}\n\n'
    class Response:
        status=200
        def __init__(self):self.pending=error
        def getheaders(self):return [('Content-Type','text/event-stream')]
        def read1(self,n):value,self.pending=self.pending,b'';return value
    class Connection:
        def __init__(self,*a,**k):pass
        def request(self,*a,**k):pass
        def getresponse(self):return Response()
        def close(self):pass
    monkeypatch.setattr(http.client,'HTTPSConnection',Connection)
    monkeypatch.setattr(opencode_probe,'OPENCODE',fake)
    result=opencode_probe.run(repository,tmp_path/'watchdog-evidence','task',timeout=5)
    assert result['provider_interrupted']
    assert not result['timed_out']
    assert result['exit_code']!=0
    assert len(result['http_errors'])==2
    assert not result['usage_complete']
