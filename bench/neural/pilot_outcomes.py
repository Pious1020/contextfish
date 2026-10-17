"""Frozen empty/A/B/A+B interventions with a common repeated later policy.

Pairs use observable source/retrieval evidence only. Their heuristic categories
are hypotheses, not measured complementarity/redundancy or causal labels.
Independent graders and reference patches are never passed to a selector.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"bench"))

from bench.opencode_probe import provider_usage, provider_stream_errors, missing_usage_explained
from bench.opencode_probe_proxy import ProbeProxy
from bench.opencode_probe_selector import tool_outputs
from bench.neural.checkpoints import OpenCodeServer, WorkspaceStore, completed_tools, native_generation_audit
from bench.neural.grading import grade
from bench.neural.live_checkpoint import json_write, request_diff, replay_configuration
from bench.neural.repeated import RepeatedIntervention
from bench.neural.pilot_endpoints import boundary_reason
from contextfish.neural.contract import Position, digest
from contextfish.neural.selection import lexical_select

POLICY = {"version":"mechanism-pilot-repeated-lexical-v1", "boundary":"every new completed grep/glob step",
          "later_policy":"fixed deterministic lexical/structural selector", "budget_scope":"active_contextfish",
          "candidate_limit":32, "max_provider_calls":20, "continuation_wall_seconds":180}
SOURCE_FILES = ["bench/neural/pilot_outcomes.py", "bench/neural/repeated.py", "bench/neural/checkpoints.py",
    "bench/neural/pilot_endpoints.py",
    "bench/neural/live_checkpoint.py", "bench/neural/grading.py", "bench/neural/grader_worker.py",
    "bench/neural/opencode_checkpoint_plugin/server.js", "bench/opencode_probe_plugin.mjs",
    "bench/opencode_probe_proxy.py", "bench/opencode_probe.py", "bench/opencode_probe_selector.py", "src/contextfish/neural/candidates.py",
    "src/contextfish/neural/selection.py", "src/contextfish/neural/contract.py", "src/contextfish/indexer.py",
    "src/contextfish/retrieval.py"]
READ_ONLY_SHELL_AUDITS = {
    "0f3bdb8eba2e7cf14be137054b51e3f3b05fe0909e37466d60facf4d9c6e91be":
        "Reviewed before branch outcomes: python3 --version, then imports ast/sys and prints version, parsed constant AST and node line numbers. No file/network writes or processes; PYTHONDONTWRITEBYTECODE=1. This exact command only, not arbitrary Python."
}


def source_hashes():
    return {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCE_FILES}


def expected_first_request(checkpoint, position, selected):
    body=deepcopy(checkpoint["provider_request"])
    searches=[view for view in tool_outputs(body) if view[3] in {"grep","glob"}]
    if not searches:raise ValueError("Frozen checkpoint lacks a search attachment boundary")
    item,key,*_=searches[-1]
    if not isinstance(item.get(key),str):raise ValueError("Frozen search output is not textual")
    item[key]+=position.render(selected)
    return body


def visible_candidate_ids(workspace, request, candidates):
    """Known positive exposures from strict native read outputs in this request.

    This deliberately does not declare global visibility known: shell output,
    snippets and other message formats can contain additional source evidence.
    Compacted-away reads cannot appear because only the actual request is read.
    """
    workspace=Path(workspace).resolve();visible=set()
    for item,key,_,name,args in tool_outputs(request):
        if name!="read" or not isinstance(item.get(key),str):continue
        lines=item[key].splitlines()
        if not lines:continue
        header=re.fullmatch(r"Read file (.+), lines (\d+)-(\d+)",lines[0])
        if not header:continue
        path=Path(header[1]).resolve()
        if not path.is_relative_to(workspace):continue
        try:args=json.loads(args) if isinstance(args,str) else args
        except ValueError:continue
        declared=Path(args.get("path",""))
        declared=(declared if declared.is_absolute() else workspace/declared).resolve()
        if declared!=path:continue
        numbered={}
        for line in lines[1:]:
            m=re.fullmatch(r"(\d+): (.*)",line)
            if m:numbered[int(m[1])]=m[2]
        first,last=map(int,header.group(2,3))
        for source in candidates:
            if source.path!=str(path.relative_to(workspace)) or not first<=source.start_line<=source.end_line<=last:continue
            expected=source.text.splitlines()
            if all(numbered.get(n)==text for n,text in enumerate(expected,source.start_line)):
                visible.add(source.id)
    return sorted(visible)


def choose_pair(position, metadata, category):
    """Deterministic, feasible pair hypotheses; never consult a task outcome."""
    if category not in {"complementary-roles", "duplicate-evidence", "lexical-decoy", "already-visible"}:
        raise ValueError("Unknown prespecified pair hypothesis")
    values = metadata["lexical_values"]
    visible_ids=set(metadata.get("verified_visible_candidate_ids",[]))
    words = [set(re.findall(r"[A-Za-z_]\w{2,}", s.text.lower())) for s in position.candidates]
    pairs = [(i,j) for i,j in itertools.combinations(range(len(position.candidates)),2) if position.feasible((i,j))]
    if not pairs:
        raise ValueError("Checkpoint has no admissible pair; retain it as inapplicable")
    def features(pair):
        i,j=pair;a,b=(position.candidates[k] for k in pair)
        overlap=len(words[i]&words[j])/max(1,len(words[i]|words[j]))
        linked=b.id in a.edges or a.id in b.edges
        roles=(a.kind=="test") != (b.kind=="test")
        visible=bool({a.id,b.id}&visible_ids) or any(e.path==s.path and e.start_line<=s.start_line and e.end_line>=s.end_line
                    for s in (a,b) for e in position.visible)
        relevance=values[a.id]+values[b.id]
        if category=="duplicate-evidence": priority=(overlap,relevance)
        elif category=="complementary-roles": priority=(linked,roles,a.path!=b.path,relevance)
        elif category=="already-visible": priority=(visible,relevance)
        else: priority=(max(values[a.id],values[b.id]),-min(values[a.id],values[b.id]),a.path!=b.path)
        return (*priority,-i,-j)
    pair=max(pairs,key=features)
    i,j=pair
    if values[position.candidates[j].id]>values[position.candidates[i].id]:i,j=j,i
    a,b=position.candidates[i],position.candidates[j]
    diagnostics={"hypothesis":category,"body_identifier_jaccard":len(words[i]&words[j])/max(1,len(words[i]|words[j])),
        "qualified_structural_link":b.id in a.edges or a.id in b.edges,
        "different_test_role":(a.kind=="test") != (b.kind=="test"),
        "verified_currently_visible_sources":sorted({a.id,b.id}&visible_ids),
        "current_visibility":position.visibility,"pair_semantics":"unverified hypothesis; no outcome used"}
    if category=="already-visible" and position.visibility=="unknown" and not diagnostics["verified_currently_visible_sources"]:
        diagnostics["hypothesis_support"]="unavailable: actual current source visibility is unknown"
    return i,j,diagnostics


def freeze(capture, grader, output, *, model, branches, category="complementary-roles", roster_sha256):
    capture,grader,output=map(lambda p:Path(p).resolve(),(capture,grader,output))
    checkpoint=json.loads((capture/"checkpoint.json").read_text())
    if digest({k:v for k,v in checkpoint.items() if k!="checkpoint_sha256"})!=checkpoint["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity mismatch")
    summary=json.loads((capture/"summary.json").read_text())
    if len(summary["forks"])!=2 or any(not all(p[k] for k in ("original_request_equal","tool_calls_preserved","execution_control_absent")) for p in summary["forks"]):
        raise ValueError("Original request and tool parity required before pair freezing")
    runtime=json.loads((capture/"runtime-snapshot/manifest.json").read_text())
    if runtime["checkpoint_sha256"]!=checkpoint["checkpoint_sha256"]:
        raise ValueError("Runtime and observable checkpoint differ")
    if model.get("kind")!="contextfish.neural-bundle.v1" or not 4_000_000<=model.get("parameters",0)<=6_000_000 or not model.get("model_sha256") or not model.get("training_target"):
        raise ValueError("Exact full neural model kind/count/hash/training target required in pilot reports")
    tools=completed_tools(checkpoint["session_export"]["messages"])
    shell_audits=[]
    for tool in tools:
        if tool["name"] in {"read","grep","glob"}:continue
        command=tool["state"].get("input",{}).get("command","")
        command_hash=sha256(command.encode()).hexdigest()
        if tool["name"]!="shell" or command_hash not in READ_ONLY_SHELL_AUDITS:
            raise ValueError("Initial pilot requires native reads/searches or an individually audited pure shell observation; other effects need a separate checkpoint audit")
        shell_audits.append({"command_sha256":command_hash,"review":READ_ONLY_SHELL_AUDITS[command_hash]})
    if len(branches)!=8 or sorted((b["arm"],b["continuation"]) for b in branches)!=sorted(itertools.product(("empty","A","B","A+B"),(1,2))):
        raise ValueError("Two continuations of each of four arms required")
    spec=json.loads(grader.read_text())
    if spec["task_id"]!=checkpoint["metadata"]["task"]["id"]:
        raise ValueError("Independent grader belongs to another task")
    workspace=WorkspaceStore(capture/"workspace-objects").restore(checkpoint["workspace_snapshot_sha256"])
    collected={}
    def observe(position,metadata):
        collected.update(position=position,metadata=metadata)
        return {"selected":[],"policy":"offline pair freezing; no provider dispatch"}
    repeated=RepeatedIntervention(workspace,checkpoint["metadata"]["task"]["task"],selector=observe,
                                  candidate_limit=32,policy=POLICY)
    repeated.apply(deepcopy(checkpoint["provider_request"]))
    position,metadata=collected["position"],collected["metadata"]
    metadata["verified_visible_candidate_ids"]=visible_candidate_ids(workspace,checkpoint["provider_request"],position.candidates)
    a,b,diagnostics=choose_pair(position,metadata,category)
    output.mkdir(parents=True,exist_ok=False)
    for name in SOURCE_FILES:
        target=output/"implementation"/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    json_write(output/"position.json",position.to_dict())
    arms={"empty":[],"A":[a],"B":[b],"A+B":sorted((a,b))}
    for arm,ids in arms.items():
        (output/(arm+".pack.txt")).write_text(position.render(ids))
    plan={"schema":"contextfish.mechanism-pilot-checkpoint.v1","task_id":spec["task_id"],
        "capture":str(capture),"checkpoint_sha256":checkpoint["checkpoint_sha256"],
        "runtime_archive_sha256":runtime["archive_sha256"],"grader":str(grader),"grader_sha256":spec["grader_sha256"],
        "position_sha256":position.identity,"position_file_sha256":sha256((output/"position.json").read_bytes()).hexdigest(),
        "prefix_shell_audits":shell_audits,
        "arms":arms,"rendered_tokens":{arm:position.tokens(ids) for arm,ids in arms.items()},"pair_diagnostics":diagnostics,
        "policy":POLICY,"model":model,"engine_revision":json.loads((ROOT/"engines/contextfish-stockfish/PROVENANCE.json").read_text())["revision"],
        "model_use":"recorded source-pretrained model; pilot pairs/later policy deterministic, utility heads not deployed",
        "roster_sha256":roster_sha256,"branches_in_execution_order":branches,"source_files":source_hashes(),
        "marginal_assignment_probability":0.25,"assignment":"complete randomized blocks, order frozen before outcomes",
        "candidate_recall":"not measured; all applicable/inapplicable prefixes retained separately"}
    plan["plan_sha256"]=digest(plan)
    json_write(output/"plan.json",plan)
    return plan


def read_plan(path):
    path=Path(path).resolve();plan=json.loads(path.read_text())
    if digest({k:v for k,v in plan.items() if k!="plan_sha256"})!=plan["plan_sha256"]:
        raise ValueError("Frozen intervention plan changed")
    if plan["source_files"]!=source_hashes():
        raise ValueError("Frozen benchmark implementation changed; do not continue a mixed policy")
    if sha256((path.parent/"position.json").read_bytes()).hexdigest()!=plan["position_file_sha256"]:
        raise ValueError("Frozen position changed")
    return path,plan


def run_branch(plan_path, branch_index, output):
    total_started,cpu_started=time.monotonic(),time.process_time()
    plan_path,plan=read_plan(plan_path)
    if not 0<=branch_index<8:raise ValueError("Branch index outside frozen complete block")
    branch=plan["branches_in_execution_order"][branch_index]
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);output.chmod(0o700)
    capture=Path(plan["capture"]);checkpoint=json.loads((capture/"checkpoint.json").read_text())
    if checkpoint["checkpoint_sha256"]!=plan["checkpoint_sha256"] or digest({k:v for k,v in checkpoint.items() if k!="checkpoint_sha256"})!=plan["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint changed")
    runtime=json.loads((capture/"runtime-snapshot/manifest.json").read_text())
    if runtime["archive_sha256"]!=plan["runtime_archive_sha256"]:raise ValueError("Frozen runtime changed")
    spec=json.loads(Path(plan["grader"]).read_text())
    if spec["grader_sha256"]!=plan["grader_sha256"]:raise ValueError("Frozen grader changed")
    store=WorkspaceStore(capture/"workspace-objects");workspace=store.restore(checkpoint["workspace_snapshot_sha256"])
    setup_seconds=time.monotonic()-total_started
    task=checkpoint["metadata"]["task"];control=f"[CONTEXTFISH INTERNAL RESUME {uuid.uuid4()}]"
    audit={};errors=[];child_id=None;choices=0;policy_stop=None
    def selector(position,metadata):
        nonlocal choices
        choices+=1
        if choices==1:
            if position.identity!=plan["position_sha256"]:raise ValueError("Initial observable source/action state changed")
            return {"selected":plan["arms"][branch["arm"]],"policy":"randomized frozen first context payload",
                    "admission":"prespecified admissible experiment; not a calibrated model recommendation"}
        return lexical_select(position,metadata)
    repeated=RepeatedIntervention(workspace,task["task"],selector=selector,candidate_limit=32,evidence=output/"decisions",policy=POLICY)
    def boundary(request_id,body,session):
        nonlocal policy_stop
        reason=boundary_reason(request_id,session,child_id,POLICY["max_provider_calls"])
        if reason=="unexpected session":
            errors.append(reason);return True
        if reason=="provider-call limit":
            policy_stop={"reason":reason,"request_id_held":request_id,"dispatched_to_provider":False}
            proxy.log({"type":"policy_limit",**policy_stop});return True
        if request_id==1:
            differences=request_diff(checkpoint["provider_request"],body)
            json_write(output/"first-native-request-differences.json",differences)
            audit.update(original_request_equal=not differences,execution_control_absent=control not in json.dumps(body))
            if differences or not audit["execution_control_absent"]:
                errors.append("first request changed before treatment");return True
        return False
    proxy=ProbeProxy(output,workspace,"augment",task["task"],boundary=boundary,
        cache_key=lambda _:checkpoint["provider_request"].get("prompt_cache_key"),intervention=repeated)
    status="censored: continuation wall deadline";native_before=None;native_after=None
    run_started=time.monotonic()
    with proxy as url:
        configuration=replay_configuration(capture,workspace,output,url,[control])
        with OpenCodeServer(output/"server",workspace,restore_from=capture/"runtime-snapshot",
                environment=checkpoint["metadata"].get("environment_overrides",{}),configuration=configuration) as server:
            if server.version!=runtime["opencode_version"]:raise ValueError("Frozen OpenCode version changed")
            child=server.fork(runtime["session_id"]);child_id=child["id"];native_before=server.export(child_id)
            audit["completed_tool_calls_preserved"]=completed_tools(native_before["messages"])==completed_tools(checkpoint["session_export"]["messages"])
            if not audit["completed_tool_calls_preserved"]:raise ValueError("Completed effects changed on fork")
            server.wake_via_control_input(child_id,control)
            try:
                while time.monotonic()-run_started<POLICY["continuation_wall_seconds"]:
                    if errors or proxy.availability_stop.is_set():status="censored: transport/provider stop";break
                    if policy_stop is not None:status="policy provider-call limit";break
                    info=server.request("GET",f"/api/session/{child_id}")
                    if info.get("time",{}).get("idle"):
                        status="agent "+info.get("outcome","idle");break
                    for item in server.request("GET",f"/api/session/{child_id}/permission"):
                        action=item["action"];decision="reject" if action in {"external_directory","webfetch","websearch","task"} else "once"
                        server.request("POST",f"/api/session/{child_id}/permission/{item['id']}/reply",{"decision":decision})
                        proxy.log({"type":"harness_permission","action":action,"decision":decision})
                    time.sleep(.1)
            finally:
                server.request("POST",f"/api/session/{child_id}/interrupt",{});proxy.cancel()
                native_after=server.export(child_id);json_write(output/"session-final.json",native_after)
    branch_seconds=time.monotonic()-run_started
    usage=provider_usage(output)
    wire=[json.loads(line) for line in (output/"wire.jsonl").read_text().splitlines()] if (output/"wire.jsonl").exists() else []
    requests=[r for r in wire if r["type"]=="request"]
    if requests:
        changed=request_diff(checkpoint["provider_request"],requests[0]["request"])
        frozen=Position.from_dict(json.loads((plan_path.parent/"position.json").read_text()))
        # The first exact treatment is also saved by the shared repeated adapter.
        recorded=(output/"decisions/pack-001.txt").read_text()
        audit["frozen_pack_equal"]=recorded==frozen.render(plan["arms"][branch["arm"]])
        expected=expected_first_request(checkpoint,frozen,plan["arms"][branch["arm"]])
        treatment_diff=request_diff(expected,requests[0]["request"])
        json_write(output/"first-treatment-expected-differences.json",treatment_diff)
        audit["only_context_payload_changed"]=not treatment_diff
        json_write(output/"first-treatment-differences.json",changed)
    native_added=[m for m in native_after["messages"] if m["id"] not in {x["id"] for x in native_before["messages"]} and m.get("tokens")]
    audit["native_provider_records_equal_wire_usage"]=len(native_added)==len(usage)==len(requests)
    audit["one_first_action_applied"]=choices>=1
    grading_started=time.monotonic();graded=grade(plan["grader"],workspace,output/"independent-grade")
    report={"schema":"contextfish.mechanism-pilot-continuation.v1","task_id":task["id"],"plan_sha256":plan["plan_sha256"],
        "checkpoint_sha256":plan["checkpoint_sha256"],"arm":branch["arm"],"continuation":branch["continuation"],
        "branch_execution_index":branch_index,"marginal_assignment_probability":.25,
        "conditional_assignment_probability":sum(b["arm"]==branch["arm"] for b in plan["branches_in_execution_order"][branch_index:])/(8-branch_index),
        "model":plan["model"],"engine_revision":plan["engine_revision"],"policy":POLICY,"status":status,"errors":errors,
        "policy_stop":policy_stop,"agent_completed":status.startswith("agent "),
        "payload_audit":audit,"provider_calls":len(requests),"usage":usage,"usage_complete":len(usage)==len(requests),
        "provider_errors":provider_stream_errors(output),"missing_usage_audit":missing_usage_explained(output,usage),
        "prefix_usage":provider_usage(capture),"prefix_seconds":json.loads((capture/"summary.json").read_text()).get("total_prefix_seconds"),
        "branch_setup_seconds":setup_seconds,"branch_execution_seconds":branch_seconds,"grading_seconds":time.monotonic()-grading_started,
        "total_branch_seconds_including_setup_and_grade":time.monotonic()-total_started,"harness_cpu_seconds":time.process_time()-cpu_started,
        "cpu_observability":"parent harness only; subprocess/tool CPU not included", "repeated_decisions":repeated.decisions,
        "independent_grade":graded,"final_workspace_snapshot_sha256":store.capture(workspace),
        "censored":status.startswith("censored"),
        "training_admissible":not status.startswith("censored") and all(audit.values()) and not errors and len(usage)==len(requests) and graded["valid_results"],
        "pilot_purpose":"mechanism/outcome data only; no neural benefit or efficiency claim"}
    json_write(output/"summary.json",report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--branch-index",type=int,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();report=run_branch(args.plan,args.branch_index,args.output)
    print(json.dumps({k:report[k] for k in ("task_id","arm","status","provider_calls","usage_complete","payload_audit","training_admissible")}))
