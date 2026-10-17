"""Run frozen complete pilot blocks, preserving every failure and stopping on health errors."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import threading
import time
import traceback

from bench.neural.checkpoints import native_generation_audit
from bench.neural.live_checkpoint import json_write
from bench.neural.pilot_outcomes import read_plan, run_branch
from bench.opencode_probe import provider_usage, provider_stream_errors
from contextfish.neural.contract import digest


def previous_outcome(branch):
    """Resolve audited immutable references, including earlier campaign resumes."""
    branch=Path(branch).resolve()
    for name in ("reviewed-summary.json","summary.json"):
        path=branch/name
        if path.exists():
            report=json.loads(path.read_text())
            if name=="reviewed-summary.json":
                review=report.get("endpoint_review",{})
                raw=branch/"summary.json"
                if review.get("raw_summary")!=str(raw) or review.get("raw_summary_sha256")!=sha256(raw.read_bytes()).hexdigest():
                    raise ValueError("Endpoint review lost its original immutable outcome")
                for file,expected in review["evidence"].items():
                    if sha256((branch/file).read_bytes()).hexdigest()!=expected:raise ValueError("Endpoint evidence changed")
            return path,report
    reference=branch/"previous-outcome-reference.json"
    if reference.exists():
        value=json.loads(reference.read_text());path=Path(value["summary"])
        if sha256(path.read_bytes()).hexdigest()!=value["sha256"]:raise ValueError("Previous outcome changed")
        return path,json.loads(path.read_text())
    return None


def campaign(collection, output, *, workers=2, resume_from=None):
    if not 1<=workers<=4:raise ValueError("Hosted concurrency must remain bounded by provider/grader health")
    collection=Path(collection).resolve();output=Path(output).resolve()
    resume_from=Path(resume_from).resolve() if resume_from else None
    frozen=json.loads(collection.read_text())
    if digest({k:v for k,v in frozen.items() if k!="collection_sha256"})!=frozen["collection_sha256"]:
        raise ValueError("Frozen collection identity mismatch")
    plans=[(entry,read_plan(entry["plan"])[1]) for entry in frozen["plans"]]
    if any(p["plan_sha256"]!=e["plan_sha256"] for e,p in plans):raise ValueError("Collection/checkpoint plan mismatch")
    output.mkdir(parents=True,exist_ok=True)
    job={"schema":"contextfish.mechanism-pilot-job.v1","collection_sha256":frozen["collection_sha256"],
         "workers":workers,"implementation_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
         "execution":"prespecified branch order within checkpoint; distinct workspaces may run concurrently",
         "retry_policy":"no automatic retries; preserve infrastructure failures and review any additional attempts",
         "resume_from":str(resume_from) if resume_from else None,
         "retention_limit_bytes":6<<30,"planned_continuations":64}
    path=output/"campaign.json"
    if path.exists() and json.loads(path.read_text())!=job:raise ValueError("Campaign identity changed")
    json_write(path,job)
    (output/"campaign-source.py").write_bytes(Path(__file__).read_bytes())
    stop=threading.Event();lock=threading.Lock();started=time.monotonic();progress={}
    def record(task_id, branch_index, report):
        with lock:
            progress[task_id+"/"+str(branch_index)]={"task_id":task_id,"branch_index":branch_index,
                "status":report["status"],"provider_calls":report.get("provider_calls"),
                "training_admissible":report.get("training_admissible",False),
                "grade_success":report.get("independent_grade",{}).get("success"),
                "usage_complete":report.get("usage_complete"),"censored":report.get("censored",False)}
            summary={"collection_sha256":frozen["collection_sha256"],"results":list(progress.values()),
                "attempt_records":len(progress),"training_admissible":sum(r["training_admissible"] for r in progress.values()),
                "independently_solved":sum(r["grade_success"] is True for r in progress.values()),
                "stop_requested":stop.is_set(),"seconds_this_process":time.monotonic()-started}
            json_write(output/"progress.json",summary)
            print(json.dumps(progress[task_id+"/"+str(branch_index)]),flush=True)
    def block(entry,plan):
        task_id=entry["task_id"];results=[]
        for index in range(8):
            branch=output/task_id/f"branch-{index:02d}";summary_path=branch/"summary.json"
            if (branch/"previous-outcome-reference.json").exists():
                _,report=previous_outcome(branch)
                record(task_id,index,report);results.append(report);continue
            if resume_from is not None and not branch.exists():
                existing=previous_outcome(resume_from/task_id/f"branch-{index:02d}")
                if existing:
                    prior,previous=existing
                    compatible=plan.get("compatible_previous_plan_sha256s",[plan.get("compatible_previous_plan_sha256")])
                    if previous["plan_sha256"] not in compatible:
                        raise ValueError("Prior outcome not covered by the explicit runtime amendment")
                    if previous.get("training_admissible"):
                        # Failed coding outcomes are retained exactly like passes.
                        # This only reuses complete audited attempts, never chooses
                        # which arm to repeat using its grade or resource result.
                        branch.mkdir(parents=True,exist_ok=False)
                        json_write(branch/"previous-outcome-reference.json",{"summary":str(prior),
                            "sha256":sha256(prior.read_bytes()).hexdigest(),"plan_sha256":plan["plan_sha256"],
                            "note":"original runtime protocol retained; no causal pooling across clock protocol strata"})
                        record(task_id,index,previous);results.append(previous);continue
                    if not (previous.get("provider_calls")==0 and previous.get("errors")==["first request changed before treatment"]):
                        raise ValueError("Prior nonterminal/failed attempt requires explicit review, not automatic replacement")
                    output.joinpath(task_id).mkdir(parents=True,exist_ok=True)
                    json_write(output/task_id/f"branch-{index:02d}-retry-authorization.json",{
                        "prior":str(prior),"prior_sha256":sha256(prior.read_bytes()).hexdigest(),
                        "reason":"verified midnight date refresh blocked before any provider dispatch; new clock-frozen protocol audited",
                        "arm_unchanged":previous["arm"]==plan["branches_in_execution_order"][index]["arm"],
                        "assignment":"retain original randomized slot; retry assignment conditional on original arm is 1.0"})
            if summary_path.exists():
                report=json.loads(summary_path.read_text())
                if report["plan_sha256"]!=plan["plan_sha256"]:raise ValueError("Existing outcome has another plan identity")
                record(task_id,index,report);results.append(report);continue
            if branch.exists():raise ValueError("Nonterminal branch exists; inspect it before any resume or retry")
            if stop.is_set():break
            with lock:
                retained=sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
                if retained>job["retention_limit_bytes"]:stop.set();break
            try:
                report=run_branch(entry["plan"],index,branch)
            except Exception as error:
                branch.mkdir(parents=True,exist_ok=True)
                report={"schema":"contextfish.mechanism-pilot-infrastructure-failure.v1","task_id":task_id,
                    "plan_sha256":plan["plan_sha256"],"arm":plan["branches_in_execution_order"][index]["arm"],
                    "branch_execution_index":index,"model":plan["model"],"engine_revision":plan["engine_revision"],
                    "status":"infrastructure/audit failure; retained, no automatic replacement",
                    "error":type(error).__name__+": "+str(error),"traceback":traceback.format_exc(),
                    "usage":provider_usage(branch),"provider_errors":provider_stream_errors(branch),
                    "native_generation_audit":native_generation_audit(branch),"training_admissible":False,"censored":True}
                json_write(summary_path,report);stop.set()
            if report.get("provider_errors") or report.get("errors") or not report.get("payload_audit",{}).get("native_provider_records_equal_wire_usage",False):
                stop.set()
            record(task_id,index,report);results.append(report)
        return task_id,len(results)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(block,e,p) for e,p in plans]):
            task_id,count=future.result()
            print(json.dumps({"task_id":task_id,"terminal_records":count,"block_finished":count==8}),flush=True)
    return progress


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--collection",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--resume-from",type=Path)
    args=parser.parse_args();campaign(args.collection,args.output,workers=args.workers,resume_from=args.resume_from)
