"""Sequential free-model transport + independent-grader qualification.

Synthetic plumbing checks only; not evidence of efficiency or general utility.
One control and one augmentation per model, no provider/model fallback/retries.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from smoke import attempt
from model_health import record_failure, ready


def main(project, models=None):
    source = Path(__file__).resolve().parent
    lock = json.loads((source / "free_models.lock.json").read_text())
    models = models or lock['models']
    if len(set(models)) != len(models) or any(m not in lock['models'] for m in models):
        raise ValueError('Qualification targets must be unique pinned free model identifiers')
    output = project / "results" / ("multimodel-smoke-" + os.environ["SLURM_JOB_ID"])
    output.mkdir(parents=True, exist_ok=False)
    results = []
    health={'models':{},'recent_failures':[]}
    for model in models:
        if not ready(health,model,time.time()):
            break
        slug = model.split("/", 1)[1]
        target = output / slug
        target.mkdir()
        row = {"model": model, "attempts": [], "qualified": False}
        with tempfile.TemporaryDirectory(prefix="contextfish-smoke-", dir="/tmp") as temporary:
            root = Path(temporary)
            try:
                for arm in ("control", "augment"):
                    result = attempt(arm, root, target, model=model)
                    row["attempts"].append(result)
                    summary = json.loads((target / arm / "summary.json").read_text())
                    if summary["http_errors"]:
                        row["availability_error"] = [{k: v for k, v in e.items() if k in ("type", "status", "requestID")} for e in summary["http_errors"]]
                        break
                    if result["audit_status"] != "complete" or result["agent_exit"] != 0:
                        break
                row["qualified"] = (len(row["attempts"]) == 2 and
                    all(r["grade_exit"] == 0 and r["agent_exit"] == 0 and r["audit_status"] == "complete" for r in row["attempts"]) and
                    row["attempts"][1]["attachment_delivered"])
            except Exception as error:
                row["exception"] = {"type": type(error).__name__, "message": str(error)[:400]}
                # Even a failed audit/report must preserve rate-limit guards.
                # Transport failure can leave no usage and no result.json.
                errors = []
                for summary_path in target.glob('*/summary.json'):
                    summary = json.loads(summary_path.read_text())
                    errors.extend(summary.get('http_errors', []))
                row['availability_error'] = [{k:v for k,v in e.items() if k in ('type','status','requestID')} for e in errors]
        results.append(row)
        report = {"schema": "contextfish.multimodel-smoke.v1", "catalog": lock, "targets": models, "attempted_models": len(results),
                  "qualified_models": [r["model"] for r in results if r["qualified"]], "results": results,
                  'health':health,
                  "purpose": "Synthetic qualification only. No utility training or efficiency claim."}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if any(e.get("status") == 429 for e in row.get("availability_error", [])):
            record_failure(health,model,row['availability_error'],time.time())
            if health.get('shared_cooldown_until',0)>time.time():
                report['halt_reason']='Multiple models failed together; shared provider cooldown'
                break
    report['completed_targets'] = len(results)==len(models)
    (output / 'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument('--models',nargs='+')
    args=parser.parse_args()
    main(args.project_root.resolve(),args.models)
