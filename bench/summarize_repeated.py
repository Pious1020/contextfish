"""Summarize frozen real-agent repeats without discarding failures or missing usage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


ARMS = ("ordinary", "rank", "greedy", "beam", "chess-material", "stockfish", "stockfish-blind")
SELECTORS = ARMS[1:]
ARMS += tuple(f"{selector}-{evaluator}" for selector in SELECTORS
              for evaluator in ("bm25", "structure", "graph", "calibrated", "focus"))
ARMS += tuple(f"{selector}-{evaluator}-global" for selector in SELECTORS
              for evaluator in ("baseline", "bm25", "structure", "graph", "calibrated", "focus"))


def distribution(values: list[float | int | None]) -> dict[str, Any]:
    observed = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return {
        "observed_count": len(observed),
        "missing_count": len(values) - len(observed),
        "median": statistics.median(observed) if observed else None,
        "min": min(observed) if observed else None,
        "max": max(observed) if observed else None,
        "sum_observed": sum(observed) if observed else None,
        "values": observed,
    }


def compact_record(row: dict[str, Any]) -> dict[str, Any]:
    usage = row.get("usage") or {}
    agent = row.get("agent") or {}
    pack = row.get("pack") or {}
    metadata = pack.get("metadata") or {}
    input_tokens = usage.get("input_tokens")
    cached_tokens = usage.get("cached_input_tokens")
    uncached_tokens = (
        input_tokens - cached_tokens
        if isinstance(input_tokens, int) and isinstance(cached_tokens, int)
        and 0 <= cached_tokens <= input_tokens
        else None
    )
    return {
        "task_id": row["task_id"],
        "base_commit": row["base_commit"],
        "arm": row["arm"],
        "attempt": row["attempt"],
        "arm_order": row["arm_order"],
        "solved": row["solved"],
        "agent_status": agent.get("status"),
        "agent_timed_out": agent.get("timed_out"),
        "independent_test_status": (row.get("independent_test") or {}).get("status"),
        "error": row.get("error"),
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "uncached_input_tokens": uncached_tokens,
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "agent_duration_seconds": agent.get("duration_seconds"),
        "attempt_elapsed_seconds": row.get("elapsed_seconds"),
        "pack_tokens": pack.get("tokens"),
        "pack_text_sha256": pack.get("text_sha256"),
        "candidate_problem_sha256": metadata.get("candidate_problem_sha256"),
        "candidate_pool_sha256": metadata.get("candidate_pool_sha256"),
        "evaluator": metadata.get("evaluator"),
        "retrieval_policy": metadata.get("retrieval_policy"),
        "retrieval_seconds": (metadata.get("stats") or {}).get("retrieval_seconds"),
        "evaluation_seconds": (metadata.get("stats") or {}).get("evaluation_seconds"),
        "pack_total_seconds": (metadata.get("stats") or {}).get("total_seconds"),
        "pipeline_source_sha256": (row.get("implementation") or {}).get("pipeline_source_sha256"),
        "artifact_name": Path(row.get("artifact_dir", "")).name,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    identities = [(r.get("comparison_group"), r["task_id"], r["attempt"], r["arm"]) for r in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate task / repeat / arm records")
    baseline = {(r.get("comparison_group"), r["task_id"], r["attempt"]): r for r in rows if r["arm"] == "ordinary"}
    result = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        if not selected:
            continue
        paired = []
        for row in selected:
            ordinary = baseline.get((row.get("comparison_group"), row["task_id"], row["attempt"]))
            if ordinary is None:
                continue
            treatment_tokens, baseline_tokens = row.get("total_tokens"), ordinary.get("total_tokens")
            if not isinstance(treatment_tokens, (int, float)) or not isinstance(baseline_tokens, (int, float)) or baseline_tokens <= 0:
                continue
            paired.append({
                "comparison_group": row.get("comparison_group"),
                "task_id": row["task_id"],
                "attempt": row["attempt"],
                "both_solved": bool(row["solved"] and ordinary["solved"]),
                "total_token_change_percent": 100 * (treatment_tokens / baseline_tokens - 1),
            })
        result[arm] = {
            "attempt_count": len(selected),
            "solved_count": sum(bool(r["solved"]) for r in selected),
            "timeout_count": sum(bool(r.get("agent_timed_out")) for r in selected),
            "error_count": sum(bool(r.get("error")) for r in selected),
            "metrics": {
                metric: distribution([r.get(metric) for r in selected])
                for metric in ("input_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens", "total_tokens", "agent_duration_seconds", "attempt_elapsed_seconds", "retrieval_seconds", "evaluation_seconds", "pack_total_seconds")
            },
            "paired_total_token_change_percent": distribution([p["total_token_change_percent"] for p in paired]),
            "paired_records": paired,
            "pack_token_values": sorted({r["pack_tokens"] for r in selected if r.get("pack_tokens") is not None}),
            "pack_text_hashes": sorted({r["pack_text_sha256"] for r in selected if r.get("pack_text_sha256")}),
            "candidate_problem_hashes": sorted({r["candidate_problem_sha256"] for r in selected if r.get("candidate_problem_sha256")}),
            "candidate_pool_hashes": sorted({r["candidate_pool_sha256"] for r in selected if r.get("candidate_pool_sha256")}),
        }
    return result


def build_report(run_dirs: list[Path]) -> dict[str, Any]:
    all_rows, runs = [], []
    for directory in run_dirs:
        header = json.loads((directory / "run.json").read_text())
        summary_path = directory / "summary.json"
        complete = summary_path.is_file()
        raw_rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines() if line.strip()]
        rows = [compact_record(row) for row in raw_rows]
        for row in rows:
            row["comparison_group"] = directory.resolve().as_posix()
        expected = len(header["task_ids"]) * header["attempts_per_task"] * len(header["arms"])
        if complete and len(rows) != expected:
            raise ValueError(f"completed run {directory.name} has {len(rows)} / {expected} records")
        all_rows.extend(rows)
        runs.append({
            "name": directory.name,
            "complete": complete,
            "expected_attempts": expected,
            "recorded_attempts": len(rows),
            "manifest_sha256": header["manifest_sha256"],
            "runner_config_sha256": header["runner_config_sha256"],
            "runner": header["runner"],
            "implementation": header["implementation"],
            "summary_by_arm": summarize(rows),
        })
    return {
        "schema": "contextfish.development_repeats.v1",
        "complete": all(run["complete"] for run in runs),
        "notes": [
            f"{len({row['task_id'] for row in all_rows})} development issues; repetitions are trajectories, not additional independent issues.",
            "Failures are retained in all metrics; missing usage is reported rather than imputed as zero.",
            "Total tokens = input + output. Cached input is a subset, not an extra charge.",
            "No prices supplied; no dollar-cost savings inferred from total tokens.",
            "Paired records compare the same task and repeat, not identical random seeds.",
            "Paired token changes do not establish savings at equal quality when either arm failed.",
        ],
        "runs": runs,
        "records": all_rows,
        "summary_by_arm": summarize(all_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    report = build_report(arguments.runs)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report['records'])} attempts; complete={report['complete']}")
    for run in report["runs"]:
        print(run["name"])
        for arm, stats in run["summary_by_arm"].items():
            tokens = stats["metrics"]["total_tokens"]
            change = stats["paired_total_token_change_percent"]["median"]
            print(f"  {arm}: {stats['solved_count']}/{stats['attempt_count']} solved; median tokens={tokens['median']}; paired median change={change}")


if __name__ == "__main__":
    main()
