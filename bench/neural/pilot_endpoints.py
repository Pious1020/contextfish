"""Distinguish complete bounded attempts from unknown or unaudited outcomes."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path


def boundary_reason(request_id, session, expected_session, maximum_calls):
    # Session integrity takes precedence even when an extra request is held.
    if session != expected_session:
        return "unexpected session"
    if request_id > maximum_calls:
        return "provider-call limit"
    return None


def review_call_limit(summary, output):
    """Explicitly review an old mixed-error classification; never rerun its arm.

    Both successful and failed independent grades receive the same endpoint
    rule. Original bytes, assignment and costs remain unchanged and referenced.
    """
    summary, output = Path(summary).resolve(), Path(output).resolve()
    raw = json.loads(summary.read_text())
    maximum = raw["policy"]["max_provider_calls"]
    if raw.get("errors") != ["unexpected session or provider-call ceiling"]:
        raise ValueError("Not the reviewed legacy call-ceiling classification")
    if (raw.get("provider_calls") != maximum or not raw.get("usage_complete")
            or len(raw.get("usage", [])) != maximum or raw.get("provider_errors")
            or not raw.get("payload_audit") or not all(raw["payload_audit"].values())
            or not raw.get("independent_grade", {}).get("valid_results")):
        raise ValueError("Incomplete attempt cannot become a complete budget endpoint")
    root = summary.parent
    wire = [json.loads(x) for x in (root / "wire.jsonl").read_text().splitlines()]
    ids = list(range(1, maximum + 1))
    if [r["requestID"] for r in wire if r["type"] == "request"] != ids:
        raise ValueError("Dispatched requests differ from the fixed call budget")
    if [r["requestID"] for r in wire if r["type"] == "response_end"] != ids:
        raise ValueError("In-flight response is censored, not a complete budget endpoint")
    held = [r for r in wire if r["type"] == "held_request"]
    if len(held) != 1 or held[0]["requestID"] != maximum + 1 or held[0]["dispatched_to_provider"] is not False:
        raise ValueError("Next request was not held before dispatch")
    session = json.loads((root / "session-final.json").read_text())["info"]["id"]
    routing = [json.loads(x) for x in (root / "checkpoint-routing.jsonl").read_text().splitlines()]
    if len(routing) != maximum + 1 or {r["sessionID"] for r in routing} != {session}:
        raise ValueError("Cannot exclude the unexpected-session alternative")
    revised = deepcopy(raw)
    revised.update(status="policy provider-call limit", errors=[], censored=False,
                   training_admissible=True, agent_completed=False)
    revised["endpoint_review"] = {
        "schema": "contextfish.complete-call-budget-review.v1",
        "raw_summary": str(summary), "raw_summary_sha256": sha256(summary.read_bytes()).hexdigest(),
        "reviewer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "evidence": {name: sha256((root / name).read_bytes()).hexdigest() for name in
                     ("wire.jsonl", "session-final.json", "checkpoint-routing.jsonl")},
        "reason": "All fixed-budget calls completed with complete usage; only request max+1 was held. Same session throughout. No arm was repeated or selected using its grade.",
        "protocol": "Original runtime/assignment retained; derived endpoint interpretation, not a new continuation",
    }
    if output.exists():
        raise ValueError("Do not overwrite a previous endpoint interpretation")
    output.write_text(json.dumps(revised, indent=2) + "\n")
    return revised
