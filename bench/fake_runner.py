#!/usr/bin/env python3
"""Deterministic synthetic runner used only to verify benchmark plumbing.

This fixture does not simulate model reasoning and is not evidence that any
Contextfish arm improves coding outcomes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    try:
        request = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(json.dumps({"schema": "contextfish.runner.result.v1", "status": "failed", "error": str(exc)}))
        return 2
    if not isinstance(request, dict) or request.get("schema") != "contextfish.runner.request.v1":
        print(json.dumps({"schema": "contextfish.runner.result.v1", "status": "failed", "error": "bad request"}))
        return 2

    arm = request.get("arm")
    context = request.get("initial_context", "")
    if arm in ("rank", "greedy", "beam") and (not isinstance(context, str) or not context):
        print(json.dumps({"schema": "contextfish.runner.result.v1", "status": "failed", "error": "pack missing"}))
        return 1
    if arm == "ordinary" and context:
        print(json.dumps({"schema": "contextfish.runner.result.v1", "status": "failed", "error": "ordinary arm received a pack"}))
        return 1

    source = Path(request["workspace"]) / "src" / "calc.py"
    original = source.read_text(encoding="utf-8")
    before = "        return 0  # synthetic bug: mask zero division\n"
    after = '        raise ValueError("denominator must be non-zero")\n'
    if before not in original:
        print(json.dumps({"schema": "contextfish.runner.result.v1", "status": "failed", "error": "fixture source changed"}))
        return 1
    source.write_text(original.replace(before, after, 1), encoding="utf-8")

    # Character-based counts are intentionally fake, deterministic plumbing
    # values. They must never be interpreted as provider usage.
    input_tokens = len(request.get("prompt", "").split())
    output_tokens = 19
    result = {
        "schema": "contextfish.runner.result.v1",
        "status": "completed",
        "synthetic": True,
        "summary": "Applied the fixture's known correction.",
        "received_pack_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest() if context else None,
        "usage": {
            "source": "synthetic_fake_runner",
            "input_tokens": input_tokens,
            "cached_input_tokens": min(2, input_tokens),
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

