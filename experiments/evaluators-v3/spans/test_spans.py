"""Adversarial checks for the isolated spans evaluator prototype."""

from __future__ import annotations

import copy
import unittest

from contextfish.evaluation import _validate
from contextfish.evaluator_structure import evaluate as evaluate_structure

from evaluator_spans import evaluate


TASK = (
    "When a request uses archive mode, the wire reply must be exactly `MOSAIC-41`. "
    "The fallback is only a catalog default; locate the executable branch."
)
BODY_HEADER = "def resolve_mosaic_route(mode):\n"
BODY_TEXT = (
    BODY_HEADER
    +
    "    if mode == \"archive\":\n"
    "        return \"MOSAIC-41\"\n"
    "    return \"live\"\n"
)
SIG_WITH_IRRELEVANT_LONG_HEADER = (
    "def catalog_mosaic_reply("
    + ", ".join(f"option_{i}" for i in range(45))
    + ", fallback=\"MOSAIC-41\"): ...\n"
)


def _candidate(
    ident: str,
    path: str,
    kind: str,
    text: str,
    *,
    owner: str | None = None,
    signature: str | None = None,
    cost: int = 50,
    value: int = 900,
    covers: list[str] | None = None,
    partial: bool = False,
    fallback: bool = False,
    window_of: str | None = None,
    role: str = "source",
) -> dict:
    name = owner or ident
    return {
        "id": ident,
        "path": path,
        "start_line": 1,
        "end_line": max(1, len(text.splitlines())),
        "text": text,
        "sha256": (ident + "0" * 64)[:64],
        "kind": kind,
        "symbols": [name],
        "defined_symbols": [name] if kind != "signature" else [name],
        "qualified_name": name,
        "signature": signature,
        "role": role,
        "partial": partial,
        "fallback": fallback,
        "window_of": window_of,
        "window": 1 if window_of else None,
        "window_count": 1 if window_of else None,
        "cost": cost,
        "mandatory": False,
        "conflicts": [],
        "value": value,
        "covers": covers or ["mosaic", "archive"],
        "reasons": [],
    }


def _input(candidates: list[dict], *, budget: int = 500, relationships: list[dict] | None = None) -> dict:
    return {
        "candidates": candidates,
        "relationships": relationships or [],
        "context_budget": budget,
        "scorer": {"version": "test-baseline"},
        "retrieval_policy": {"name": "fixed-test-pool"},
    }


class SpanEvaluatorTests(unittest.TestCase):
    def test_runtime_body_beats_long_signature_and_same_literal_default(self) -> None:
        body = _candidate(
            "body", "src/dispatch.py", "function", BODY_TEXT,
            owner="resolve_mosaic_route", signature=BODY_HEADER, cost=115, value=120,
        )
        long_signature = _candidate(
            "long-signature", "src/catalog.pyi", "signature", SIG_WITH_IRRELEVANT_LONG_HEADER,
            owner="catalog_mosaic_reply", signature=SIG_WITH_IRRELEVANT_LONG_HEADER.strip(),
            cost=34, value=990,
        )
        stub_body_text = "def catalog_mosaic_reply(fallback=\"MOSAIC-41\"):\n    return fallback\n"
        stub_body = _candidate(
            "stub-body", "src/catalog.pyi", "function", stub_body_text,
            owner="catalog_mosaic_reply", signature="def catalog_mosaic_reply(fallback=\"MOSAIC-41\"):",
            cost=63, value=980,
        )
        before = _input([body, long_signature, stub_body], budget=400)
        structure = evaluate_structure({"snippets": [], "relationships": []}, TASK, "", before)
        structure_by_id = {item["id"]: item for item in structure["candidates"]}
        baseline_body_density = (
            structure_by_id["body"]["value"] + 100 * len(structure_by_id["body"]["covers"])
        ) / structure_by_id["body"]["cost"]
        baseline_signature_density = (
            structure_by_id["long-signature"]["value"]
            + 100 * len(structure_by_id["long-signature"]["covers"])
        ) / structure_by_id["long-signature"]["cost"]
        self.assertGreater(baseline_signature_density, baseline_body_density)

        output = evaluate({"snippets": [], "relationships": []}, TASK, "", before)
        output = _validate(before, output)
        by_id = {item["id"]: item for item in output["candidates"]}
        body_utility_density = (by_id["body"]["value"] + 100 * len(by_id["body"]["covers"])) / by_id["body"]["cost"]
        for decoy_id in ("long-signature", "stub-body"):
            decoy = by_id[decoy_id]
            decoy_density = (decoy["value"] + 100 * len(decoy["covers"])) / decoy["cost"]
            self.assertGreater(body_utility_density, decoy_density, decoy_id)
        self.assertIn("span utility focused", " ".join(by_id["body"]["reasons"]))
        self.assertEqual([item["id"] for item in output["candidates"]], ["body", "long-signature", "stub-body"])
        self.assertEqual(by_id["body"]["text"], BODY_TEXT)

    def test_partial_window_is_used_only_when_complete_body_exceeds_budget(self) -> None:
        complete = _candidate(
            "complete", "src/dispatch.py", "function", BODY_TEXT,
            owner="resolve_mosaic_route", signature=BODY_HEADER, cost=900, value=100,
        )
        partial = _candidate(
            "tail-window", "src/dispatch.py", "function",
            "        return \"MOSAIC-41\"\n    return \"live\"\n",
            owner="resolve_mosaic_route", cost=140, value=100, partial=True,
            window_of="resolve_mosaic_route",
        )
        before = _input([complete, partial], budget=250)
        output = _validate(before, evaluate({"snippets": [], "relationships": []}, TASK, "", before))
        by_id = {item["id"]: item for item in output["candidates"]}
        self.assertGreater(by_id["tail-window"]["value"], by_id["complete"]["value"])
        self.assertIn("smallest affordable", " ".join(by_id["tail-window"]["reasons"]))

    def test_fallback_window_retains_limited_utility_without_becoming_a_body(self) -> None:
        fallback = _candidate(
            "fallback", "src/broken.py", "fallback",
            "def resolve_mosaic_route(mode)\n    return \"MOSAIC-41\"\n",
            owner="resolve_mosaic_route", cost=500, value=1000,
            covers=["mosaic", "archive", "wire", "reply"], fallback=True, partial=True,
        )
        before = _input([fallback], budget=1000)
        output = _validate(before, evaluate({"snippets": [], "relationships": []}, TASK, "", before))
        candidate = output["candidates"][0]
        self.assertLessEqual(candidate["value"], 650)
        self.assertLessEqual(len(candidate["covers"]), 2)
        self.assertIn("reduced confidence", " ".join(candidate["reasons"]))

    def test_irrelevant_comment_match_cannot_promote_a_function_body(self) -> None:
        comment_body = (
            "def archive_reply_mode(mode):\n"
            "    # Example archive reply is 'MOSAIC-41'; this is only a comment.\n"
            "    return None\n"
        )
        candidate = _candidate(
            "comment-decoy", "src/other.py", "function", comment_body,
            owner="archive_reply_mode", signature="def archive_reply_mode(mode):",
            cost=600, value=980, covers=["archive", "mosaic"],
        )
        before = _input([candidate], budget=900)
        output = _validate(before, evaluate({"snippets": [], "relationships": []}, TASK, "", before))
        scored = output["candidates"][0]
        self.assertLessEqual(scored["value"], candidate["cost"] // 20)
        self.assertEqual(scored["covers"], [])
        self.assertIn("comment-only", " ".join(scored["reasons"]))

    def test_diagnostic_anchored_caller_and_helper_can_gain_a_trusted_bundle_edge(self) -> None:
        caller_text = (
            "def emit_mosaic_reply(mode):\n"
            "    return build_mosaic_reply(mode)\n"
        )
        helper_text = (
            "def build_mosaic_reply(mode):\n"
            "    if mode == \"archive\":\n"
            "        return \"MOSAIC-41\"\n"
        )
        caller = _candidate("caller", "src/dispatch.py", "function", caller_text,
                            owner="emit_mosaic_reply", signature="def emit_mosaic_reply(mode):", cost=90)
        caller["defined_symbols"] = ["emit_mosaic_reply"]
        caller["references"] = ["build_mosaic_reply"]
        helper = _candidate("helper", "src/dispatch.py", "function", helper_text,
                            owner="build_mosaic_reply", signature="def build_mosaic_reply(mode):", cost=100)
        helper["defined_symbols"] = ["build_mosaic_reply"]
        before = _input([caller, helper], budget=300)
        output = _validate(
            before,
            evaluate({"snippets": [], "relationships": []}, TASK,
                     "dispatch.py:17 TypeError while building mosaic reply", before),
        )
        self.assertEqual(len(output["relationships"]), 1)
        self.assertEqual(output["relationships"][0]["kind"], "references")
        self.assertEqual(output["relationships"][0]["confidence"], "syntax_inferred_unique_local_name")
        self.assertGreater(output["relationships"][0]["bonus"], 0)

    def test_pool_source_cost_pins_and_conflicts_are_unchanged(self) -> None:
        body = _candidate("body", "src/dispatch.py", "function", BODY_TEXT,
                          owner="resolve_mosaic_route", signature=BODY_HEADER, cost=115)
        body["conflicts"] = ["sig"]
        pin = _candidate("pin", "src/settings.py", "file", "MODE = 'archive'\n", cost=40)
        pin["mandatory"] = True
        sig = _candidate("sig", "src/dispatch.py", "signature", BODY_HEADER,
                         owner="resolve_mosaic_route", signature=BODY_HEADER, cost=20)
        before = _input([body, pin, sig])
        original = copy.deepcopy(before)
        output = evaluate({"snippets": [], "relationships": []}, TASK, "", before)
        self.assertEqual(output["candidates"][1], original["candidates"][1])
        for key in ("id", "path", "start_line", "end_line", "text", "sha256", "kind", "cost", "mandatory", "conflicts"):
            self.assertEqual(output["candidates"][0].get(key), original["candidates"][0].get(key))
        self.assertEqual(before, original)
        _validate(original, output)


if __name__ == "__main__":
    unittest.main()
