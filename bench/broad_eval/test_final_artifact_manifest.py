"""Synthetic completeness checks for final artifact manifests.

These tests create isolated temporary attempt roots and never scan campaign
outputs or read dataset files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.broad_eval import final_artifact_manifest as manifest_tool


def _synthetic_arm(run_root: Path, *, arm_name: str = "task/attempt-001/ordinary", packed: bool = False) -> Path:
    arm = run_root / arm_name
    (arm / "workspace").mkdir(parents=True)
    (arm / "grader_checkout").mkdir()
    payloads = {
        "request.json": b'{"task":"synthetic"}\n',
        "prompt.md": b"synthetic prompt\n",
        "patch.diff": b"opaque candidate bytes\x00\xff",
        "agent.json": b'{"status":"finished"}\n',
        "runner.stdout.log": b"agent output\n",
        "runner.stderr.log": b"",
        "test.stdout.log": b"grade stdout\n",
        "test.stderr.log": b"grade stderr\n",
    }
    for name, content in payloads.items():
        (arm / name).write_bytes(content)
    if packed:
        (arm / "pack.json").write_bytes(b'{"pack":"opaque metadata"}\n')
        (arm / "pack.md").write_bytes(b"rendered pack\n")
    record = {
        "task_id": "synthetic-task",
        "base_commit": "base-commit-id",
        "base_tree": "base-tree-id",
        "workspace_snapshot": {
            "snapshot_commit": "snapshot-commit-id",
            "snapshot_tree": "snapshot-tree-id",
        },
        "execution_environment": {
            "configured_variables": {"PATH": "/synthetic/bin"},
            "overrides_sha256": "environment-digest",
        },
        "independent_test": {
            "status": "failed",
            "exit_code": 1,
            "patch_applied": True,
            "timed_out": False,
            "stdout_log": "test.stdout.log",
            "stderr_log": "test.stderr.log",
        },
    }
    (arm / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return arm


class FinalArtifactManifestTests(unittest.TestCase):
    def test_ordinary_arm_is_complete_without_pack(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            arm = _synthetic_arm(run_root)

            result = manifest_tool.build_manifest(
                run_root, repo_root=root, include_provenance=False, expected_arm_count=1
            )

            self.assertTrue(result["complete"])
            self.assertEqual(result["arms"][0]["pack_status"], "not_applicable")
            patch_entry = next(
                item for item in result["arms"][0]["artifacts"] if item["role"] == "opaque_agent_patch"
            )
            self.assertEqual(patch_entry["sha256"], hashlib.sha256(b"opaque candidate bytes\x00\xff").hexdigest())
            self.assertEqual(result["arms"][0]["recorded_source_identity"]["workspace_snapshot_tree"], "snapshot-tree-id")
            self.assertFalse(result["scope"]["gold_solution_accessed"])
            self.assertFalse(result["scope"]["parquet_read"])

    def test_null_normalized_usage_is_explicitly_unavailable_not_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            arm = _synthetic_arm(run_root)
            record_path = arm / "record.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["agent"] = {"status": "timeout", "timed_out": True}
            record["usage"] = {
                "input_tokens": None,
                "cached_input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "raw": {
                    "source": "turn events",
                    "event_count": 3,
                    "totals": {"input_tokens": None, "output_tokens": None},
                },
            }
            record_path.write_text(json.dumps(record), encoding="utf-8")

            result = manifest_tool.build_manifest(
                run_root, repo_root=root, include_provenance=False, expected_arm_count=1
            )

            self.assertTrue(result["complete"])
            usage = result["arms"][0]["normalized_token_usage"]
            self.assertEqual(usage["status"], "unavailable")
            self.assertEqual(set(usage["counters"].values()), {None})
            self.assertIn("not zero", usage["reason"])
            self.assertTrue(usage["raw_telemetry_recorded"])
            self.assertFalse(usage["raw_token_totals_recorded"])

    def test_partial_normalized_usage_is_not_reported_as_fully_available(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            arm = _synthetic_arm(run_root)
            record_path = arm / "record.json"
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["usage"] = {"input_tokens": 17, "total_tokens": None}
            record_path.write_text(json.dumps(record), encoding="utf-8")

            result = manifest_tool.build_manifest(run_root, repo_root=root, include_provenance=False)

            usage = result["arms"][0]["normalized_token_usage"]
            self.assertEqual(usage["status"], "partial")
            self.assertEqual(usage["counters"]["input_tokens"], 17)
            self.assertIsNone(usage["counters"]["total_tokens"])

    def test_pack_pair_and_missing_required_artifact_are_distinguished(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            packed = _synthetic_arm(run_root, arm_name="packed/task/arm", packed=True)
            missing = _synthetic_arm(run_root, arm_name="missing/task/arm")
            (missing / "runner.stderr.log").unlink()

            result = manifest_tool.build_manifest(run_root, repo_root=root, include_provenance=False)
            by_path = {item["arm_path"]: item for item in result["arms"]}

            self.assertEqual(by_path["packed/task/arm"]["pack_status"], "present")
            self.assertTrue(by_path["packed/task/arm"]["complete"])
            self.assertFalse(by_path["missing/task/arm"]["complete"])
            self.assertIn("runner.stderr.log:missing", by_path["missing/task/arm"]["missing_required"])
            self.assertTrue((packed / "pack.json").is_file())

    def test_record_truncation_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            arm = _synthetic_arm(run_root)
            (arm / "record.json").write_bytes(b'{"task_id":')

            result = manifest_tool.build_manifest(run_root, repo_root=root, include_provenance=False)

            self.assertFalse(result["arms"][0]["complete"])
            self.assertEqual(result["arms"][0]["record_parse_status"], "invalid_JSONDecodeError")

    def test_verifier_detects_later_truncation_of_opaque_patch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            arm = _synthetic_arm(run_root)
            result = manifest_tool.build_manifest(run_root, repo_root=root, include_provenance=False)
            (arm / "patch.diff").write_bytes(b"x")

            verified = manifest_tool.verify_manifest(result, repo_root=root)

            self.assertFalse(verified["complete"])
            self.assertIn("task/attempt-001/ordinary/patch.diff:content_changed", verified["failures"])

    def test_unrelated_repository_files_are_not_opened(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            _synthetic_arm(run_root)
            unrelated = root / "unrelated-data.bin"
            unrelated.write_bytes(b"outside the explicit provenance inputs")
            original_hash = manifest_tool._sha256_file

            def guarded_hash(path: Path) -> str:
                if path == unrelated:
                    raise AssertionError("builder unexpectedly opened unrelated repository data")
                return original_hash(path)

            with mock.patch.object(manifest_tool, "_sha256_file", side_effect=guarded_hash):
                result = manifest_tool.build_manifest(run_root, repo_root=root, include_provenance=False)

            self.assertTrue(result["complete"])
            self.assertNotIn(str(unrelated), json.dumps(result))

    def test_compacted_tree_manifest_supplies_initial_cache_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_root = root / "runs"
            arm = _synthetic_arm(run_root)
            cache_hash = hashlib.sha256(b"initial index cache").hexdigest()
            archive_bytes = b"opaque synthetic archive payload"
            (arm / "workspace-grader.tar.gz").write_bytes(archive_bytes)
            compact_manifest = {
                "schema": "contextfish.broad-eval-compacted-trees.v1",
                "attempt_arm": "task/attempt-001/ordinary",
                "archive": "workspace-grader.tar.gz",
                "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
                "tree_roots": ["workspace", "grader_checkout"],
                "source_inventory": [
                    {"path": "workspace", "type": "directory"},
                    {"path": "grader_checkout", "type": "directory"},
                    {
                        "path": "workspace/.git/contextfish/index-v1.json",
                        "type": "file",
                        "size": len(b"initial index cache"),
                        "sha256": cache_hash,
                    },
                ],
            }
            (arm / "workspace-grader.manifest.json").write_text(json.dumps(compact_manifest), encoding="utf-8")
            shutil.rmtree(arm / "workspace")
            shutil.rmtree(arm / "grader_checkout")

            result = manifest_tool.build_manifest(run_root, repo_root=root, include_provenance=False)
            arm_result = result["arms"][0]

            self.assertTrue(arm_result["complete"])
            self.assertEqual(arm_result["source_tree_preservation_status"], "archived")
            self.assertEqual(arm_result["initial_index_cache"]["status"], "preserved_in_archive")
            self.assertEqual(arm_result["initial_index_cache"]["sha256"], cache_hash)


if __name__ == "__main__":
    unittest.main()
