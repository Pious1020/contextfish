"""Synthetic verification tests for the reversible worktree archiver."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.broad_eval import compact_attempts


class _StreamingTar:
    def __init__(self, members, payloads):
        self.members = members
        self.payloads = payloads
        self.next_payload = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def __iter__(self):
        return iter(self.members)

    def getmembers(self):
        raise AssertionError("verification must not materialize members for random gzip seeks")

    def extractfile(self, member):
        expected_member = self.members[self.next_payload]
        if member.name != expected_member.name:
            raise AssertionError(f"out-of-order payload access: {member.name}")
        payload = self.payloads[member.name]
        self.next_payload += 1
        return BytesIO(payload)


class CompactAttemptsTests(unittest.TestCase):
    def test_real_compressed_archive_verifies_with_sorted_inventory(self):
        payloads = {
            "workspace/z.txt": b"first stream member",
            "grader_checkout/a.txt": b"second stream member",
        }
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "synthetic.tar.gz"
            inventory = []
            with tarfile.open(archive_path, "w:gz") as archive:
                for name, payload in payloads.items():
                    info = tarfile.TarInfo(name)
                    info.mode = 0o640
                    info.uid = 501
                    info.gid = 20
                    info.size = len(payload)
                    info.mtime = 123
                    archive.addfile(info, BytesIO(payload))
                    inventory.append({
                        "path": name,
                        "type": "file",
                        "mode": 0o640,
                        "uid": 501,
                        "gid": 20,
                        "mtime_ns": 123_000_000_000,
                        "size": len(payload),
                        "sha256": sha256(payload).hexdigest(),
                    })
            inventory.sort(key=lambda item: item["path"])

            compact_attempts._verify_archive(archive_path, inventory)

    def test_archive_verification_streams_out_of_inventory_order(self):
        payloads = {
            "workspace/z.txt": b"first stream member",
            "grader_checkout/a.txt": b"second stream member",
        }
        members = []
        for name, payload in payloads.items():
            member = tarfile.TarInfo(name)
            member.type = tarfile.REGTYPE
            member.mode = 0o640
            member.uid = 501
            member.gid = 20
            member.size = len(payload)
            member.mtime = 123
            member.pax_headers = {"mtime": "123.000000000"}
            members.append(member)
        fake_tar = _StreamingTar(members, payloads)

        # The source inventory is sorted lexicographically, which places the
        # grader checkout first even though the tar stream writes workspace first.
        expected = []
        for member in sorted(members, key=lambda item: item.name):
            payload = payloads[member.name]
            expected.append({
                "path": member.name,
                "type": "file",
                "mode": 0o640,
                "uid": 501,
                "gid": 20,
                "mtime_ns": 123_000_000_000,
                "size": len(payload),
                "sha256": sha256(payload).hexdigest(),
            })

        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "synthetic.tar.gz"
            with mock.patch.object(compact_attempts.tarfile, "open", return_value=fake_tar) as open_archive:
                compact_attempts._verify_archive(archive_path, expected)

        self.assertEqual(open_archive.call_args.args[1], "r|gz")
        self.assertEqual(fake_tar.next_payload, 2)


if __name__ == "__main__":
    unittest.main()
