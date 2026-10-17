"""Create a small source-only deployment bundle; no credentials or old runs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def package(destination):
    names = ["pyproject.toml", "README.md", "tests/test_opencode_probe.py", "tests/test_vista_bootstrap.py", "tests/test_vista_campaign.py", "tests/test_utility_actions.py", "bench/run_post_search_study.py", "bench/audit_post_search_study.py", "bench/train_calibrated.py", "bench/selection_quality.py", "docs/evidence/evaluator-loop/fresh-specs/development.cases.json"]
    files = {ROOT / name for name in names}
    files.add(ROOT / "tests/test_train_utility.py")
    files.add(ROOT / "tests/test_multimodel_smoke.py")
    files.add(ROOT / "tests/test_model_health.py")
    files.update(p for p in (ROOT / "src").rglob("*") if p.is_file() and not set(p.parts) & {"target", "__pycache__"} and p.name != ".DS_Store")
    files.update(p for p in (ROOT / "bench").glob("opencode_probe*") if p.is_file())
    for folder in ("bench/vista", "bench/opencode_probe_plugin"):
        files.update(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    manifest = {"files": [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size} for p in sorted(files)]}
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    with destination.open("xb") as writer, tarfile.open(fileobj=writer, mode="w:gz") as archive:
        for p in sorted(files):
            archive.add(p, arcname="source/" + str(p.relative_to(ROOT)), recursive=False)
        info = tarfile.TarInfo("source/SOURCE_MANIFEST.json")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    print(json.dumps({"path": str(destination), "files": len(files), "bytes": destination.stat().st_size, "sha256": sha256(destination.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    package(parser.parse_args().destination)
