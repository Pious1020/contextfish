"""One compute-node installation/transport smoke; no research campaign."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request


def install_binary(archive, integrity, destination):
    algorithm, expected = integrity.split("-", 1)
    if algorithm != "sha512" or base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode() != expected:
        raise ValueError("Pinned registry integrity mismatch")
    with tarfile.open(archive, "r:gz") as bundle:
        member = bundle.getmember("package/bin/opencode")
        if not member.isfile():
            raise ValueError("Expected regular binary member")
        with bundle.extractfile(member) as reader, destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    destination.chmod(0o755)


def command(argv, cwd, log, *, timeout=180, env=None):
    with log.open("w") as stream:
        result = subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, env=env)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log.name}")


def require_version(output, expected):
    versions = re.findall(r"(?<![\w.])v?(\d+\.\d+\.\d+(?:-[\w.-]+)?)(?![\w.])", output)
    if versions != [expected]:
        raise RuntimeError(f"Unexpected OpenCode version: {output!r}")
    return versions[0]


def main(project_root):
    if not os.environ.get("SLURM_JOB_ID") or platform.system() != "Linux" or platform.machine() != "aarch64":
        raise RuntimeError("Requires an allocated Linux ARM compute node")
    project_root = project_root.resolve()
    source = project_root / "source"
    output = project_root / "results" / ("setup-" + os.environ["SLURM_JOB_ID"])
    output.mkdir(parents=True, exist_ok=False)
    summary = {"job": os.environ["SLURM_JOB_ID"], "host": platform.node(), "architecture": platform.machine(), "cpus": os.cpu_count(), "status": "started", "started": time.time()}
    lock = json.loads((source / "bench/vista/opencode.lock.json").read_text())
    shutil.copyfile(source / "SOURCE_MANIFEST.json", output / "source-manifest.json")
    try:
        # Active source, environments, caches and agent writes stay node-local.
        with tempfile.TemporaryDirectory(prefix="contextfish-vista-", dir="/tmp") as temporary:
            temporary = Path(temporary)
            work_source = temporary / "source"
            shutil.copytree(source, work_source)
            archive, binary = temporary / "opencode.tgz", temporary / "bin/opencode"
            binary.parent.mkdir()
            with urllib.request.urlopen(lock["tarball"], timeout=90) as response, archive.open("wb") as writer:
                shutil.copyfileobj(response, writer)
            install_binary(archive, lock["integrity"], binary)
            version = subprocess.check_output([str(binary), "--version"], text=True, timeout=30).strip()
            summary["opencode_version_output"] = version
            summary["opencode_version"] = require_version(version, lock["version"])
            environment = dict(os.environ, CONTEXTFISH_OPENCODE=str(binary), TMPDIR=str(temporary))
            command([os.sys.executable, "-m", "venv", str(temporary / "venv")], temporary, output / "venv.log")
            python = str(temporary / "venv/bin/python")
            command([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", str(work_source) + "[dev]"], temporary, output / "install.log", timeout=360, env=environment)
            command([python, "-m", "pytest", "-q", "tests/test_opencode_probe.py", "tests/test_vista_bootstrap.py"], work_source, output / "contract-tests.log", env=environment)
            summary["contract_tests"] = "passed"
            # Keep this verified version under psv without changing shell config.
            tools = project_root / "tools" / ("opencode-" + lock["version"] + "-linux-arm64")
            tools.mkdir(parents=True, exist_ok=True)
            destination = tools / "opencode"
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise RuntimeError("Refusing to replace a different installed binary")
            if not destination.exists():
                shutil.copy2(binary, destination)
            summary["binary_sha256"] = digest
            command([python, "bench/vista/smoke.py", "--output", str(output / "smoke"), "--workspace-root", str(temporary / "smoke")], work_source, output / "smoke.log", timeout=330, env=environment)
            summary["smoke"] = json.loads((output / "smoke/result.json").read_text())
            summary["status"] = "passed"
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        summary["seconds"] = time.time() - summary["started"]
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args().project_root)
