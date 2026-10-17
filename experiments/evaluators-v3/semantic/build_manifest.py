"""Hash this semantic experiment's code, inputs, and result artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEV_SPECS = (
    ROOT / "docs/evidence/evaluator-loop/fresh-specs/development.cases.json",
    ROOT / "docs/evidence/evaluator-loop/round2-specs/development.cases.json",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [name for name in dirs if name != "__pycache__"]
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def main() -> None:
    files = {}
    for path in sorted(HERE.iterdir()):
        if not path.is_file() or path.name in {"experiment-manifest.json"}:
            continue
        files[path.name] = {"sha256": sha256(path), "size": path.stat().st_size}
    input_specs = {str(path.relative_to(ROOT)): {"sha256": sha256(path), "size": path.stat().st_size}
                   for path in DEV_SPECS}

    python = Path(os.environ.get("CONTEXTFISH_SEMANTIC_PYTHON", "/tmp/contextfish-semantic-v3/.venv/bin/python"))
    model_paths = {
        "staqc": Path(os.environ.get("CONTEXTFISH_SEMANTIC_MODEL_DIR", "/tmp/contextfish-semantic-v3/model")),
        "msmarco_probe": Path(os.environ.get("CONTEXTFISH_MSMARCO_MODEL_DIR", "/tmp/contextfish-semantic-v3/model-msmarco")),
    }
    packages = {}
    if python.is_file():
        snippet = (
            "import importlib.metadata,json; print(json.dumps({n:importlib.metadata.version(n) "
            "for n in ['torch','transformers','tokenizers','huggingface-hub','safetensors']}))"
        )
        result = subprocess.run([str(python), "-c", snippet], capture_output=True, text=True, check=True)
        packages = json.loads(result.stdout)

    manifest = {
        "schema": "contextfish.semantic-v3-experiment-manifest.v1",
        "status": "generated-development-only; real coding-agent evaluation is a separate parent-run experiment",
        "runtime": {"platform": platform.platform(), "project_python": sys.version.split()[0],
                    "isolated_python": str(python), "isolated_python_version": packages,
                    "isolated_environment_size_bytes": tree_bytes(python.parent.parent)},
        "model_directories": {name: {"path": str(path), "size_bytes": tree_bytes(path)}
                              for name, path in model_paths.items()},
        "approved_development_input_specs": input_specs,
        "experiment_files": files,
        "provenance_note": "No confirmation, broad-eval, broad-run, or gold-patch data were read by this manifest builder.",
    }
    target = HERE / "experiment-manifest.json"
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(target), "file_count": len(files), "input_specs": input_specs,
                      "model_directories": manifest["model_directories"]}, indent=2))


if __name__ == "__main__":
    main()
