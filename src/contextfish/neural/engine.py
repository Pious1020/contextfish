"""Build and call the pinned, source-attributed C++ context engine."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from .contract import SELECT_SCHEMA, digest

ROOT = Path(__file__).resolve().parents[3]
ENGINE_ROOT = ROOT / "engines/contextfish-stockfish"
if not ENGINE_ROOT.is_dir():
    ENGINE_ROOT = Path(__file__).resolve().parents[1] / "_stockfish"


def build_engine(output=None):
    sources = [ENGINE_ROOT / "src/engine.cpp", ENGINE_ROOT / "vendor/json.hpp"]
    h = sha256()
    for source in sources:
        h.update(source.read_bytes())
    revision = h.hexdigest()
    destination = Path(output) if output else Path(tempfile.gettempdir()) / "contextfish-neural-engines" / revision / "contextfish-stockfish"
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".building")
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", str(sources[0]), "-o", str(temporary)],
                       check=True, capture_output=True, text=True)
        temporary.replace(destination)
    return destination


def run_engine(request, binary=None, expected_model_sha256=None):
    if digest(request["projections"]) != request["projections_sha256"]:
        raise ValueError("Stale or corrupted checkpoint projections")
    if expected_model_sha256 is not None and request["model"]["model_sha256"] != expected_model_sha256:
        raise ValueError("Benchmark model hash mismatch")
    binary = Path(binary) if binary else build_engine()
    result = subprocess.run([str(binary)], input=json.dumps(request, allow_nan=False) + "\n",
                            text=True, capture_output=True, check=True, timeout=120)
    response = json.loads(result.stdout)
    if response.get("error"):
        raise ValueError("Context engine: " + response["error"])
    if response.get("schema") != SELECT_SCHEMA:
        raise ValueError("Context engine response schema mismatch")
    if response.get("model") != request["model"]:
        raise ValueError("Context engine changed model manifest")
    if response.get("position_sha256") != request["position_sha256"]:
        raise ValueError("Context engine changed checkpoint identity")
    response["engine_binary_sha256"] = sha256(binary.read_bytes()).hexdigest()
    return response
