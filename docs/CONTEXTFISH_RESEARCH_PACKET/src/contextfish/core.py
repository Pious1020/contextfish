"""Versioned JSON subprocess boundary to the portable Rust selector."""
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys


def core_binary():
    override = os.environ.get("CONTEXTFISH_CORE")
    if override:
        if not Path(override).is_file():
            raise ValueError("CONTEXTFISH_CORE does not name a binary")
        return Path(override)
    source = Path(__file__).parent / "_rust"
    paths = [source / "Cargo.toml", source / "Cargo.lock", *sorted((source / "src").glob("*.rs"))]
    if not all(p.is_file() for p in paths) or len(paths) < 3:
        raise ValueError("Rust selector sources are missing from this installation")
    digest = hashlib.sha256()
    digest.update(f"{sys.platform}/{platform.machine()}".encode())
    for path in paths:
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(path.read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "contextfish" / "core" / digest.hexdigest()[:20]
    binary = cache / "release" / ("contextfish-core.exe" if sys.platform == "win32" else "contextfish-core")
    if not binary.is_file():
        if not shutil.which("cargo"):
            raise ValueError("Cargo is needed to build the selector on first use; install Rust or set CONTEXTFISH_CORE")
        result = subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", str(source / "Cargo.toml"),
                                 "--target-dir", str(cache)], capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise ValueError(f"Rust selector build failed: {result.stderr[-4000:]}")
    return binary


def select(request):
    if request.get("selector") in {"stockfish", "chess-material", "stockfish-blind"}:
        from .chess_mapping import select as chess_select
        return chess_select(request)
    try:
        result = subprocess.run([str(core_binary())], input=json.dumps(request), capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("selector subprocess exceeded its 15-second execution limit") from exc
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"selector returned invalid JSON: {result.stderr[-1000:]}") from exc
    if result.returncode or response.get("error"):
        raise ValueError(response.get("error", result.stderr.strip() or "selector failed"))
    if response.get("schema") != "contextfish.select.v1":
        raise ValueError("selector protocol version mismatch")
    return response
