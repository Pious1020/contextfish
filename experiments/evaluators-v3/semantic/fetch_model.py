"""Fetch and verify the pinned, local-only cross-encoder artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "model-manifest.json"
FILES = [
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    target = Path(os.environ.get(
        "CONTEXTFISH_SEMANTIC_MODEL_DIR",
        "/tmp/contextfish-semantic-v3/model",
    )).resolve()
    snapshot_download(
        repo_id=manifest["model_id"],
        revision=manifest["revision"],
        local_dir=target,
        allow_patterns=FILES,
    )
    observed = {}
    for name in FILES:
        path = target / name
        if not path.is_file():
            raise FileNotFoundError(f"pinned model file is missing: {path}")
        observed[name] = {"sha256": sha256(path), "size": path.stat().st_size}
        expected = manifest["files"][name]
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"size mismatch for {name}: {path.stat().st_size} != {expected['size']}")
        if expected["sha256"] and observed[name]["sha256"] != expected["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")

    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "bert" or config.get("architectures") != ["BertForSequenceClassification"]:
        raise ValueError("unexpected architecture in pinned model configuration")
    if "auto_map" in config:
        raise ValueError("refusing a model configuration that requires remote custom code")
    print(json.dumps({
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "directory": str(target),
        "trust_remote_code": False,
        "files": observed,
        "total_bytes": sum(item["size"] for item in observed.values()),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
