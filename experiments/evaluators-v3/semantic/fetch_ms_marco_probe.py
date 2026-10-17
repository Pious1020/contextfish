"""Fetch a second, generic passage-ranking cross-encoder probe.

This probe is separate from the StaQC code-trained model. It uses a pinned
official sentence-transformers model snapshot and never enables remote code.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
OUT = Path(os.environ.get("CONTEXTFISH_MSMARCO_MODEL_DIR", "/tmp/contextfish-semantic-v3/model-msmarco"))
FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json", "vocab.txt")


def main() -> None:
    from huggingface_hub import model_info

    info = model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError(f"resolved revision mismatch: {info.sha}")
    license_name = info.card_data.license if info.card_data else None
    if license_name != "apache-2.0":
        raise RuntimeError(f"unexpected declared license: {license_name}")
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=OUT, allow_patterns=list(FILES))
    file_manifest = {}
    for name in FILES:
        path = OUT / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        size = path.stat().st_size
        file_manifest[name] = {"sha256": digest, "size": size}
    import json as _json

    config = _json.loads((OUT / "config.json").read_text())
    if config.get("auto_map"):
        raise RuntimeError("custom auto_map is disallowed for this experiment")
    result = {
        "schema": "contextfish.semantic-model-manifest.v1",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "license_declared_by_model_card": license_name,
        "model_card_url": f"https://huggingface.co/{MODEL_ID}/tree/{REVISION}",
        "base_model": "microsoft/MiniLM-L12-H384-uncased",
        "training_data_claimed_by_model_card": "MS MARCO passage ranking",
        "runtime": "Transformers AutoModelForSequenceClassification, PyTorch CPU",
        "trust_remote_code": False,
        "inference_network_access": False,
        "files": file_manifest,
        "license_note": "The official cross-encoder model card declares Apache-2.0. It is trained for MS MARCO passage ranking, not code retrieval; this is an out-of-domain probe.",
    }
    target = Path(__file__).resolve().parent / "msmarco-probe-manifest.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"model_dir": str(OUT), "manifest": str(target),
                      "total_bytes": sum(item["size"] for item in file_manifest.values())}, indent=2))


if __name__ == "__main__":
    main()
