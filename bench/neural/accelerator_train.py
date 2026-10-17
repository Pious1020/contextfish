"""Fail-closed single-GPU representation fit with hardware/utilization evidence."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import torch

from bench.neural.train import train


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / "manifest.json").read_text())
    for path, expected in manifest["files"].items():
        if sha256((source / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Immutable GPU job source/data hash mismatch: " + path)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA fit was requested; CPU fallback is forbidden")
    expected_torch = os.environ.get("CONTEXTFISH_EXPECTED_TORCH")
    if expected_torch and str(torch.__version__) != expected_torch:
        raise RuntimeError("Allocated GPU runtime differs from the frozen requested PyTorch version")
    runtime = {"torch":str(torch.__version__), "cuda":torch.version.cuda,
               "gpu":torch.cuda.get_device_name(), "capability":list(torch.cuda.get_device_capability()),
               "architecture":platform.machine(),"threads":torch.get_num_threads(),
               "source_identity":manifest["identity"], "requested_training_device":"cuda",
               "expected_torch":expected_torch,
               "note":"Actual allocated-node runtime recorded; local FP32 reference uses PyTorch 2.8.0; export parity required"}
    (output / "runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    # Explicit device computation before the full fit; no import-only GPU claim.
    start = time.perf_counter()
    a = torch.randn(256,256,device="cuda",requires_grad=True)
    a.square().mean().backward()
    torch.cuda.synchronize()
    runtime["device_forward_backward_seconds"] = time.perf_counter()-start
    (output / "runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    trained = train(source / "data/corpus.jsonl", output / "fit", epochs=3, batch_size=8, seed=317,
                    device="cuda", tokenizer_path=source / "data/tokenizer.json")
    (output / "completed.json").write_text(json.dumps({"status":"source representation fit completed; utility heads unrefined",
        "model_sha256":trained["manifest"]["model_sha256"],"parameters":trained["manifest"]["parameters"],
        "updates":trained["manifest"]["updates"],"runtime":runtime},indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.source,args.output)
