"""Register hash-pinned research evaluators without changing frozen src files.

This is an experimental benchmark adapter, not a new public CLI plugin API.
Every extension is recorded separately from the unchanged package fingerprint.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def register(registry_path):
    import contextfish.evaluation as evaluation

    registry = json.loads(Path(registry_path).read_text())
    metadata = []
    for entry in registry["evaluators"]:
        name, path = entry["name"], Path(entry["module_path"]).resolve()
        if name in evaluation.EVALUATORS or not name.replace("_", "").isalnum():
            raise ValueError(f"invalid/duplicate extension: {name}")
        if digest(path) != entry["module_sha256"]:
            raise ValueError(f"experimental source hash changed: {path}")
        manifest_path = Path(entry["manifest_path"]).resolve()
        if digest(manifest_path) != entry["manifest_sha256"]:
            raise ValueError(f"experimental manifest hash changed: {manifest_path}")
        for asset, expected in entry.get("runtime_assets_sha256", {}).items():
            if digest(asset) != expected:
                raise ValueError(f"experimental runtime asset changed: {asset}")
        module_name = f"contextfish.evaluator_{name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load evaluator: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        original = module.evaluate

        def wrapped(index, task, diagnostics, retrieved, _call=original, _entry=deepcopy(entry)):
            result = _call(index, task, diagnostics, retrieved)
            prior = deepcopy(result.get("scorer", {}))
            result["scorer"] = {
                **prior, "name": _entry["name"], "version": _entry["version"],
                "experimental_source_sha256": _entry["module_sha256"],
                "experimental_manifest_sha256": _entry["manifest_sha256"],
                "base_scorer": prior,
            }
            return result

        module.evaluate = wrapped
        evaluation.EVALUATORS = (*evaluation.EVALUATORS, name)
        metadata.append({k: entry[k] for k in ("name", "version", "module_sha256", "manifest_sha256")})
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--runner-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    extensions = register(args.registry)
    from contextfish import benchmark

    original_versions = benchmark._pipeline_versions

    def versions():
        return {
            **original_versions(), "experimental_evaluators": extensions,
            "experimental_adapter_sha256": digest(__file__),
            "experimental_registry_sha256": digest(args.registry),
        }

    benchmark._pipeline_versions = versions
    result = benchmark.run_benchmark(args.manifest, args.runner_config, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
