"""Create a complete content-addressed Slurm input, including original licenses."""
from hashlib import sha256
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def stage():
    files = {}
    for directory in ("src/contextfish/neural", "bench/neural"):
        for path in (ROOT / directory).glob("*.py"):
            files[path.relative_to(ROOT).as_posix()] = path
    for name in ("src/contextfish/__init__.py", "bench/neural/partitions/lock.json", "bench/neural/overnight.sbatch"):
        files[name] = ROOT / name
    for name, relative in {
        "corpus.jsonl": "frozen-source-corpus-v3/corpus.jsonl",
        "corpus-manifest.json": "frozen-source-corpus-v3/manifest.json",
        "tokenizer.json": "representation-broad-learning-curve-v3/tokenizer.json",
        "previous-expansion-plan.json": "source-expansion-shards-v3/plan.json",
    }.items():
        files["data/" + name] = ROOT / "runs/neural" / relative
    for directory in ("source-body-shards-v3", "source-corpus-v2", "source-expansion-shards-v3"):
        base = ROOT / "runs/neural" / directory
        for path in base.rglob("*"):
            if path.is_file() and "licenses" in path.relative_to(base).parts:
                files["data/source-licenses/" + directory + "/" + path.relative_to(base).as_posix()] = path
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())}
    identity = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest = {"schema": "contextfish.immutable-overnight-source-job.v1", "identity": identity,
                "files": hashes, "parameters": 4_640_070, "network_workers": 4,
                "additional_repository_targets": {"train": 128, "validation": 32},
                "actual_training_source_token_ceiling": 50_000_000, "seeds": [317, 811], "epochs_each": 3,
                "maximum_results_and_runtime_bytes": 10 << 30,
                "training_target": "source representation and weak logged-search relevance; no causal outcome labels",
                "license_artifacts": sum(name.startswith("data/source-licenses/") for name in files)}
    output = ROOT / "runs/neural" / ("overnight-stage-" + identity[:12])
    output.mkdir(exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    archive = output / "source.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        for name, path in sorted(files.items()):
            stream.add(path, arcname=name, recursive=False)
        stream.add(output / "manifest.json", arcname="manifest.json", recursive=False)
    record = {"identity": identity, "archive": str(archive.relative_to(ROOT)),
              "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
              "remote_root": "/home1/11613/archishman770/run_ext_mega/contextfish/neural-overnight-" + identity[:12]}
    (ROOT / "runs/neural/overnight-stage-latest.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    print(json.dumps(stage()))
