"""Freeze source, train-only vocabulary, corpus and original license artifacts."""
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
    for name in ("src/contextfish/__init__.py", "bench/neural/partitions/lock.json", "bench/neural/train_gpu.sbatch"):
        files[name] = ROOT / name
    for path in (ROOT / "bench/neural").glob("*.sbatch"):
        files[path.relative_to(ROOT).as_posix()] = path
    for name, path in {"corpus.jsonl":"frozen-source-corpus-v3/corpus.jsonl", "tokenizer.json":"representation-broad-learning-curve-v3/tokenizer.json",
                       "corpus-manifest.json":"frozen-source-corpus-v3/manifest.json"}.items():
        files["data/" + name] = ROOT / "runs/neural" / path
    for name in ("source-body-shards-v3", "source-corpus-v2", "source-expansion-shards-v3"):
        directory = ROOT / "runs/neural" / name
        for path in directory.rglob("*"):
            if path.is_file() and "licenses" in path.relative_to(directory).parts:
                files["data/source-licenses/" + name + "/" + path.relative_to(directory).as_posix()] = path
    hashes = {name:sha256(path.read_bytes()).hexdigest() for name,path in sorted(files.items())}
    identity = sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    manifest = {"schema":"contextfish.immutable-gpu-job.v1", "identity":identity, "files":hashes, "parameters":4_640_070,
                "training_target":"source representation only; no outcome labels", "maximum_results_retention_bytes":2<<30,
                "license_artifacts":sum(name.startswith("data/source-licenses/") for name in files)}
    output = ROOT / "runs/neural" / ("gpu-stage-" + identity[:12])
    output.mkdir(exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    archive = output / "source.tgz"
    with tarfile.open(archive,"w:gz") as stream:
        for name,path in sorted(files.items()): stream.add(path,arcname=name,recursive=False)
        stream.add(output / "manifest.json",arcname="manifest.json")
    record = {"identity":identity,"archive":str(archive.relative_to(ROOT)),"archive_sha256":sha256(archive.read_bytes()).hexdigest(),
              "remote_root":"/home1/11613/archishman770/run_ext_mega/contextfish/neural-gpu-"+identity[:12]}
    (ROOT / "runs/neural/gpu-stage-latest.json").write_text(json.dumps(record,indent=2)+"\n")
    return record


if __name__ == "__main__":
    print(json.dumps(stage()))
