"""Export pinned source trees and independent graders, never Git history/fixes."""
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]


def main(destination):
    plan = json.loads((ROOT / "bench/post-search-probe-plan.json").read_text())
    tasks = []
    with destination.open("xb") as writer, tarfile.open(fileobj=writer, mode="w:gz") as bundle:
        for task in plan["tasks"]:
            source = subprocess.check_output(["git", "-C", task["local_cache"], "archive", "--format=tar", task["base_commit"]])
            name = f"snapshots/{task['id']}.tar"
            entry = tarfile.TarInfo(name)
            entry.size = len(source)
            bundle.addfile(entry, io.BytesIO(source))
            grader = task["test_command"][1].split("/bench/", 1)[1]
            tasks.append({"id": task["id"], "base_commit": task["base_commit"],
                          "snapshot": name, "snapshot_sha256": sha256(source).hexdigest(),
                          "task": task["task"].split("\n\nEnvironment note:", 1)[0],
                          "grader": grader, "grader_args": task["test_command"][2:],
                          "protected_test_paths": task["protected_test_paths"],
                          "test_timeout_seconds": task["test_timeout_seconds"],
                          "split": "reused-development; not independent confirmation"})
        names = {"grade_more_itertools_1304.py", "grade_requests_1963.py", "grade_requests_2148.py", "grade_requests_2317.py", "grade_pytest_11143.py", "broad_eval/django/run_grader.py", "broad_eval/dataset/heldout-django.json", "broad_eval/dataset/index.json"}
        for name in sorted(names):
            bundle.add(ROOT / "bench" / name, arcname="graders/" + name, recursive=False)
        data = json.dumps({"schema": "contextfish.vista.inputs.v1", "tasks": tasks}, indent=2).encode()
        entry = tarfile.TarInfo("tasks.json")
        entry.size = len(data)
        bundle.addfile(entry, io.BytesIO(data))
    print(json.dumps({"path": str(destination), "bytes": destination.stat().st_size, "sha256": sha256(destination.read_bytes()).hexdigest(), "tasks": len(tasks)}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
