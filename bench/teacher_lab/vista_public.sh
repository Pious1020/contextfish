#!/bin/bash
set -euo pipefail
project_root="${1:?project}"
output_root="${2:?output}"
source_root="$project_root/teacher-lab-source-v3"
test -n "${SLURM_JOB_ID:?requires a compute allocation}"
mkdir -p "$output_root"
module load gcc/13.2.0
module load python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-public-teachers-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
export PIP_CACHE_DIR="$runtime_root/pip-cache" PYTHONPATH="$source_root"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m venv "$runtime_root/venv"
python_bin="$runtime_root/venv/bin/python"
"$python_bin" -m pip install --disable-pip-version-check -r "$source_root/bench/teacher_lab/requirements.txt" pyarrow==21.0.0 > "$output_root/install.log" 2>&1
"$python_bin" "$source_root/bench/teacher_lab/public_rr.py" --source "$source_root" --output "$output_root/comparison" --lock "$source_root/bench/teacher_lab/public_rr.lock.json" --workers 24
"$python_bin" -m pip freeze > "$output_root/environment.txt"
