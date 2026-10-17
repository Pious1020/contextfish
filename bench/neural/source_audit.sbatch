#!/bin/bash
#SBATCH --job-name=contextfish-source-audit
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00
#SBATCH --output=neural-source-audit-%j.log
set -euo pipefail
project_root=/home1/11613/archishman770/run_ext_mega/contextfish
source_root="${CONTEXTFISH_NEURAL_SOURCE:?Immutable source directory required}"
module load gcc/13.2.0
module load python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-neural-audit-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$source_root" PIP_CACHE_DIR="$runtime_root/pip" TMPDIR="$runtime_root"
python3 -m venv "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check pyarrow==21.0.0
"$runtime_root/venv/bin/python" -m bench.neural.audit_sources \
  --cache "$project_root/datasets/swe-agent-68195a145086" \
  --lock "$source_root/trajectories.lock.json" --issues "$source_root/issues.jsonl" \
  --output "$project_root/results/neural-source-audit-$SLURM_JOB_ID" \
  --limit "${CONTEXTFISH_AUDIT_LIMIT:-200}" --mode "${CONTEXTFISH_AUDIT_MODE:-prefix}" \
  --traces-per-issue 2 --partitions "$source_root/partitions.json"
