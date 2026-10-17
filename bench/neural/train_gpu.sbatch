#!/bin/bash
#SBATCH --job-name=contextfish-neural-gpu
#SBATCH --partition=gh
#SBATCH --account=IRI25015
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:45:00
#SBATCH --output=neural-gpu-%j.log
set -euo pipefail
project_root=/home1/11613/archishman770/run_ext_mega/contextfish
source_root="${CONTEXTFISH_NEURAL_SOURCE:?Immutable source directory required}"
result_root="$project_root/results/neural-gpu-$SLURM_JOB_ID"
module load gcc/15.1.0 cuda/12.6 python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-neural-gpu-XXXXXXXX)"
monitor_pid=""
cleanup() {
  if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; fi
  rm -rf "$runtime_root"
}
trap cleanup EXIT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$source_root/src:$source_root" PIP_CACHE_DIR="$runtime_root/pip" TMPDIR="$runtime_root"
python3 -m venv --system-site-packages "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check tokenizers==0.23.3 tiktoken==0.12.0
mkdir -p "$result_root"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 > "$result_root/gpu-utilization.csv" &
monitor_pid=$!
"$runtime_root/venv/bin/python" -m bench.neural.accelerator_train --source "$source_root" --output "$result_root/training"
