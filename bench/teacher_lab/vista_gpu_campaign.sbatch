#!/bin/bash
#SBATCH --job-name=contextfish-gpu-teachers
#SBATCH --partition=gh-dev
#SBATCH --account=IRI25015
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=gpu-teachers-%j.log
set -euo pipefail
project_root="${SLURM_SUBMIT_DIR:?Run through Slurm from the project folder}"
source_root="$project_root/teacher-lab-source-v4"
output_root="$project_root/results/gpu-teachers-$SLURM_JOB_ID"
mkdir -p "$output_root"
module load gcc/13.2.0
module load python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-gpu-campaign-XXXXXXXX)"
printf '%s\n' "$runtime_root" > "$output_root/runtime-path.txt"
export HF_HOME="$runtime_root/huggingface" PIP_CACHE_DIR="$runtime_root/pip-cache"
export PYTHONPATH="$source_root" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
old_runtime="$(cat "$project_root/results/teacher-lab-gpu-v1/runtime-path.txt")"
if test -x "$old_runtime/venv/bin/python" && test -d "$old_runtime/huggingface/hub"; then
    cp -al "$old_runtime/venv" "$runtime_root/venv"
    mkdir -p "$HF_HOME"
    cp -al "$old_runtime/huggingface/hub" "$HF_HOME/hub"
    printf '%s\n' reused-node-cache > "$output_root/setup.txt"
else
    python3 -m venv "$runtime_root/venv"
    python_bin="$runtime_root/venv/bin/python"
    "$python_bin" -m pip install --disable-pip-version-check -r "$source_root/bench/teacher_lab/requirements.txt" > "$output_root/install-cpu.log" 2>&1
    "$python_bin" -m pip install --disable-pip-version-check torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130 > "$output_root/install-torch.log" 2>&1
    "$python_bin" -m pip install --disable-pip-version-check transformers==5.3.0 peft==0.18.1 accelerate==1.12.0 > "$output_root/install-model.log" 2>&1
fi
python_bin="$runtime_root/venv/bin/python"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$output_root/hardware.csv"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$output_root/gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
"$python_bin" "$source_root/bench/teacher_lab/local_judge.py" --comparisons "$project_root/results/teacher-lab-gpu-v1/cpu" --upstream "$source_root/upstream" --output "$output_root/checkpoint-judge" --batch-size 24 --resume-from "$project_root/results/teacher-lab-gpu-v1/gpu-judge" &
checkpoint_pid=$!
"$python_bin" "$source_root/bench/teacher_lab/local_judge.py" --comparisons "$project_root/results/public-rr-teachers-v2/comparison" --upstream "$source_root/upstream" --output "$output_root/public-judge" --batch-size 24 --resume-from "$project_root/results/public-rr-gpu-v1/judge" &
public_pid=$!
wait "$checkpoint_pid"
wait "$public_pid"
"$python_bin" -m pip freeze > "$output_root/environment.txt"
printf '%s\n' complete > "$output_root/status.txt"
rm -rf "$runtime_root"
