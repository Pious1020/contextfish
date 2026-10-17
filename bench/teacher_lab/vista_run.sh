#!/bin/bash
# A separate Slurm step inside an existing allocation, never on the login CPU.
set -euo pipefail
project_root="${1:?project}"
output_root="${2:?output}"
source_root="$project_root/teacher-lab-source-v1"
mkdir -p "$output_root"
module load gcc/13.2.0
module load python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-teachers-XXXXXXXX)"
export PIP_CACHE_DIR="$runtime_root/pip-cache" HF_HOME="$runtime_root/huggingface"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$source_root"
printf '%s\n' "$runtime_root" > "$output_root/runtime-path.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$output_root/hardware.csv"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$output_root/gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
python3 -m venv "$runtime_root/venv"
python_bin="$runtime_root/venv/bin/python"
"$python_bin" -m pip install --disable-pip-version-check -r "$source_root/bench/teacher_lab/requirements.txt" > "$output_root/install-cpu.log" 2>&1
"$python_bin" "$source_root/bench/teacher_lab/vista_compare.py" --project "$project_root" --source "$source_root" --output "$output_root/cpu" --workers 8
"$python_bin" -m pip install --disable-pip-version-check torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130 > "$output_root/install-torch.log" 2>&1
"$python_bin" -m pip install --disable-pip-version-check transformers==5.3.0 peft==0.18.1 accelerate==1.12.0 > "$output_root/install-model.log" 2>&1
"$python_bin" - <<'PY' > "$output_root/cuda-check.json"
import json,torch
print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'available':torch.cuda.is_available(),
                  'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))
if not torch.cuda.is_available():
    raise RuntimeError('GPU required: refusing an accidental slow CPU fallback')
PY
"$python_bin" "$source_root/bench/teacher_lab/local_judge.py" --comparisons "$output_root/cpu" --upstream "$source_root/upstream" --output "$output_root/gpu-judge"
"$python_bin" -m pip freeze > "$output_root/environment.txt"
printf '%s\n' 'complete' > "$output_root/status.txt"
rm -rf "$runtime_root"
