#!/bin/bash
set -euo pipefail
project_root="${1:?project}"
output_root="${2:?output}"
source_root="$project_root/teacher-lab-source-v3"
module load gcc/13.2.0
module load python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-public-gpu-XXXXXXXX)"
export HF_HOME="$runtime_root/huggingface" PYTHONPATH="$source_root" PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$output_root"
printf '%s\n' "$runtime_root" > "$output_root/runtime-path.txt"
original_runtime="$(cat "$project_root/results/teacher-lab-gpu-v1/runtime-path.txt")"
# Node-local hardlinks reuse installed wheels and pinned weights. Each runtime
# owns its directory links, so the earlier job can remove its cache safely.
cp -al "$original_runtime/venv" "$runtime_root/venv"
mkdir -p "$HF_HOME"
cp -al "$original_runtime/huggingface/hub" "$HF_HOME/hub"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$output_root/gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
deadline=$((SECONDS+1200))
while ! test -f "$project_root/results/public-rr-teachers-v2/comparison/summary.json"; do
    test "$SECONDS" -lt "$deadline" || { echo 'Public corpus preparation timed out'; exit 1; }
    sleep 5
done
"$runtime_root/venv/bin/python" "$source_root/bench/teacher_lab/local_judge.py" --comparisons "$project_root/results/public-rr-teachers-v2/comparison" --upstream "$source_root/upstream" --output "$output_root/judge" --batch-size 24
"$runtime_root/venv/bin/python" -m pip freeze > "$output_root/environment.txt"
printf '%s\n' complete > "$output_root/status.txt"
rm -rf "$runtime_root"
