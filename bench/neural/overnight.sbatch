#!/bin/bash
#SBATCH --job-name=contextfish-source-overnight
#SBATCH --partition=gg
#SBATCH --account=IRI25015
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=144
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --output=neural-overnight-%j.log
set -euo pipefail
umask 077
project_root=/home1/11613/archishman770/run_ext_mega/contextfish
source_root="${CONTEXTFISH_NEURAL_SOURCE:?Immutable source directory required}"
result_root="$project_root/results/neural-overnight-$SLURM_JOB_ID"
module load gcc/15.1.0 python3/3.11.8
runtime_root="$(mktemp -d /tmp/contextfish-neural-overnight-XXXXXXXX)"
mkdir -p "$result_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$source_root/src:$source_root" PIP_CACHE_DIR="$runtime_root/pip" TMPDIR="$runtime_root"
worker_pid=""
monitor_pid=""
cleanup() {
  result_code=$?
  if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; fi
  printf '%s\n' "$result_code" > "$result_root/batch-exit-code.txt"
  if [ -f "$result_root/worker.log" ]; then gzip -f "$result_root/worker.log"; fi
  rm -rf "$runtime_root"
}
trap cleanup EXIT
trap 'printf "Slurm time limit approaching; periodic recovery and completed epoch checkpoints remain on persistent storage\n" >> "$result_root/scheduler-events.log"' USR1
python3 -m venv --system-site-packages "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check tokenizers==0.23.3 tiktoken==0.12.0
"$runtime_root/venv/bin/python" -m pip freeze > "$result_root/requirements.lock.txt"
"$runtime_root/venv/bin/python" -u -m bench.neural.overnight --source "$source_root" --output "$result_root/work" > "$result_root/worker.log" 2>&1 &
worker_pid=$!
# Hard retention limit covers this job's persistent results and disposable files.
(
  while kill -0 "$worker_pid" 2>/dev/null; do
    retained=$(du -s -B1 "$result_root" "$runtime_root" | awk '{total+=$1} END {print total}')
    if [ "$retained" -gt 10737418240 ]; then
      printf 'Retention ceiling exceeded: %s bytes\n' "$retained" > "$result_root/retention-stop.txt"
      pkill -TERM -P "$worker_pid" || true
      kill -TERM "$worker_pid" || true
      exit 0
    fi
    sleep 30
  done
) &
monitor_pid=$!
while true; do
  if wait "$worker_pid"; then
    exit 0
  else
    worker_code=$?
    # A scheduler USR1 interrupts Bash wait; it does not finish the worker.
    if ! kill -0 "$worker_pid" 2>/dev/null; then exit "$worker_code"; fi
  fi
done
