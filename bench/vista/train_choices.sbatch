#!/bin/bash
#SBATCH --job-name=contextfish-train
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=144
#SBATCH --time=02:00:00
#SBATCH --output=training-%j.log
set -euo pipefail
project_root="${SLURM_SUBMIT_DIR:?Submit from remote Contextfish directory}"
module load gcc/13.2.0
module load python3/3.11.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
runtime_root="$(mktemp -d /tmp/contextfish-training-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
export PIP_CACHE_DIR="$runtime_root/pip-cache" XDG_CACHE_HOME="$runtime_root/cache" TMPDIR="$runtime_root"
python3 -m venv "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check numpy==2.2.6 pyarrow==21.0.0 scikit-learn==1.7.2 threadpoolctl==3.6.0 pytest==8.4.2
"$runtime_root/venv/bin/python" -m pytest -q "$project_root/training-source-v3/tests/test_trajectory_choices.py" "$project_root/training-source-v3/tests/test_training_choices.py" "$project_root/training-source-v3/tests/test_muse_choice_transfer.py"
resume_arguments=()
if [[ -n "${CONTEXTFISH_REUSE_RUN:-}" ]]; then resume_arguments=(--reuse-run "$CONTEXTFISH_REUSE_RUN"); fi
"$runtime_root/venv/bin/python" "$project_root/training-source-v3/bench/vista/train_choices.py" --project-root "$project_root" --parse-workers 96 --fit-workers 15 --fit-threads 0 "${resume_arguments[@]}"
"$runtime_root/venv/bin/python" "$project_root/training-source-v3/bench/vista/evaluate_muse_choices.py" --campaign "$project_root/results/campaign-1072981" --training "$project_root/results/training-$SLURM_JOB_ID"
