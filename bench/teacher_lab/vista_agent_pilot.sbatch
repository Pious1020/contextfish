#!/bin/bash
#SBATCH --job-name=contextfish-student-agents
#SBATCH --partition=gg
#SBATCH --account=IRI25015
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=student-agents-%j.log
set -euo pipefail
project_root="${SLURM_SUBMIT_DIR:?Slurm allocation required}"
source_root="${CONTEXTFISH_STUDENT_SOURCE:-$project_root/student-agent-source-v5}"
output_root="${CONTEXTFISH_STUDENT_OUTPUT:-$project_root/results/student-agents-$SLURM_JOB_ID}"
runtime_root="$(mktemp -d /tmp/contextfish-student-agents-env-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
module load gcc/13.2.0
module load python3/3.11.8
export PIP_CACHE_DIR="$runtime_root/pip-cache" PYTHONPATH="$source_root" PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$runtime_root/cache" TMPDIR="$runtime_root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CONTEXTFISH_OPENCODE="$project_root/tools/opencode-2.0.29-linux-arm64/opencode"
python3 -m venv "$runtime_root/venv"
python_bin="$runtime_root/venv/bin/python"
"$python_bin" -m pip install --disable-pip-version-check "$source_root[dev]" numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 joblib==1.6.0 threadpoolctl==3.6.0 virtualenv==20.35.3 > "$project_root/student-agents-setup-$SLURM_JOB_ID.log" 2>&1
"$python_bin" -m pytest -q "$source_root/tests/test_search_intent_selector.py" "$source_root/tests/test_student_selector.py" "$source_root/tests/test_teacher_student.py" "$source_root/tests/test_opencode_probe.py"
"$python_bin" -m bench.teacher_lab.agent_pilot --project "$project_root" --artifact "$source_root/model.joblib" --artifact-sha256 d58d3f12723327c1ebffaf412441b7b82ea88db083e708aba2bc32ac9c69a65b --output "$output_root" --query-gated "$@"
"$python_bin" -m pip freeze > "$output_root/environment.txt"
