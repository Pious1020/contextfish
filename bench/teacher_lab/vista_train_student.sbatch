#!/bin/bash
#SBATCH --job-name=contextfish-student
#SBATCH --partition=gh-dev
#SBATCH --account=IRI25015
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=student-training-%j.log
set -euo pipefail
project_root="${SLURM_SUBMIT_DIR:?Slurm allocation required}"
source_root="$project_root/student-source-v1"
output_root="$project_root/results/student-training-$SLURM_JOB_ID"
runtime_root="$(mktemp -d /tmp/contextfish-student-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
module load gcc/13.2.0
module load python3/3.11.8
export PIP_CACHE_DIR="$runtime_root/pip-cache" PYTHONPATH="$source_root" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m venv "$runtime_root/venv"
python_bin="$runtime_root/venv/bin/python"
"$python_bin" -m pip install --disable-pip-version-check numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 joblib==1.6.0 threadpoolctl==3.6.0 pytest==8.3.5 > "$project_root/student-setup-$SLURM_JOB_ID.log" 2>&1
"$python_bin" -m pytest -q "$source_root/tests/test_teacher_student.py"
"$python_bin" "$source_root/bench/teacher_lab/train_student.py" --inputs "$project_root" --repository-map "$source_root/repository-map.json" --output "$output_root" --workers 8
"$python_bin" -m pip freeze > "$output_root/environment.txt"
