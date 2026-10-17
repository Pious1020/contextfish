#!/bin/bash
# Run only as a Slurm compute-node step, alongside the hosted-agent collector.
set -euo pipefail
project_root="${1:?project root required}"
test -n "${SLURM_JOB_ID:?requires an allocated compute node}"
module load gcc/13.2.0
module load python3/3.11.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
runtime_root="$(mktemp -d /tmp/contextfish-text-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
export PIP_CACHE_DIR="$runtime_root/pip-cache" XDG_CACHE_HOME="$runtime_root/cache" TMPDIR="$runtime_root"
source_root="$project_root/text-training-source-v1"
python3 -m venv "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check numpy==2.2.6 scipy==1.17.1 scikit-learn==1.7.2 pyarrow==21.0.0 joblib==1.6.0 threadpoolctl==3.6.0 pytest==8.3.5
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check 'https://download-r2.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl#sha256=680129efdeeec3db5da3f88ee5d28c1b1e103b774aef40f9d638e2cce8f8d8d8'
"$runtime_root/venv/bin/python" -m pytest -q "$source_root/tests/test_trajectory_choices.py" "$source_root/tests/test_text_choice_training.py"
"$runtime_root/venv/bin/python" "$source_root/bench/vista/train_text_choices.py" --project-root "$project_root" --parse-workers 64 --fit-workers 6 --fit-threads 0 --epochs 12
