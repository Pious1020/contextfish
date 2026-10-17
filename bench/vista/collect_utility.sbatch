#!/bin/bash
#SBATCH --job-name=contextfish-utility-data
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=144
#SBATCH --time=02:00:00
#SBATCH --output=utility-%j.log
set -euo pipefail
project_root="${SLURM_SUBMIT_DIR:?Must run through Slurm}"
module load gcc/13.2.0
module load python3/3.11.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
runtime_root="$(mktemp -d /tmp/contextfish-utility-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
export PIP_CACHE_DIR="$runtime_root/pip-cache" XDG_CACHE_HOME="$runtime_root/cache" TMPDIR="$runtime_root"
export CONTEXTFISH_OPENCODE="$project_root/tools/opencode-2.0.29-linux-arm64/opencode"
source_root="$project_root/multimodel-source-v6"
python3 -m venv "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check "$source_root[dev]" numpy==2.2.6 virtualenv==20.35.3
"$runtime_root/venv/bin/python" -m pytest -q "$source_root/tests/test_train_utility.py" "$source_root/tests/test_utility_actions.py" "$source_root/tests/test_opencode_probe.py" "$source_root/tests/test_vista_campaign.py" "$source_root/tests/test_model_health.py"
"$runtime_root/venv/bin/python" "$source_root/bench/vista/collect_utility.py" --project-root "$project_root" "$@"
