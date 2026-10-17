#!/bin/bash
#SBATCH --job-name=contextfish-campaign
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=144
#SBATCH --time=02:00:00
#SBATCH --output=campaign-%j.log
set -euo pipefail
project_root="${SLURM_SUBMIT_DIR:?Must run through Slurm}"
module load gcc/13.2.0
module load python3/3.11.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
runtime_root="$(mktemp -d /tmp/contextfish-runtime-XXXXXXXX)"
trap 'rm -rf "$runtime_root"' EXIT
export PIP_CACHE_DIR="$runtime_root/pip-cache" XDG_CACHE_HOME="$runtime_root/cache" TMPDIR="$runtime_root"
python3 -m venv "$runtime_root/venv"
"$runtime_root/venv/bin/python" -m pip install --disable-pip-version-check "$project_root/campaign-source[dev]" numpy virtualenv
"$runtime_root/venv/bin/python" "$project_root/campaign-source/bench/vista/campaign.py" --project-root "$project_root"
