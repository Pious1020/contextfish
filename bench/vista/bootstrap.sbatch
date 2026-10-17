#!/bin/bash
#SBATCH --job-name=contextfish-setup
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:15:00
#SBATCH --output=setup-%j.log
set -euo pipefail

# Submit from psv/contextfish; choose allocation with sbatch -A PROJECT.
project_root="${SLURM_SUBMIT_DIR:?Must run through Slurm}"
test -f "$project_root/source/bench/vista/bootstrap.py"
module load gcc/13.2.0
module load python3/3.11.8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$project_root/source/bench/vista/bootstrap.py" --project-root "$project_root"
