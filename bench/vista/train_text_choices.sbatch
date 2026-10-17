#!/bin/bash
# Standalone fallback when there is no long-lived collector allocation to share.
#SBATCH --job-name=contextfish-text-train
#SBATCH --partition=gg
#SBATCH --account=IRI25015
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=144
#SBATCH --time=02:00:00
#SBATCH --output=text-training-%j.log
set -euo pipefail
bash -l "${SLURM_SUBMIT_DIR:?}/text-training-source-v1/bench/vista/train_text_choices.sh" "$SLURM_SUBMIT_DIR"
