#!/bin/bash
#SBATCH --job-name=final
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

set -e
source ~/venvs/ml2/bin/activate
cd "$SLURM_SUBMIT_DIR"
python -u models/final_model.py "$@"
