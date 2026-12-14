#!/bin/bash
#SBATCH --job-name=moment
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --gpus=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

source ~/venvs/ml2/bin/activate
cd ~/ML_Project_2
python -u models/moment_frame_probe.py "$@"
