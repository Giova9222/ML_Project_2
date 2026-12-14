#!/bin/bash
#SBATCH --job-name=window
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

source ~/venvs/ml2/bin/activate
export PATH=$HOME/venvs/ml2/lib/python3.9/site-packages/nvidia/cuda_nvcc/bin:$PATH
cd ~/ML_Project_2
python -u models/window_transformer.py "$@"
