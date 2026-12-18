#!/bin/bash
# After training: score the model and generate the synthetic dataset (results/datasets/).
# Submit from the same run folder as training:   sbatch cluster/test.slurm
#SBATCH --job-name=halo-test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION

# Python environment shared by both run folders (created once, see the setup steps)
VENV=~/halo/venv

set -euo pipefail
mkdir -p logs
# module load python             # uncomment / change if your cluster uses modules
source "$VENV/bin/activate"

echo "Run folder: $(pwd)"
python test_model.py
