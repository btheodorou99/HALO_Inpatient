#!/bin/bash
# After test.slurm: evaluate the synthetic dataset (fidelity, utility, privacy). CPU only - no GPU needed.
# Submit from the same run folder as training/testing:   sbatch cluster/evaluate.slurm
#SBATCH --job-name=halo-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT

# Python environment shared by both run folders (created once, see the setup steps).
VENV=~/halo/venv

set -euo pipefail
mkdir -p logs
# module load python # Uncomment/change if your cluster uses modules.
source "$VENV/bin/activate"

echo "Run folder: $(pwd)"
if [ ! -f results/datasets/haloDataset.pkl ]; then
  echo "ERROR: results/datasets/haloDataset.pkl not found - run cluster/test.slurm first."
  exit 1
fi
python evaluate_insider.py
