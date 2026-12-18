#!/bin/bash
# Train HALO on ./data/insider/ with the settings in config.py (use the Cluster batch).
# Submit from inside a run folder (e.g. ~/run_plain or ~/run_oversampled):   sbatch cluster/train.slurm
# Adjust the #SBATCH lines to your cluster (account / partition names, GPU type, time limit).
#SBATCH --job-name=halo-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION

# Python environment shared by both run folders (created once, see the setup steps)
VENV=~/halo/venv

set -euo pipefail
mkdir -p logs save
# module load python             # uncomment / change if your cluster uses modules
source "$VENV/bin/activate"

echo "Run folder: $(pwd)"
python -c "import torch; print('GPU available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -c "from config import HALOConfig as C; c=C(); print('model:', c.n_layer, 'layers,', c.n_embd, 'wide,', c.epoch, 'epochs, batch', c.batch_size, '| vocab', c.code_vocab_size, 'tags,', c.label_vocab_size, 'labels')"
python -c "import json; j=json.load(open('data/insider/halo_config.json')); print('dataset: oversample =', j.get('oversample'), '| records', j['records'])"

if [ -f save/halo_model ]; then
  echo "NOTE: save/halo_model exists - train_model.py will CONTINUE from it. Delete it to start fresh."
fi
python train_model.py
