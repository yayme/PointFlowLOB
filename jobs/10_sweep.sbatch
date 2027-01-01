#!/bin/bash
#SBATCH --job-name=lobpf-zd
#SBATCH --partition=gpu3090,gpuTitan,gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/zd-%A_%a.out
# Run A: does hiding the tau=0 bit during training stop the rollout drift?
#
# eval/drift.py showed p0 climbing from its calibrated 0.3625 to 0.5345 along a chain as
# the context fills with generated events. If the feedback runs through the tau = 0 bit
# the kind head reads, dropping that bit during training should flatten the climb. One
# array task per dropout value so the three are directly comparable.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
Z=(0.0 0.3 0.6)
z=${Z[$SLURM_ARRAY_TASK_ID]}
TRAIN=$(python -c "print(' '.join(f'2024-03-{d:02d}' for d in range(1,21)))")
python -m lobpf.train --train $TRAIN --val 2024-03-21 2024-03-22 \
  --steps 40000 --batch 256 --d-model 256 --n-layer 8 \
  --zero-dropout "$z" --out "pf_zd$z.pt"
python -m lobpf.eval.drift --ckpt "artifacts/pf_zd$z.pt" \
  --test 2024-03-23 --chains 64 --n-new 4000 --flow-steps 16
