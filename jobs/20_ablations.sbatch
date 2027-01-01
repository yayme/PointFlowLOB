#!/bin/bash
#SBATCH --job-name=lobpf-abl
#SBATCH --partition=gpu3090,gpuTitan,gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/abl-%A_%a.out
# Task 0: DDPM instead of rectified flow on the same trunk -- does Jane Street's
#         divergence finding reproduce here?
# Task 1: time folded into the flow head, at this scale -- does the Phase 3 result,
#         which went against the thesis on a 1.1M model, survive capacity?
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
TRAIN=$(python -c "print(' '.join(f'2024-03-{d:02d}' for d in range(1,21)))")
COMMON="--train $TRAIN --val 2024-03-21 2024-03-22 --steps 40000 --batch 256 --d-model 256 --n-layer 8"
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python -m lobpf.train $COMMON --mark-head ddpm --out pf_ddpm.pt
else
  python -m lobpf.train $COMMON --model ablation_joint --out abl_scaled.pt
fi
