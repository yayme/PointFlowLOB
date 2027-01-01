#!/bin/bash
#SBATCH --job-name=lobpf-base
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/base-%j.out
# Classical baselines on the same split the model uses. CPU only, so it costs no GPU
# time and can run while the training array is queued.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
TRAIN=$(python -c "print(' '.join(f'2024-03-{d:02d}' for d in range(1,21)))")
TEST=$(python -c "print(' '.join(f'2024-03-{d:02d}' for d in range(23,31)))")
python -m lobpf.eval.report --train $TRAIN --test $TEST --check --beta-sweep
