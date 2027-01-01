#!/bin/bash
#SBATCH --job-name=lobpf-eval
#SBATCH --partition=gpu3090,gpuTitan,gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=logs/eval-%j.out
# Score one checkpoint every way the project has. Pass it as the first argument:
#   sbatch jobs/30_eval.sbatch pf_zd0.3.pt
# Add pointflow or ablation_joint as the second argument; it defaults to pointflow.
# The last three read p0 and the time pmf, so they only apply to pointflow.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
CKPT="artifacts/${1:?pass a checkpoint filename}"
KIND="${2:-pointflow}"
TEST=$(python -c "print(' '.join(f'2024-03-{d:02d}' for d in range(23,31)))")
python -m lobpf.eval.model_eval --ckpt "$CKPT" --model "$KIND" --test $TEST \
  --chains 64 --n-new 4000 --flow-steps 16
if [ "$KIND" = "pointflow" ]; then
  python -m lobpf.eval.calibration --ckpt "$CKPT" --test $TEST --batches 300
  python -m lobpf.eval.ode_sweep   --ckpt "$CKPT" --test 2024-03-23 --batches 20
  python -m lobpf.eval.tstr        --ckpt "$CKPT" --test 2024-03-23 2024-03-24 \
    --chains 64 --n-new 4000
fi
