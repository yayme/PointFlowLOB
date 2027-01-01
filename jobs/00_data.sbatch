#!/bin/bash
#SBATCH --job-name=lobpf-data
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/data-%j.out
# Download and build one month of LINKUSDT. No GPU: this is network and pandas.
# bookTicker retires after 2024-03-30, so March 2024 is the last complete month.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
DATES=$(python -c "print(' '.join(f'2024-03-{d:02d}' for d in range(1,31)))")
python -m lobpf.data.download --symbol LINKUSDT --start 2024-03-01 --end 2024-03-30
python -m lobpf.data.build_stream --symbol LINKUSDT --dates $DATES
echo "built: $(ls data/processed/LINKUSDT | wc -l) days"
