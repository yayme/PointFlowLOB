# Cluster runbook

Submit in this order. Everything assumes the repo root is the submit directory.

```bash
mkdir -p logs
sbatch jobs/00_data.sbatch                 # ~1h, CPU. Everything else needs it.
sbatch jobs/40_baselines.sbatch            # CPU, run alongside the GPU work
sbatch jobs/10_sweep.sbatch                # Run A: the three zero-dropout values
sbatch jobs/20_ablations.sbatch            # DDPM, and time-folded-in at scale
sbatch jobs/30_eval.sbatch pf_zd0.3.pt     # after a run finishes
```

`squeue -u $USER` to watch, `logs/` for output.

## Cluster notes

This site does not schedule memory: `sinfo` reports 1 MB on every node and the
partition has `SelectTypeParameters=NONE`. Any `#SBATCH --mem=` above 1 MB is
rejected with "Memory specification can not be satisfied", so these scripts request
none and take whatever the node has.

GPU partitions in preference order: `gpu4090` (RTX 4090, 24 GB), `gpu3090` (24 GB),
`gpu` (mixed), `gpuTitan` (TITAN V, 12 GB). The fastest cards on the cluster are the
RTX 6000 Ada nodes, 48 GB, on `anode26-28` in the `long` partition only -- to use one,
submit with `--partition=long --gres=gpu:rtx6000a:1`.

Run A is the one that matters. Compare the three drift tables at the end of
`logs/zd-*_*.out`: if `p0` stays near 0.36 out to step 4000 for a non-zero dropout,
the tie cascade runs through the `tau = 0` bit and there is a fix. If it climbs
regardless, the drift is in the encoder's own representation and needs free-running
finetuning instead.
