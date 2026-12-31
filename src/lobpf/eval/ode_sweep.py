"""Sample quality against the number of ODE solver steps.

Rectified flow is meant to produce near-straight paths, so a handful of Euler steps
should be enough and adding more should buy nothing. FlowLOB reports its best quality at
around ten. That is a claim about their data and their model, so this measures it here:
sample the size head at several step counts and compare the marginal to the real one.

If quality is flat from a small number of steps upward, the straightness claim holds and
the sampler is cheap. If it keeps improving, the paths are curved and the method is
costing more than advertised.

    python -m lobpf.eval.ode_sweep --ckpt artifacts/pointflow.pt --test 2024-03-05
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import torch
from torch.utils.data import DataLoader

from lobpf.data.dataset import EventWindows, day_start_indices, load_days
from lobpf.eval.distances import energy_distance, mmd_rbf
from lobpf.models.pointflow import PointFlow
from lobpf.train import pick_device
from scipy.stats import wasserstein_distance

STEPS = (1, 2, 4, 8, 16, 32, 64)


@torch.no_grad()
def sample_sizes(model, loader, device, n_steps: int, max_batches: int):
    """Teacher-forced contexts, so only the solver varies between rows of the table."""
    model.eval()
    got, real = [], []
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.to(device) for k, v in b.items()}
        h = model.encoder(b)[:, :-1]
        kind = b["kind"][:, 1:]
        x = model.mark.sample(h, kind, n_steps=n_steps).squeeze(-1)
        got.append(x.flatten().cpu())
        real.append(b["log_size"][:, 1:].flatten().cpu())
    nz = model.norm
    g = torch.cat(got).numpy() * nz.log_size_std + nz.log_size_mean
    r = torch.cat(real).numpy() * nz.log_size_std + nz.log_size_mean
    return g, r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--ckpt", default="artifacts/pointflow.pt")
    ap.add_argument("--test", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--n-ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--stride", type=int, default=997)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    model = PointFlow.load(a.ckpt, map_location=device).to(device)
    ev = load_days(a.symbol, a.test)
    ds = EventWindows(ev, model.norm, n_ctx=a.n_ctx, stride=a.stride,
                      day_starts=day_start_indices(a.symbol, a.test))

    print(f"| Euler steps | W1 | energy | MMD | mean | std |")
    print(f"|---|---|---|---|---|---|")
    for n in STEPS:
        ld = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(0))
        g, r = sample_sizes(model, ld, device, n, a.batches)
        sub = lambda x: x[np.random.default_rng(0).choice(x.size, min(40_000, x.size), replace=False)]
        print(f"| {n} | {wasserstein_distance(sub(g), sub(r)):.4f} | "
              f"{energy_distance(r, g, seed=0):.5f} | {mmd_rbf(r, g, seed=0):.5f} | "
              f"{g.mean():.3f} | {g.std():.3f} |")
    print(f"\nreal: mean {r.mean():.3f}  std {r.std():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
