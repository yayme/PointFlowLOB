"""Randomised PIT for the time head: is the whole distribution calibrated, or just p0?

The atom was already shown to be calibrated -- mean predicted p0 0.3625 against a
realised 0.3622. That is one number and it says nothing about the shape of the positive
part. The probability integral transform tests the whole thing at once.

For a *discrete* distribution the ordinary PIT is not uniform even when the model is
perfect, because the CDF jumps. The randomised version fixes it:

    U = P(T < tau) + V * P(T = tau),     V ~ Uniform(0, 1)

If the model's pmf is the one that generated the data, U is exactly Uniform(0, 1).
Any departure is miscalibration, and the *shape* of the departure says which way: mass
piled near 0 means the model puts too little probability on the small values it saw,
a hump in the middle means it is over-dispersed, and a U shape means under-dispersed.

The tau = 0 bin matters here. Because the atom is 36% of the data, a model with the
right atom produces a thick uniform band in U over [0, p0) from the ties alone, and that
band is what makes the test informative rather than dominated by the tail.

    python -m lobpf.eval.calibration --ckpt artifacts/pointflow.pt --test 2024-03-05
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import torch
from torch.utils.data import DataLoader

from lobpf.data.dataset import EventWindows, day_start_indices, load_days
from lobpf.models.pointflow import PointFlow
from lobpf.train import pick_device

N_BINS = 20


@torch.no_grad()
def pit(model, loader, device, max_batches: int, seed: int = 0) -> np.ndarray:
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.to(device) for k, v in b.items()}
        h = model.encoder(b)[:, :-1]
        tau = b["tau"][:, 1:]
        below = model.time.cdf_below(h, tau)
        at = model.time.log_prob(h, tau).exp()
        v = torch.rand(at.shape, generator=g).to(device)
        out.append((below + v * at).flatten().cpu())
    return torch.cat(out).numpy()


def report(u: np.ndarray) -> str:
    counts, _ = np.histogram(u, bins=N_BINS, range=(0, 1))
    frac = counts / counts.sum()
    expect = 1.0 / N_BINS
    # Chi-square against uniform, as a single number to go with the shape.
    chi2 = float(((counts - counts.sum() * expect) ** 2 / (counts.sum() * expect)).sum())

    L = [f"randomised PIT over {u.size:,} held-out events, {N_BINS} bins",
         f"  expected per bin {expect:.4f}",
         f"  mean {u.mean():.4f} (0.5 if calibrated)   "
         f"std {u.std():.4f} (0.2887 if calibrated)",
         f"  max |deviation| {np.abs(frac - expect).max():.4f}",
         f"  chi-square {chi2:,.0f} on {N_BINS - 1} df", ""]
    for i, f in enumerate(frac):
        lo, hi = i / N_BINS, (i + 1) / N_BINS
        bar = "#" * int(round(f / expect * 30))
        L.append(f"  [{lo:.2f},{hi:.2f})  {f:.4f}  {bar}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--ckpt", default="artifacts/pointflow.pt")
    ap.add_argument("--test", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--n-ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batches", type=int, default=120)
    ap.add_argument("--stride", type=int, default=997)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    model = PointFlow.load(a.ckpt, map_location=device).to(device)
    ev = load_days(a.symbol, a.test)
    ds = EventWindows(ev, model.norm, n_ctx=a.n_ctx, stride=a.stride,
                      day_starts=day_start_indices(a.symbol, a.test))
    ld = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                    generator=torch.Generator().manual_seed(0))
    print(report(pit(model, ld, device, a.batches)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
