"""Where does the free-running tie excess come from?

Teacher-forced, the atom head is calibrated: mean predicted p0 = 0.3625 against a
realised 0.3622 over 983,040 held-out events. Free-running, the same model emits 0.529.
The density is right and the loop is wrong, so the question is what the loop does.

The hypothesis is positive feedback. The kind head conditions on `tau = 0` and the
encoder sees it, so a generated tie makes the context look tie-heavy, which raises p0 for
the next event, which produces more ties. If that is what happens, mean p0 should *climb*
with the step index inside a chain rather than sitting flat at its calibrated value.

That is a falsifiable prediction and this script tests it: it records the model's own p0
at every step of a rollout and reports the trajectory. A flat trajectory would kill the
hypothesis and send the search elsewhere.

    python -m lobpf.eval.drift --ckpt artifacts/pointflow.pt --test 2024-03-05
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import torch

from lobpf.data.dataset import EventWindows, day_start_indices, load_days
from lobpf.models.pointflow import PointFlow
from lobpf.train import pick_device


@torch.no_grad()
def rollout_with_p0(model, seed, n_new, n_ctx, flow_steps):
    """Same loop as PointFlow.sample, but keeping p0 and the drawn tau at every step."""
    model.eval()
    cur = {k: v.clone() for k, v in seed.items()}
    p0_t, zero_t = [], []
    nz = model.norm

    for _ in range(n_new):
        h = model.encoder(cur)[:, -1]
        p0 = model.time.params(h)[0]
        tau = model.time.sample(h)
        kind = model.kind.sample(h, (tau == 0).float())
        move = model.price.sample(h, kind)
        size = model.mark.sample(h, kind, n_steps=flow_steps).squeeze(-1)

        p0_t.append(p0.cpu())
        zero_t.append((tau == 0).float().cpu())

        step = {
            "tau": tau, "kind": kind, "move": move, "log_size": size,
            "log_tau": (torch.log1p(tau) - nz.log_tau_mean) / nz.log_tau_std,
            "is_zero": (tau == 0).float(),
            "spread": cur["spread"][:, -1], "imb": cur["imb"][:, -1],
        }
        cur = {k: torch.cat([cur[k][:, -n_ctx + 1:], step[k].unsqueeze(1)], dim=1)
               for k in cur}

    return torch.stack(p0_t, 1).numpy(), torch.stack(zero_t, 1).numpy()


def tie_runs(zero: np.ndarray) -> dict[str, float]:
    """Length of consecutive runs of tau = 0, pooled over chains.

    A cascade does not only raise the tie *rate*, it lengthens tie *runs*. Comparing run
    lengths against the real stream separates 'too many ties' from 'ties arriving in
    clumps that are too long', which are different failures.
    """
    runs = []
    for row in zero:
        n = 0
        for v in row:
            if v > 0:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        if n:
            runs.append(n)
    r = np.array(runs) if runs else np.array([0])
    return {"mean_run": float(r.mean()), "p99_run": float(np.percentile(r, 99)),
            "max_run": float(r.max()), "n_runs": int(r.size)}


def real_tie_runs(tau: np.ndarray) -> dict[str, float]:
    return tie_runs((tau == 0).astype(float)[None, :])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--ckpt", default="artifacts/pointflow.pt")
    ap.add_argument("--test", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--chains", type=int, default=32)
    ap.add_argument("--n-new", type=int, default=2000)
    ap.add_argument("--n-ctx", type=int, default=128)
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--stride", type=int, default=997)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    model = PointFlow.load(a.ckpt, map_location=device).to(device)
    ev = load_days(a.symbol, a.test)
    ds = EventWindows(ev, model.norm, n_ctx=a.n_ctx, stride=a.stride,
                      day_starts=day_start_indices(a.symbol, a.test))

    g = torch.Generator().manual_seed(a.seed)
    idx = torch.randint(0, len(ds), (a.chains,), generator=g).tolist()
    seed_b = {k: torch.stack([ds[i][k] for i in idx]).to(device) for k in ds[0]}

    p0, zero = rollout_with_p0(model, seed_b, a.n_new, a.n_ctx, a.flow_steps)
    print(f"{a.chains} chains x {a.n_new} generated events\n")
    print("## Mean predicted p0 by position in the chain\n")
    print("  (teacher-forced calibration: predicted 0.3625, realised 0.3622)\n")
    edges = [0, 10, 50, 100, 250, 500, 1000, a.n_new]
    for lo, hi in zip(edges, edges[1:]):
        if hi > p0.shape[1]:
            break
        print(f"  steps {lo:>5}-{hi:<5}  mean p0 {p0[:, lo:hi].mean():.4f}   "
              f"realised tau=0 {zero[:, lo:hi].mean():.4f}")

    print("\n## Tie run lengths\n")
    gen = tie_runs(zero)
    rl = real_tie_runs(ev.tau_ms.to_numpy())
    print(f"  generated   mean {gen['mean_run']:.3f}  p99 {gen['p99_run']:.0f}  "
          f"max {gen['max_run']:.0f}  ({gen['n_runs']:,} runs)")
    print(f"  real        mean {rl['mean_run']:.3f}  p99 {rl['p99_run']:.0f}  "
          f"max {rl['max_run']:.0f}  ({rl['n_runs']:,} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
