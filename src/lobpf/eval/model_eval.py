"""Score a trained PointFlow against the Phase 1 baseline table.

Two measurements, and they answer different questions.

**Teacher-forced NLL** on the held-out days. Directly comparable to the baselines
because the time head is scored as a pmf over integer milliseconds, the same convention
`baselines/base.py` uses. This says how well the model predicts the next event given a
true history.

**Free-running rollout** stylised facts. The model generates its own history and the
result is measured with the same `stylized.measure` the baselines go through. This is
the harder test: a model can predict one step well and still drift into nonsense when
fed its own samples, and the burstiness and autocorrelation numbers are only meaningful
under free running.

Size is reported as a distance to the real marginal, not as a likelihood, because flow
matching does not give one cheaply. That decision is explained in `models/pointflow.py`.

    python -m lobpf.eval.model_eval --ckpt artifacts/pointflow.pt \
        --test 2024-03-05 2024-03-06 2024-03-07 2024-03-08 2024-03-09 2024-03-10
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lobpf.data.dataset import (EventWindows, MOVE_CLIP, day_start_indices, load_days)
from lobpf.baselines.base import Sample
from lobpf.eval.distances import mark_distances
from lobpf.eval.stylized import measure
from lobpf.models.ablation_joint import AblationJoint
from lobpf.models.pointflow import PointFlow

MODELS = {"pointflow": PointFlow, "ablation_joint": AblationJoint}
from lobpf.train import pick_device


@torch.no_grad()
def teacher_forced_nll(model, loader, device, max_batches: int) -> dict[str, float]:
    model.eval()
    acc, n = {}, 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.to(device) for k, v in b.items()}
        for k, v in model.losses(b).items():
            acc[k] = acc.get(k, 0.0) + float(v)
        n += 1
    return {k: v / max(1, n) for k, v in acc.items()}


@torch.no_grad()
def rollout(model, ds, device, n_chains: int, n_new: int, n_ctx: int,
            flow_steps: int, seed: int) -> dict[str, np.ndarray]:
    """Generate `n_chains` independent streams, each seeded by a real window.

    Chains are concatenated for the marginal statistics but the count statistics -- Fano
    and the autocorrelation -- are computed per chain and averaged, because gluing two
    chains end to end would invent a gap that neither of them contains.
    """
    model.eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(ds), (n_chains,), generator=g).tolist()
    seeds = [ds[i] for i in idx]
    batch = {k: torch.stack([s[k] for s in seeds]).to(device) for k in seeds[0]}
    out = model.sample(batch, n_new=n_new, n_ctx=n_ctx, flow_steps=flow_steps)
    return {k: v.cpu().numpy() for k, v in out.items()}


def measure_rollout(gen: dict[str, np.ndarray], norm) -> dict:
    """Per-chain stylised facts, averaged. Shapes are (n_chains, n_new)."""
    tau = gen["tau"]
    kind = gen["kind"].astype(np.int64)
    move = gen["move"].astype(np.int64) - MOVE_CLIP
    size = gen["log_size"] * norm.log_size_std + norm.log_size_mean

    per_chain = [measure(tau[c], kind[c], move[c], size[c]) for c in range(tau.shape[0])]
    # np.ndim of a dict is 0, so a shape test lets `measure`'s histogram dicts through.
    # Filter on the type instead.
    keys = [k for k, v in per_chain[0].items()
            if isinstance(v, (int, float, np.floating, np.integer))]
    agg = {k: float(np.mean([p[k] for p in per_chain])) for k in keys}
    agg["_flat"] = dict(tau=tau.ravel(), kind=kind.ravel(),
                        dmid=move.ravel(), log_size=size.ravel())
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--ckpt", default="artifacts/pointflow.pt")
    ap.add_argument("--model", default="pointflow", choices=sorted(MODELS))
    ap.add_argument("--test", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--n-ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--nll-batches", type=int, default=400)
    ap.add_argument("--chains", type=int, default=64)
    ap.add_argument("--n-new", type=int, default=4000)
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--stride", type=int, default=997)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    model = MODELS[a.model].load(a.ckpt, map_location=device).to(device)
    norm = model.norm

    ev = load_days(a.symbol, a.test)
    ds = EventWindows(ev, norm, n_ctx=a.n_ctx, stride=a.stride,
                      day_starts=day_start_indices(a.symbol, a.test))
    print(f"device {device} | test events {len(ev):,} | windows {len(ds):,}\n")

    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed))
    nll = teacher_forced_nll(model, loader, device, a.nll_batches)
    seen = min(a.nll_batches, len(ds) // a.batch) * a.batch * (a.n_ctx)
    print("## Teacher-forced held-out NLL (nats per event)\n")
    if "nll_time" in nll:
        print(f"  nll_time  {nll['nll_time']:.4f}   (shuffle 3.05, poisson 4.23, hawkes 3.03)")
    else:
        print("  nll_time  --       time lives in the flow head, which reports a density "
              "over a\n                     continuous line and assigns probability zero "
              "to every exact\n                     tie in the data. Not comparable with "
              "a pmf; see ablation_joint.py.")
    print(f"  nll_kind  {nll['nll_kind']:.4f}   (empirical marginal 1.30)")
    print(f"  nll_move  {nll['nll_move']:.4f}   (empirical marginal 0.4812)")
    print(f"  flow_mse  {nll['flow_mse']:.4f}   (not a likelihood, see pointflow.py)")
    print(f"  scored on ~{seen:,} predicted events\n")

    gen = rollout(model, ds, device, a.chains, a.n_new, a.n_ctx, a.flow_steps, a.seed)
    facts = measure_rollout(gen, norm)
    flat = facts.pop("_flat")

    print("## Free-running rollout, stylised facts "
          f"({a.chains} chains x {a.n_new} events)\n")
    for k in ("zero_gap_frac", "tau_median", "tau_p99", "fano_factor",
              "count_acf_lag1", "dmid_zero_frac", "cross_excitation", "log_size_std",
              "in_tie_group_frac"):
        if k in facts:
            print(f"  {k:<20} {facts[k]:.4f}")

    real = measure(ev.tau_ms.to_numpy(), ev.kind.to_numpy(),
                   ev.dmid_half_ticks.to_numpy(), ev.log_size.to_numpy())
    print("\n  real (held out):")
    for k in ("zero_gap_frac", "fano_factor", "count_acf_lag1", "cross_excitation"):
        print(f"  {k:<20} {float(real[k]):.4f}")

    d = mark_distances(
        Sample(ev.tau_ms.to_numpy(), ev.kind.to_numpy(),
               ev.dmid_half_ticks.to_numpy(), ev.log_size.to_numpy()),
        Sample(flat["tau"], flat["kind"], flat["dmid"], flat["log_size"]))
    print("\n## Distance to the real mark marginals\n")
    for k, v in d.items():
        print(f"  {k:<28} {v:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
