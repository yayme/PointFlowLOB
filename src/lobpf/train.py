"""Train PointFlow.

    python -m lobpf.train --train 2024-03-01 2024-03-02 2024-03-03 2024-03-04 \
                          --val 2024-03-05 --steps 20000

Training is counted in steps, not epochs. With 16M events and a stride of one there are
16M windows; an epoch is not a meaningful unit here and a step budget makes the ablation
comparisons in Phase 3 trivially controlled.
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import date
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from lobpf.data.dataset import EventWindows, Norm, day_start_indices, fit_norm, load_days
from lobpf.models.ablation_joint import AblationJoint
from lobpf.models.pointflow import PointFlow

MODELS = {"pointflow": PointFlow, "ablation_joint": AblationJoint}

CKPT = Path(__file__).resolve().parents[2] / "artifacts"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def build(symbol, days, norm, n_ctx, stride):
    ev = load_days(symbol, days)
    starts = day_start_indices(symbol, days)
    if norm is None:
        norm = fit_norm(ev)
    return EventWindows(ev, norm, n_ctx=n_ctx, stride=stride, day_starts=starts), norm


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int) -> dict[str, float]:
    model.eval()
    acc, n = {}, 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.to(device) for k, v in b.items()}
        for k, v in model.losses(b).items():
            acc[k] = acc.get(k, 0.0) + float(v)
        n += 1
    model.train()
    return {k: v / max(1, n) for k, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--train", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--val", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-ctx", type=int, default=128)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--flow-weight", type=float, default=1.0)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--model", default="pointflow", choices=sorted(MODELS))
    ap.add_argument("--mark-head", default="flow", choices=["flow", "ddpm"])
    ap.add_argument("--zero-dropout", type=float, default=0.0)
    ap.add_argument("--out", default="pointflow.pt")
    ap.add_argument("--fast-dev-run", action="store_true")
    a = ap.parse_args()

    if a.fast_dev_run:
        a.steps, a.eval_every, a.eval_batches, a.warmup = 3, 2, 2, 1

    device = pick_device(a.device)
    torch.manual_seed(0)

    tr, norm = build(a.symbol, a.train, None, a.n_ctx, a.stride)
    va, _ = build(a.symbol, a.val, norm, a.n_ctx, a.stride)
    print(f"device {device} | train windows {len(tr):,} | val windows {len(va):,}")

    sampler = RandomSampler(tr, replacement=True, num_samples=a.steps * a.batch)
    tl = DataLoader(tr, batch_size=a.batch, sampler=sampler, num_workers=0, drop_last=True)
    vl = DataLoader(va, batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True)

    kw = dict(d_model=a.d_model, n_layer=a.n_layer, norm=norm)
    if a.model == "pointflow":
        kw.update(mark_head=a.mark_head, zero_dropout=a.zero_dropout)
    model = MODELS[a.model](**kw).to(device)
    print(f"parameters {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))

    CKPT.mkdir(exist_ok=True)
    best, t0 = float("inf"), time.time()
    for step, b in enumerate(tl, start=1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        b = {k: v.to(device) for k, v in b.items()}
        out = model.losses(b, flow_weight=a.flow_weight)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(model, vl, device, a.eval_batches)
            el = time.time() - t0
            parts = " ".join(f"{k.split('_')[1]} {v[k]:.4f}"
                             for k in ("nll_time", "nll_kind", "nll_move") if k in v)
            print(f"step {step:>6}/{a.steps}  {el/60:5.1f}m  "
                  f"train {float(out['loss']):.4f}  "
                  f"val nll_total {v['nll_total']:.4f} ({parts})  "
                  f"flow {v['flow_mse']:.4f}", flush=True)
            # Checkpoint on the total training objective, not nll_total: the ablation's
            # nll_total omits time entirely, so selecting on it would ignore the head
            # that the comparison is about.
            score = v["nll_total"] + v["flow_mse"]
            if score < best:
                best = score
                model.save(CKPT / a.out)

    print(f"best val score {best:.4f} -> {CKPT / a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
