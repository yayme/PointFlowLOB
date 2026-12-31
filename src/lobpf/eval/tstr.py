"""Train on synthetic, test on real.

Every other number in this project says how close the samples are to the data. None of
them says whether the samples are *useful*. The train-on-synthetic-test-on-real probe
does: fit a short-horizon mid-price direction classifier on generated events only, then
score it on real held-out events. If synthetic data carries the structure a predictor
needs, it transfers; if the model has learned the marginals and none of the dependence,
it will not.

Three numbers make the comparison readable:

* **majority** -- always predict the most common class. The floor.
* **TSTR** -- trained on the model's own output, tested on real. The thing being measured.
* **TRTR** -- trained on real, tested on real. The ceiling, since it is the same
  classifier with the same features on the same task with real training data.

TSTR between those two is the result, and where it sits between them is the score. The
classifier is deliberately a plain multinomial logistic regression: a weak model makes
the comparison about the data rather than about what a strong model could extract from
anything.

    python -m lobpf.eval.tstr --ckpt artifacts/pointflow.pt --test 2024-03-05 2024-03-06
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import torch

from lobpf.data.dataset import (EventWindows, MOVE_CLIP, N_KINDS, day_start_indices,
                                load_days)
from lobpf.models.pointflow import PointFlow
from lobpf.train import pick_device

WINDOW = 64        # events of history the classifier sees
HORIZON = 64       # events ahead whose summed mid move defines the label
N_CLASS = 3        # down, flat, up


def featurise(tau, kind, move, log_size, window=WINDOW, horizon=HORIZON, stride=8):
    """Summary features over a sliding window, and the sign of the next move sum.

    Hand-written summaries rather than the raw window: the point is to test whether the
    synthetic stream carries usable structure, not to let a big feature space memorise
    one of the two sources.
    """
    n = len(tau)
    starts = np.arange(0, n - window - horizon, stride)
    if starts.size == 0:
        return np.zeros((0, 14), np.float32), np.zeros(0, np.int64)

    X = np.zeros((starts.size, 14), np.float32)
    y = np.zeros(starts.size, np.int64)
    lt = np.log1p(np.maximum(tau, 0))

    for i, s in enumerate(starts):
        w = slice(s, s + window)
        k = kind[w]
        m = move[w].astype(np.float64)
        X[i, :N_KINDS] = [np.mean(k == c) for c in range(N_KINDS)]
        X[i, 5] = np.mean(tau[w] == 0)
        X[i, 6] = lt[w].mean()
        X[i, 7] = lt[w].std()
        X[i, 8] = m.sum()
        X[i, 9] = np.abs(m).mean()
        X[i, 10] = m[-1]
        X[i, 11] = log_size[w].mean()
        X[i, 12] = log_size[w].std()
        X[i, 13] = np.mean(k == 3) - np.mean(k == 4)      # buy minus sell pressure
        nxt = move[s + window: s + window + horizon].sum()
        y[i] = 1 if nxt == 0 else (2 if nxt > 0 else 0)
    return X, y


def fit_logreg(X, y, epochs=300, lr=0.1, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    Xt = torch.from_numpy((X - mu) / sd).float()
    yt = torch.from_numpy(y)
    w = torch.zeros(X.shape[1], N_CLASS, requires_grad=True)
    b = torch.zeros(N_CLASS, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ w + b, yt)
        loss.backward()
        return loss
    opt.step(closure)
    return (w.detach(), b.detach(), mu, sd)


def score(model, X, y):
    w, b, mu, sd = model
    p = (torch.from_numpy((X - mu) / sd).float() @ w + b).argmax(1).numpy()
    acc = float((p == y).mean())
    f1 = []
    for c in range(N_CLASS):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return acc, float(np.mean(f1))


@torch.no_grad()
def synth_stream(model, ds, device, chains, n_new, n_ctx, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(ds), (chains,), generator=g).tolist()
    b = {k: torch.stack([ds[i][k] for i in idx]).to(device) for k in ds[0]}
    out = model.sample(b, n_new=n_new, n_ctx=n_ctx, flow_steps=16)
    nz = model.norm
    return [(out["tau"][c].cpu().numpy(),
             out["kind"][c].cpu().numpy().astype(np.int64),
             out["move"][c].cpu().numpy().astype(np.int64) - MOVE_CLIP,
             out["log_size"][c].cpu().numpy() * nz.log_size_std + nz.log_size_mean)
            for c in range(chains)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--ckpt", default="artifacts/pointflow.pt")
    ap.add_argument("--test", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--chains", type=int, default=64)
    ap.add_argument("--n-new", type=int, default=3000)
    ap.add_argument("--n-ctx", type=int, default=128)
    ap.add_argument("--stride", type=int, default=997)
    ap.add_argument("--train-events", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = pick_device(a.device)
    model = PointFlow.load(a.ckpt, map_location=device).to(device)
    ev = load_days(a.symbol, a.test)
    ds = EventWindows(ev, model.norm, n_ctx=a.n_ctx, stride=a.stride,
                      day_starts=day_start_indices(a.symbol, a.test))

    # Real stream: first half trains TRTR, second half is the common test set, so no
    # window ever appears in both.
    tau = ev.tau_ms.to_numpy(); kind = ev.kind.to_numpy()
    mv = ev.dmid_half_ticks.to_numpy(); ls = ev.log_size.to_numpy()
    half = len(tau) // 2
    tr_n = min(a.train_events, half)
    Xr, yr = featurise(tau[:tr_n], kind[:tr_n], mv[:tr_n], ls[:tr_n])
    Xe, ye = featurise(tau[half: half + tr_n], kind[half: half + tr_n],
                       mv[half: half + tr_n], ls[half: half + tr_n])

    chains = synth_stream(model, ds, device, a.chains, a.n_new, a.n_ctx, a.seed)
    Xs = np.concatenate([featurise(*c)[0] for c in chains])
    ys = np.concatenate([featurise(*c)[1] for c in chains])

    print(f"windows: synthetic {len(ys):,}  real-train {len(yr):,}  real-test {len(ye):,}")
    print(f"test class balance: down {np.mean(ye==0):.3f}  flat {np.mean(ye==1):.3f}  "
          f"up {np.mean(ye==2):.3f}\n")

    maj = np.bincount(ye, minlength=N_CLASS).argmax()
    m_acc = float((ye == maj).mean())
    f1 = 2 * (ye == maj).sum() / (2 * (ye == maj).sum() + (ye != maj).sum())

    print(f"| classifier trained on | accuracy | macro F1 |")
    print(f"|---|---|---|")
    print(f"| majority class | {m_acc:.4f} | {f1 / N_CLASS:.4f} |")
    for name, X, y in (("synthetic (TSTR)", Xs, ys), ("real (TRTR)", Xr, yr)):
        acc, mf1 = score(fit_logreg(X, y, seed=a.seed), Xe, ye)
        print(f"| {name} | {acc:.4f} | {mf1:.4f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
