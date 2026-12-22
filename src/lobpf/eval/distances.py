"""Distances between a synthetic stream's marginals and the real one's.

Stylised facts say whether a specific effect survived; these say how far the whole
distribution is. Both are needed: a generator can match the Fano factor and still put
its size mass in the wrong place.

Three distances, chosen because the three quantities have three different supports:

  Wasserstein-1   log size -- continuous, so the distance should respect how far a
                  misplaced unit of mass had to travel, not just that it moved.
  Energy          log size again, as a check that does not reduce to a single
                  quantile-matching criterion the way the 1-D Wasserstein does.
  Jensen-Shannon  kind and mid move -- discrete with small support, where moving mass
                  between categories has no notion of distance. Bounded in [0, log 2],
                  so a number here is readable without knowing the scale of the data.

Every estimator is subsampled to a fixed budget with a fixed seed, because the energy
and MMD statistics are O(m^2) and a results table has to be reproducible.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance

SUBSAMPLE = 4000  # pairwise-distance budget: 4000^2 = 16M, about 0.1 s per statistic


def _sub(x: np.ndarray, m: int, seed: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size <= m:
        return x
    return np.random.default_rng(seed).choice(x, size=m, replace=False)


def energy_distance(x: np.ndarray, y: np.ndarray, *, m: int = SUBSAMPLE, seed: int = 0) -> float:
    """2*E|X-Y| - E|X-X'| - E|Y-Y'|. Zero exactly when the two laws agree."""
    a, b = _sub(x, m, seed), _sub(y, m, seed + 1)
    if a.size < 2 or b.size < 2:
        return float("nan")
    xy = np.abs(a[:, None] - b[None, :]).mean()
    xx = np.abs(a[:, None] - a[None, :]).mean()
    yy = np.abs(b[:, None] - b[None, :]).mean()
    return float(2 * xy - xx - yy)


def mmd_rbf(x: np.ndarray, y: np.ndarray, *, m: int = SUBSAMPLE, seed: int = 0) -> float:
    """Unbiased squared MMD with an RBF kernel, bandwidth set by the median heuristic.

    The bandwidth is taken from the pooled sample so it does not depend on which
    argument is the real data, which would otherwise make the statistic asymmetric.
    """
    a, b = _sub(x, m, seed), _sub(y, m, seed + 1)
    if a.size < 2 or b.size < 2:
        return float("nan")
    pooled = np.concatenate([a, b])
    sub = pooled[np.random.default_rng(seed + 2).choice(pooled.size, min(1000, pooled.size), replace=False)]
    med = np.median(np.abs(sub[:, None] - sub[None, :]))
    gamma = 1.0 / (2.0 * med**2) if med > 0 else 1.0

    def k(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.exp(-gamma * (u[:, None] - v[None, :]) ** 2)

    kxx, kyy, kxy = k(a, a), k(b, b), k(a, b)
    na, nb = a.size, b.size
    # Drop the diagonals: the unbiased estimator, so an exact match sits at 0 rather
    # than at a positive offset that depends on sample size.
    sxx = (kxx.sum() - np.trace(kxx)) / (na * (na - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (nb * (nb - 1))
    return float(sxx + syy - 2 * kxy.mean())


def jensen_shannon(x: np.ndarray, y: np.ndarray, *, support: np.ndarray | None = None) -> float:
    """JS divergence between two integer-valued samples, in nats. Bounded by log 2."""
    xi = np.asarray(x).astype(np.int64)
    yi = np.asarray(y).astype(np.int64)
    if support is None:
        support = np.union1d(np.unique(xi), np.unique(yi))
    idx = {v: i for i, v in enumerate(support)}
    p = np.zeros(len(support))
    q = np.zeros(len(support))
    for v, c in zip(*np.unique(xi, return_counts=True)):
        if v in idx:
            p[idx[v]] = c
    for v, c in zip(*np.unique(yi, return_counts=True)):
        if v in idx:
            q[idx[v]] = c
    p = p / max(p.sum(), 1)
    q = q / max(q.sum(), 1)
    m = 0.5 * (p + q)
    def kl(u, v):
        nz = u > 0
        return float((u[nz] * np.log(u[nz] / v[nz])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mark_distances(real, synth, *, seed: int = 0) -> dict[str, float]:
    """Every distance in one dict, keyed as the results table expects.

    Takes two `baselines.Sample`-shaped objects (anything with the four arrays).
    """
    return {
        "w1_log_size": float(
            wasserstein_distance(_sub(real.log_size, 50_000, seed), _sub(synth.log_size, 50_000, seed + 1))
        ),
        "energy_log_size": energy_distance(real.log_size, synth.log_size, seed=seed),
        "mmd_log_size": mmd_rbf(real.log_size, synth.log_size, seed=seed),
        "js_kind": jensen_shannon(real.kind, synth.kind),
        "js_dmid": jensen_shannon(
            np.clip(real.dmid_half_ticks, -6, 6), np.clip(synth.dmid_half_ticks, -6, 6)
        ),
        "w1_tau": float(
            wasserstein_distance(_sub(real.tau_ms, 50_000, seed), _sub(synth.tau_ms, 50_000, seed + 1))
        ),
    }
