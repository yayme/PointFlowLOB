"""Baseline 2: matched-rate homogeneous Poisson, with empirical marks.

The rate is set so the expected event count over the training span equals the observed
count, which is the fairest possible version of "no timing structure": it cannot be
beaten on mean rate, only on everything else.

This is the sanity gate for the whole harness. A homogeneous Poisson process has
`fano_factor = 1` and zero count autocorrelation at every lag, by definition. The real
stream has Fano far above 1 and lag-1 autocorrelation of 0.20. **If this baseline does
not lose on burstiness and autocorrelation, the metric is measuring the wrong thing and
the bug is in the harness, not the baseline.**

It should also miss the tau = 0 atom badly. The real stream puts 34.6% of its mass
exactly on zero; an exponential with a 25 ms mean, discretised to milliseconds, puts
about 2% in the [0, 0.5) bin. That gap is the project's motivating figure in one number.
"""
from __future__ import annotations

import numpy as np

from .base import Baseline, Sample, bin_edges, discrete_nll


class PoissonBaseline(Baseline):
    """Exponential inter-arrivals at the matched rate; marks i.i.d. from the marginals."""

    name = "poisson"

    def __init__(self) -> None:
        self.rate_per_ms: float = float("nan")
        self._kind: np.ndarray | None = None
        self._dmid: np.ndarray | None = None
        self._size: np.ndarray | None = None

    def fit(self, tau_ms, kind, dmid_half_ticks, log_size) -> "PoissonBaseline":
        tau = np.asarray(tau_ms, dtype=np.int64)
        span = float(tau.sum())
        # Matched rate: expected count over the observed span equals the observed count.
        # The span is the sum of inter-arrivals rather than last-minus-first so that
        # concatenated training days do not count the gap between days as elapsed time.
        self.rate_per_ms = tau.size / span if span > 0 else float("nan")
        self._kind = np.asarray(kind, dtype=np.int8)
        self._dmid = np.asarray(dmid_half_ticks, dtype=np.int32)
        ls = np.asarray(log_size, dtype=np.float64)
        self._size = ls[np.isfinite(ls)]
        return self

    def sample(self, n: int, seed: int = 0) -> Sample:
        if self._kind is None:
            raise RuntimeError("fit() before sample()")
        rng = np.random.default_rng(seed)
        # Round to the millisecond grid the real data lives on, matching the binning
        # convention in base.bin_edges, so sampled and scored tau mean the same thing.
        tau = np.rint(rng.exponential(1.0 / self.rate_per_ms, size=n)).astype(np.int64)
        return Sample(
            tau_ms=tau,
            kind=rng.choice(self._kind, size=n, replace=True),
            dmid_half_ticks=rng.choice(self._dmid, size=n, replace=True),
            log_size=rng.choice(self._size, size=n, replace=True),
        )

    def nll_time(self, tau_ms: np.ndarray) -> float:
        """Exponential density integrated over each observation's millisecond bin."""
        lo, hi = bin_edges(tau_ms)
        lam = self.rate_per_ms
        return discrete_nll(np.exp(-lam * lo) - np.exp(-lam * hi))
