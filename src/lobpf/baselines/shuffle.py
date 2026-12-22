"""Baseline 1: i.i.d. resampling from the empirical marginals.

Every channel is drawn independently from its own empirical distribution, so each
marginal is reproduced *exactly* -- including the point masses at tau = 0 and
dmid = 0 -- while every dependence between channels and across time is destroyed.

That is the point of this baseline. It shows what marginal matching buys you and what
it does not, so a model cannot claim credit for matching marginals alone. Read the
results table this way: `zero_gap_frac` and `dmid_zero_frac` are matched by
construction and carry no information, whereas `fano_factor`, `count_acf_lag1` and
`cross_excitation` are what the shuffle has to get wrong.
"""
from __future__ import annotations

import numpy as np

from .base import Baseline, Sample


class ShuffleBaseline(Baseline):
    """Resample each channel independently from the training marginal."""

    name = "shuffle"

    def __init__(self) -> None:
        self._tau: np.ndarray | None = None
        self._kind: np.ndarray | None = None
        self._dmid: np.ndarray | None = None
        self._size: np.ndarray | None = None

    def fit(self, tau_ms, kind, dmid_half_ticks, log_size) -> "ShuffleBaseline":
        # Store the empirical pools; sampling is `choice` with replacement from each.
        self._tau = np.asarray(tau_ms, dtype=np.int64)
        self._kind = np.asarray(kind, dtype=np.int8)
        self._dmid = np.asarray(dmid_half_ticks, dtype=np.int32)
        ls = np.asarray(log_size, dtype=np.float64)
        self._size = ls[np.isfinite(ls)]
        return self

    def sample(self, n: int, seed: int = 0) -> Sample:
        if self._tau is None:
            raise RuntimeError("fit() before sample()")
        rng = np.random.default_rng(seed)
        return Sample(
            tau_ms=rng.choice(self._tau, size=n, replace=True),
            kind=rng.choice(self._kind, size=n, replace=True),
            dmid_half_ticks=rng.choice(self._dmid, size=n, replace=True),
            log_size=rng.choice(self._size, size=n, replace=True),
        )

    def nll_time(self, tau_ms: np.ndarray) -> float:
        """Per-event NLL of tau under the empirical pmf, which is this model's time law.

        Inter-arrivals are integer milliseconds, so the empirical distribution is a
        genuine pmf and the NLL is directly comparable to the Poisson and Hawkes
        baselines, which are discretised the same way in `base.discrete_nll`.
        """
        if self._tau is None:
            raise RuntimeError("fit() before nll_time()")
        from .base import empirical_pmf_nll

        return empirical_pmf_nll(self._tau, np.asarray(tau_ms, dtype=np.int64))
