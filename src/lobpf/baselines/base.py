"""Shared machinery for the baselines, and the one convention that makes them comparable.

**Inter-arrivals are integer milliseconds.** Binance stamps the matching engine to the
millisecond, so tau is a count, not a real number, and 34.6% of its mass sits on zero.
Reporting a continuous density's value at tau is therefore not comparable to a discrete
model's probability -- differential entropy and discrete entropy are not the same
quantity, and a density is free to go above 1.

So every time model in this project is scored as a **pmf over integer milliseconds**.
A continuous model f is integrated over the millisecond bin that each observation falls
in, which is what `discrete_nll` does:

    P(tau = 0) = integral of f over [0, 0.5)
    P(tau = m) = integral of f over [m - 0.5, m + 0.5)   for m >= 1

That is the same convention the zero-inflated time head will use in Phase 2, so the
Phase 1 table and the Phase 2 table are on one scale and the numbers can be compared
directly rather than only within a phase.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Below this probability an event is treated as this-model-says-impossible. Without a
# floor one unlucky event sends the mean NLL to infinity and the table stops ranking.
EPS = 1e-12


@dataclass
class Sample:
    """One synthetic event stream, in the arrays `eval.stylized.measure` consumes."""

    tau_ms: np.ndarray
    kind: np.ndarray
    dmid_half_ticks: np.ndarray
    log_size: np.ndarray


class Baseline(Protocol):
    """fit() on the training days, sample() for stylised facts, nll_time() for the table."""

    name: str

    def fit(self, tau_ms, kind, dmid_half_ticks, log_size) -> "Baseline": ...
    def sample(self, n: int, seed: int = 0) -> Sample: ...
    def nll_time(self, tau_ms: np.ndarray) -> float: ...


def bin_edges(tau_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper edges of the millisecond bin each observation falls in.

    The tau = 0 bin is [0, 0.5), half the width of the others, because tau cannot be
    negative. Getting this wrong inflates the zero bin's probability and flatters any
    model with mass near the origin -- which is every model here.
    """
    t = np.asarray(tau_ms, dtype=np.float64)
    lo = np.where(t <= 0, 0.0, t - 0.5)
    hi = t + 0.5
    return lo, hi


def discrete_nll(prob: np.ndarray) -> float:
    """Mean negative log probability per event, in nats."""
    p = np.clip(np.asarray(prob, dtype=np.float64), EPS, None)
    return float(-np.log(p).mean())


def empirical_pmf_nll(train_tau: np.ndarray, test_tau: np.ndarray) -> float:
    """NLL of `test_tau` under the empirical pmf of `train_tau`, Laplace-smoothed.

    Smoothing matters: a held-out day contains inter-arrivals the training days never
    showed, and without a floor those are infinitely surprising. One pseudo-count over
    the observed support is the mildest fix that keeps the number finite.
    """
    train = np.asarray(train_tau, dtype=np.int64)
    test = np.asarray(test_tau, dtype=np.int64)
    counts = np.bincount(train)
    support = int(counts.size)
    total = train.size + support  # +1 pseudo-count per observed value
    probs = (counts + 1.0) / total
    unseen = 1.0 / total
    idx = np.clip(test, 0, support - 1)
    p = np.where(test < support, probs[idx], unseen)
    return discrete_nll(p)


def categorical_nll(train_kind: np.ndarray, test_kind: np.ndarray, n_classes: int) -> float:
    """NLL of event kind under the training class frequencies.

    All three baselines use the same unconditional class head, so this column is
    identical across them by construction. It is in the table as the reference the
    Phase 2 kind head has to beat, not to separate the baselines from each other.
    """
    counts = np.bincount(np.asarray(train_kind, dtype=np.int64), minlength=n_classes)
    probs = (counts + 1.0) / (counts.sum() + n_classes)
    return discrete_nll(probs[np.asarray(test_kind, dtype=np.int64)])
