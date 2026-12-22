"""Tests for the Phase 1 baselines and the scoring convention they share.

The point of these is that the results table is only worth reading if the numbers in it
are right. Two things are checked hardest: that the millisecond-bin convention really is
a probability mass function (so NLLs are comparable across models), and that the Hawkes
fit recovers parameters it generated itself (so a surprising fitted value is a fact
about the data rather than a bug in the optimiser).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lobpf.baselines.hawkes as H
from lobpf.baselines import HawkesBaseline, PoissonBaseline, ShuffleBaseline
from lobpf.baselines.base import bin_edges, categorical_nll, discrete_nll, empirical_pmf_nll
from lobpf.data.build_stream import N_KINDS
from lobpf.eval.report import sanity_gate


@pytest.fixture
def stream():
    """A small synthetic stream with the shape of the real one: ties, atoms, fat tail."""
    rng = np.random.default_rng(7)
    n = 20_000
    tau = np.where(rng.random(n) < 0.35, 0, rng.geometric(1 / 20.0, n)).astype(np.int64)
    kind = rng.choice(N_KINDS, size=n, p=[0.40, 0.40, 0.02, 0.09, 0.09])
    dmid = np.where(rng.random(n) < 0.93, 0, rng.integers(-2, 3, n)).astype(np.int32)
    log_size = rng.normal(3.0, 1.7, n)
    return tau, kind, dmid, log_size


# -- the scoring convention --------------------------------------------------------


def test_zero_bin_is_half_width():
    """tau cannot be negative, so the tau=0 bin is [0, 0.5), not [-0.5, 0.5)."""
    lo, hi = bin_edges(np.array([0, 1, 7]))
    assert (lo[0], hi[0]) == (0.0, 0.5)
    assert (lo[1], hi[1]) == (0.5, 1.5)
    assert (lo[2], hi[2]) == (6.5, 7.5)


def test_poisson_bin_probabilities_sum_to_one():
    """The discretisation must be a pmf, or NLLs are not comparable across models."""
    m = PoissonBaseline()
    m.rate_per_ms = 0.04
    grid = np.arange(0, 5000)
    lo, hi = bin_edges(grid)
    total = (np.exp(-m.rate_per_ms * lo) - np.exp(-m.rate_per_ms * hi)).sum()
    assert total == pytest.approx(1.0, abs=1e-6)


def test_hawkes_bin_probabilities_sum_to_one():
    """Same check for the conditional survival, which is the easier one to get wrong."""
    m = HawkesBaseline()
    m.beta, m.mu = 0.05, np.full(N_KINDS, 0.01)
    m.alpha = np.full((N_KINDS, N_KINDS), 0.002)
    # One long gap so every bin from 0 upward is reachable from the same history.
    tau = np.concatenate(([0, 3], np.arange(0, 4000)))
    kind = np.zeros(len(tau), dtype=np.int64)
    _, post = H.kernel_state(tau, kind, m.beta)
    A, mu_tot = m.alpha.sum(axis=0), m.mu.sum()
    r0 = post.dot(A)[2]  # fix the history, then integrate the pmf over all gap lengths
    grid = np.arange(0, 20000)
    lo, hi = bin_edges(grid)

    def surv(u):
        return np.exp(-mu_tot * u - r0 * (1 - np.exp(-m.beta * u)) / m.beta)

    assert (surv(lo) - surv(hi)).sum() == pytest.approx(1.0, abs=1e-6)


def test_discrete_nll_of_certainty_is_zero():
    assert discrete_nll(np.ones(10)) == pytest.approx(0.0)


def test_empirical_pmf_nll_handles_unseen_values():
    """A held-out day contains gaps the training days never showed; NLL must stay finite."""
    train = np.array([0, 0, 1, 2, 2, 3])
    assert np.isfinite(empirical_pmf_nll(train, np.array([99])))


def test_categorical_nll_matches_hand_computation():
    train = np.array([0, 0, 0, 1])
    # Laplace: p(0) = (3+1)/(4+5) = 4/9
    got = categorical_nll(train, np.array([0]), N_KINDS)
    assert got == pytest.approx(-np.log(4 / 9))


# -- shuffle -----------------------------------------------------------------------


def test_shuffle_reproduces_the_atoms_exactly(stream):
    """Marginal matching is what this baseline is for; it must not be approximate."""
    m = ShuffleBaseline().fit(*stream)
    s = m.sample(200_000, seed=0)
    assert (s.tau_ms == 0).mean() == pytest.approx((stream[0] == 0).mean(), abs=0.01)
    assert (s.dmid_half_ticks == 0).mean() == pytest.approx((stream[2] == 0).mean(), abs=0.01)


def test_shuffle_destroys_time_dependence(stream):
    """...and must destroy everything else, or it is not a null model."""
    from lobpf.eval.stylized import measure

    s = ShuffleBaseline().fit(*stream).sample(200_000, seed=0)
    f = measure(s.tau_ms, s.kind, s.dmid_half_ticks, s.log_size)
    assert abs(f["count_acf_lag1"]) < 0.05
    assert f["cross_excitation"] == pytest.approx(1.0, abs=0.05)


# -- poisson -----------------------------------------------------------------------


def test_poisson_rate_is_matched(stream):
    tau = stream[0]
    m = PoissonBaseline().fit(*stream)
    assert m.rate_per_ms == pytest.approx(len(tau) / tau.sum())


def test_poisson_misses_the_zero_atom(stream):
    """The motivating failure, asserted rather than assumed."""
    m = PoissonBaseline().fit(*stream)
    s = m.sample(100_000, seed=0)
    assert (s.tau_ms == 0).mean() < 0.1 < (stream[0] == 0).mean()


def test_poisson_nll_matches_closed_form(stream):
    m = PoissonBaseline().fit(*stream)
    lam = m.rate_per_ms
    tau = np.array([0, 5, 50])
    want = -np.mean(np.log([1 - np.exp(-0.5 * lam),
                            np.exp(-4.5 * lam) - np.exp(-5.5 * lam),
                            np.exp(-49.5 * lam) - np.exp(-50.5 * lam)]))
    assert m.nll_time(tau) == pytest.approx(want)


# -- hawkes ------------------------------------------------------------------------


def test_kernel_state_matches_brute_force():
    """O(n) recursion against the O(n^2) definition it is supposed to implement."""
    rng = np.random.default_rng(1)
    tau = rng.integers(0, 10, 300).astype(np.int64)
    kind = rng.integers(0, N_KINDS, 300)
    beta = 0.05
    at, _ = H.kernel_state(tau, kind, beta)
    t = np.cumsum(tau).astype(float)
    for k in (1, 57, 299):
        want = np.zeros(N_KINDS)
        for m in range(k):
            want[kind[m]] += np.exp(-beta * (t[k] - t[m]))
        assert at[k] == pytest.approx(want, abs=1e-10)


def test_post_state_is_the_undecayed_state():
    """post[k] * exp(-beta*tau[k]) == at[k]: the identity the overflow fix relies on."""
    rng = np.random.default_rng(2)
    tau = rng.integers(0, 10, 500).astype(np.int64)
    kind = rng.integers(0, N_KINDS, 500)
    beta = 0.05
    at, post = H.kernel_state(tau, kind, beta)
    assert at == pytest.approx(post * np.exp(-beta * tau)[:, None], abs=1e-12)


def test_hawkes_state_cannot_overflow_at_fast_decay():
    """The bug this replaced: recovering post from at needed exp(+beta*tau)."""
    tau = np.array([0, 5000, 5000, 5000], dtype=np.int64)
    kind = np.zeros(4, dtype=np.int64)
    at, post = H.kernel_state(tau, kind, 3.0)  # exp(+3*5000) would be inf
    assert np.isfinite(at).all() and np.isfinite(post).all()


def test_hawkes_recovers_its_own_parameters():
    """Generate from a known Hawkes, refit, and check the fit lands back on it.

    This is the test that makes the fitted beta believable. Without it, a decay sitting
    at the edge of the grid could just as easily be an optimiser failure as a property
    of the data.
    """
    truth = HawkesBaseline()
    truth.beta = 0.01
    truth.mu = np.full(N_KINDS, 0.004)
    truth.alpha = np.full((N_KINDS, N_KINDS), 0.0012)   # branching ratio 0.6
    truth._kind = np.zeros(10, dtype=np.int8)
    truth._dmid = np.zeros(10, dtype=np.int32)
    truth._size = np.zeros(10)
    s = truth.sample(60_000, seed=3)

    saved = H.BETA_GRID
    H.BETA_GRID = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fit = HawkesBaseline().fit(s.tau_ms, s.kind, s.dmid_half_ticks, s.log_size)
    finally:
        H.BETA_GRID = saved

    assert fit.beta == pytest.approx(0.01, rel=0.5)      # same grid point, or a neighbour
    assert fit.branching_ratio == pytest.approx(0.6, abs=0.2)


def test_hawkes_is_bursty_unlike_poisson(stream):
    """Self-excitation has to show up as a Fano factor above the Poisson value of 1."""
    from lobpf.eval.stylized import measure

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = HawkesBaseline(max_fit_events=20_000).fit(*stream)
    f = measure(*[getattr(m.sample(100_000, seed=0), a) for a in
                  ("tau_ms", "kind", "dmid_half_ticks", "log_size")])
    assert f["fano_factor"] > 1.5


def test_hawkes_branching_ratio_is_stationary(stream):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = HawkesBaseline(max_fit_events=20_000).fit(*stream)
    assert 0.0 < m.branching_ratio < 1.0


def test_hawkes_nll_needs_the_kind_sequence(stream):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = HawkesBaseline(max_fit_events=20_000).fit(*stream)
    with pytest.raises(ValueError):
        m.nll_time(stream[0])


# -- the gate ----------------------------------------------------------------------


def test_gate_fails_when_poisson_does_not_lose():
    """The gate is only useful if it can fail; this is that proof."""
    real = {"fano_factor": 1.0, "count_acf_lag1": 0.0, "zero_gap_frac": 0.0}
    rows = {"poisson": {"fano_factor": 5.0, "count_acf_lag1": 0.9, "zero_gap_frac": 0.5}}
    assert sanity_gate(real, rows) == 1


def test_gate_passes_on_the_expected_ordering():
    real = {"fano_factor": 100.0, "count_acf_lag1": 0.45, "zero_gap_frac": 0.40}
    rows = {"poisson": {"fano_factor": 1.0, "count_acf_lag1": 0.001, "zero_gap_frac": 0.02}}
    assert sanity_gate(real, rows) == 0
