"""Baseline 3: multivariate exponential Hawkes on event kind, with empirical marks.

This is the classical microstructure model the project has to beat. Each event kind
excites every kind, including itself, with an exponentially decaying kernel:

    lambda_i(t) = mu_i + sum_j alpha_ij * sum_{t_m < t, kind_m = j} exp(-beta (t - t_m))

**Why a single shared decay.** With one beta for every pair, the kernel state

    R_j(t_k) = sum_{t_m < t_k, kind_m = j} exp(-beta (t_k - t_m))

does not depend on the target dimension i, so it is computed once per beta by a single
O(n) recursion. Given R, the log-likelihood splits into five independent problems, one
per target kind, and each is **concave** in its own (mu_i, alpha_i.) on the nonnegative
orthant -- a log of an affine function minus an affine function. So the fit is a short
grid search over beta wrapping five reliable convex solves, rather than a 35-parameter
non-convex optimisation that could land anywhere. Per-pair decays would buy flexibility
and give all of that up.

**What this baseline can and cannot do.** It has genuine self-excitation, so unlike
Poisson it should produce a Fano factor above 1 and nonzero count autocorrelation. It
also gets the tau = 0 atom partly for free: thinning produces clustered continuous
times, and two events landing within half a millisecond of each other round to the same
timestamp, which is how ties arise in the real feed too. Whether that mechanism
reproduces 34.6% is the question the table answers, and it is not assumed here.

**Marks are deliberately held fixed across baselines 1-3.** All three draw kind, mid
move and size i.i.d. from the same training marginals. Only the law of time differs, so
the mark columns of the results table are identical by construction and any movement in
the timing columns is attributable to the time model alone.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from lobpf.data.build_stream import N_KINDS

from .base import Baseline, Sample, bin_edges, discrete_nll

# Candidate decays, in 1/ms. 1e-4 is a ~10 s memory, 3.0 a sub-millisecond one. The
# grid has to reach the fast end: a third of inter-arrivals are 0 ms, so most of the
# excitation this model can capture lives at timescales near the clock resolution.
# `fit()` warns if the chosen beta lands on an endpoint, which would mean the grid is
# not bracketing the optimum.
BETA_GRID = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0])

# Upper bound on each alpha during the solve. The bound is far above any stationary
# fit (it implies a branching ratio of thousands) and exists only to stop an L-BFGS
# line search from stepping to a value where `R @ alpha` overflows float64.
ALPHA_MAX = 1e6


def kernel_state(
    tau_ms: np.ndarray, kind: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Decayed counts of past kind-j events, at the two times the model needs them.

    Recursive, so this is O(n) rather than O(n^2):
        post[k] = at[k-1] + onehot(kind[k-1])        state just after event k-1
        at[k]   = post[k] * exp(-beta * tau[k])      state just before event k

    `at` is what the intensity at event k is built from, and is what the likelihood of
    the *marks* uses. `post` is the state the waiting time from event k-1 starts at,
    and is what the survival function integrates from.

    Returning both matters numerically. The obvious shortcut is to recover `post` from
    `at` by multiplying by exp(+beta * tau), but with a fast decay and a long gap that
    exponent overflows float64 -- beta = 1/ms and a one-second gap is already exp(1000).
    Carrying the undecayed state through the loop costs one array and cannot overflow,
    because every value is bounded by the number of events.
    """
    n = len(tau_ms)
    at = np.zeros((n, N_KINDS), dtype=np.float64)
    post = np.zeros((n, N_KINDS), dtype=np.float64)
    cur = np.zeros(N_KINDS, dtype=np.float64)
    tau = np.asarray(tau_ms, dtype=np.float64)
    kind = np.asarray(kind, dtype=np.int64)
    decay = np.exp(-beta * tau)
    for k in range(1, n):
        cur[kind[k - 1]] += 1.0
        post[k] = cur
        cur = cur * decay[k]
        at[k] = cur
    return at, post


def _fit_one_dim(
    R: np.ndarray, is_i: np.ndarray, T: float, G: np.ndarray
) -> tuple[np.ndarray, float]:
    """Concave solve for (mu_i, alpha_i.) given the kernel state. Returns params and LL.

    G[j] is the integrated kernel mass of dimension j over the window, so the
    compensator term is mu_i * T + sum_j alpha_ij * G[j] / beta, already folded into G
    by the caller.
    """
    Ri = R[is_i]  # kernel state at the events this dimension has to explain

    def neg(p: np.ndarray) -> tuple[float, np.ndarray]:
        mu, alpha = p[0], p[1:]
        # `.dot` not `@`: on Apple's Accelerate BLAS the `@` operator raises a
        # spurious "divide by zero encountered in matmul" on finite inputs, because
        # the backend leaves FPU status flags set and numpy reads them afterwards.
        # Both operators return identical values; only `@` reports the phantom error.
        lam = mu + Ri.dot(alpha)
        np.maximum(lam, 1e-300, out=lam)
        ll = np.log(lam).sum() - mu * T - alpha.dot(G)
        g_mu = (1.0 / lam).sum() - T
        g_al = (Ri / lam[:, None]).sum(axis=0) - G
        grad = -np.concatenate(([g_mu], g_al))
        if not np.isfinite(ll) or not np.isfinite(grad).all():
            # Tell the line search this step is bad instead of handing it a nan, which
            # L-BFGS-B cannot recover from.
            return 1e300, np.zeros_like(p)
        return -ll, grad

    # Start from "all rate is background": mu = observed rate, no excitation.
    x0 = np.concatenate(([max(is_i.sum() / T, 1e-9)], np.full(N_KINDS, 1e-9)))
    res = minimize(
        neg, x0, jac=True, method="L-BFGS-B",
        bounds=[(1e-12, ALPHA_MAX)] * (N_KINDS + 1),
        options={"maxiter": 500},
    )
    return res.x, -res.fun


class HawkesBaseline(Baseline):
    """Multivariate exponential Hawkes over the five event kinds."""

    name = "hawkes"

    def __init__(self, max_fit_events: int = 400_000) -> None:
        # The fit is O(n) per beta but the recursion is a Python loop, so it is capped.
        # 400k events is ~3 hours of this symbol's stream and the parameters are stable
        # well below that; `fit_events` in the report records what was actually used.
        self.max_fit_events = max_fit_events
        self.beta: float = float("nan")
        self.mu = np.zeros(N_KINDS)
        self.alpha = np.zeros((N_KINDS, N_KINDS))
        self.fit_events: int = 0
        self._kind: np.ndarray | None = None
        self._dmid: np.ndarray | None = None
        self._size: np.ndarray | None = None

    # -- fitting ---------------------------------------------------------------

    def fit(self, tau_ms, kind, dmid_half_ticks, log_size) -> "HawkesBaseline":
        tau = np.asarray(tau_ms, dtype=np.int64)[: self.max_fit_events]
        knd = np.asarray(kind, dtype=np.int64)[: self.max_fit_events]
        self.fit_events = int(tau.size)

        t = np.cumsum(tau).astype(np.float64)
        T = float(t[-1]) if t.size else 1.0
        masks = [knd == i for i in range(N_KINDS)]

        best = (-np.inf, None, None, np.nan)
        for beta in BETA_GRID:
            R, _ = kernel_state(tau, knd, beta)
            # Integrated kernel mass per source dimension, divided by beta once here so
            # the per-dimension solve sees a plain linear penalty.
            G = np.array(
                [np.sum(1.0 - np.exp(-beta * (T - t[masks[j]]))) / beta for j in range(N_KINDS)]
            )
            mu = np.zeros(N_KINDS)
            alpha = np.zeros((N_KINDS, N_KINDS))
            total = 0.0
            for i in range(N_KINDS):
                p, ll = _fit_one_dim(R, masks[i], T, G)
                mu[i], alpha[i] = p[0], p[1:]
                total += ll
            if total > best[0]:
                best = (total, mu, alpha, beta)

        _, self.mu, self.alpha, self.beta = best
        if self.beta in (BETA_GRID[0], BETA_GRID[-1]):
            import warnings
            warnings.warn(
                f"hawkes: beta={self.beta:g} is on the edge of BETA_GRID; the grid is "
                "not bracketing the optimum, so widen it before trusting the fit",
                RuntimeWarning, stacklevel=2,
            )

        self._kind = np.asarray(kind, dtype=np.int8)
        self._dmid = np.asarray(dmid_half_ticks, dtype=np.int32)
        ls = np.asarray(log_size, dtype=np.float64)
        self._size = ls[np.isfinite(ls)]
        return self

    @property
    def branching_ratio(self) -> float:
        """Spectral radius of alpha / beta. Below 1 the process is stationary."""
        return float(np.max(np.abs(np.linalg.eigvals(self.alpha / self.beta))))

    # -- scoring ---------------------------------------------------------------

    def nll_time(self, tau_ms: np.ndarray, kind: np.ndarray | None = None) -> float:
        """NLL of the next-event time, discretised to the millisecond bin.

        The ground process has total intensity `lam_tot(t) = sum_i lambda_i(t)`, whose
        conditional survival over a gap of length u after event k is

            S(u) = exp(-mu_tot * u - sum_j A_j * R_j * (1 - exp(-beta u)) / beta)

        with A_j = sum_i alpha_ij. The bin probability is S(lo) - S(hi), the same
        convention every other time model in the project is scored under.
        """
        if kind is None:
            raise ValueError("hawkes nll_time needs the kind sequence")
        tau = np.asarray(tau_ms, dtype=np.int64)
        knd = np.asarray(kind, dtype=np.int64)
        _, post = kernel_state(tau, knd, self.beta)
        A = self.alpha.sum(axis=0)          # column sums: total excitation from kind j
        mu_tot = float(self.mu.sum())
        r0 = post.dot(A)                    # excitation at the start of each waiting gap

        lo, hi = bin_edges(tau)

        def surv(u: np.ndarray) -> np.ndarray:
            return np.exp(-mu_tot * u - r0 * (1.0 - np.exp(-self.beta * u)) / self.beta)

        return discrete_nll(surv(lo) - surv(hi))

    # -- sampling --------------------------------------------------------------

    def sample(self, n: int, seed: int = 0) -> Sample:
        """Ogata thinning. Continuous times are rounded to milliseconds at the end.

        Rounding is not a cosmetic step: it is the mechanism by which this model can
        produce tau = 0 at all, and it is the same mechanism that produces ties in the
        real feed.
        """
        if self._kind is None:
            raise RuntimeError("fit() before sample()")
        rng = np.random.default_rng(seed)

        times = np.empty(n, dtype=np.float64)
        kinds = np.empty(n, dtype=np.int8)
        state = np.zeros(N_KINDS)   # R_j evaluated at t_cur
        t_cur = 0.0
        k = 0
        guard = 0
        max_guard = 200 * n
        u01 = rng.random
        while k < n and guard < max_guard:
            guard += 1
            # The intensity only decays between events, so its value now is a valid
            # upper bound over the whole waiting interval -- that is what makes the
            # thinning bound exact rather than a guess.
            lam_bar = float((self.mu + self.alpha.dot(state)).sum())
            if not np.isfinite(lam_bar) or lam_bar <= 0:
                break
            w = float(rng.exponential(1.0 / lam_bar))
            t_cur += w
            state = state * np.exp(-self.beta * w)

            lam_i = self.mu + self.alpha.dot(state)
            lam_t = float(lam_i.sum())
            if u01() <= lam_t / lam_bar:
                j = int(np.searchsorted(np.cumsum(lam_i), u01() * lam_t))
                j = min(j, N_KINDS - 1)
                times[k] = t_cur
                kinds[k] = j
                state[j] += 1.0
                k += 1
        if k < n:  # thinning stalled; return what was generated rather than padding
            times, kinds = times[:k], kinds[:k]
        m = len(times)

        tau = np.diff(np.rint(times)).astype(np.int64)
        tau = np.concatenate(([0], tau))
        return Sample(
            tau_ms=tau,
            kind=kinds,
            dmid_half_ticks=rng.choice(self._dmid, size=m, replace=True),
            log_size=rng.choice(self._size, size=m, replace=True),
        )
