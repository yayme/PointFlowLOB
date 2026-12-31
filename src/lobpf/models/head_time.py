"""Zero-inflated log-normal mixture over inter-arrival time.

This is the head the project exists to test. Inter-arrival time in this feed is not a
continuous quantity: 36% of the mass sits exactly on zero (see `eval/ties.py` for why
that is the market and not the clock), and the rest is positive and heavy-tailed. The
head therefore has two parts that are scored on the same footing:

    P(tau = 0) = p0
    P(tau = m) = (1 - p0) * [F(m+0.5) - F(m-0.5)] / (1 - F(0.5))     for m >= 1

`F` is a log-normal mixture CDF. Three things about that formula earn their keep:

* It is a **pmf over integer milliseconds**, the same convention the baselines are scored
  under (`baselines/base.py`), so the numbers in the results table are comparable across
  a Hawkes process, an empirical histogram and this.
* The division by `1 - F(0.5)` is not cosmetic. Without it the continuous component
  would quietly keep whatever mass it puts below half a millisecond, `p0` would stop
  being the probability of a tie, and the two parts would not sum to one.
* `p0` is a parameter, not an approximation. A continuous density has to send a spike to
  infinity to imitate an atom. The whole point is that it never has to.
"""
from __future__ import annotations

import torch
import torch.nn as nn

EPS = 1e-12
LOG_SIGMA_MIN, LOG_SIGMA_MAX = -5.0, 3.0


def _normal_interval(z_lo: torch.Tensor, z_hi: torch.Tensor) -> torch.Tensor:
    """Phi(z_hi) - Phi(z_lo), evaluated on whichever tail does not cancel.

    For z_lo > 0 both CDFs are close to 1 and subtracting them loses every significant
    digit; the survival form Phi(-z_lo) - Phi(-z_hi) is the same number computed on the
    small side. Inter-arrival tails run to tens of thousands of milliseconds, so this is
    load-bearing, not defensive.
    """
    lower = torch.special.ndtr(z_hi) - torch.special.ndtr(z_lo)
    upper = torch.special.ndtr(-z_lo) - torch.special.ndtr(-z_hi)
    return torch.where(z_lo > 0, upper, lower).clamp_min(0.0)


class ZeroInflatedLogNormalTime(nn.Module):
    def __init__(self, d_model: int, n_mix: int = 8):
        super().__init__()
        self.n_mix = n_mix
        self.to_p0 = nn.Linear(d_model, 1)
        self.to_mix = nn.Linear(d_model, 3 * n_mix)

    def params(self, h: torch.Tensor):
        p0 = torch.sigmoid(self.to_p0(h)).squeeze(-1).clamp(EPS, 1 - EPS)
        raw = self.to_mix(h)
        logit_w, mu, log_sigma = raw.chunk(3, dim=-1)
        w = torch.softmax(logit_w, dim=-1)
        sigma = log_sigma.clamp(LOG_SIGMA_MIN, LOG_SIGMA_MAX).exp()
        return p0, w, mu, sigma

    def log_prob(self, h: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """log P(tau) with tau an integer number of milliseconds, shape = h[:-1]."""
        p0, w, mu, sigma = self.params(h)
        t = tau.unsqueeze(-1)

        # Bin edges. Clamped so the tau = 0 positions, whose value is never used, cannot
        # put a log(0) or a NaN into the graph and poison the backward pass.
        lo = (t - 0.5).clamp_min(0.5)
        hi = (t + 0.5).clamp_min(1.5)
        z_lo = (lo.log() - mu) / sigma
        z_hi = (hi.log() - mu) / sigma
        z_half = (torch.log(torch.tensor(0.5, device=h.device, dtype=h.dtype)) - mu) / sigma

        num = (w * _normal_interval(z_lo, z_hi)).sum(-1)
        den = (w * torch.special.ndtr(-z_half)).sum(-1)       # 1 - F(0.5)
        log_pos = torch.log(num.clamp_min(EPS)) - torch.log(den.clamp_min(EPS))

        is_zero = tau == 0
        return torch.where(is_zero, torch.log(p0), torch.log1p(-p0) + log_pos)

    def cdf_below(self, h: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """P(T < tau) for integer tau, i.e. the pmf summed over 0 .. tau-1.

        Needed for the randomised PIT. Written in closed form rather than by summing the
        pmf, because the tail runs to tens of thousands of milliseconds and a loop over
        bins would be both slow and less accurate than the mixture CDF it is made of.

            P(T < 0) = 0
            P(T < 1) = p0
            P(T < m) = p0 + (1 - p0) * [F(m-0.5) - F(0.5)] / (1 - F(0.5))     m >= 2
        """
        p0, w, mu, sigma = self.params(h)
        t = tau.unsqueeze(-1)
        edge = (t - 0.5).clamp_min(0.5)
        z_edge = (edge.log() - mu) / sigma
        z_half = (torch.log(torch.tensor(0.5, device=h.device, dtype=h.dtype)) - mu) / sigma

        # F(m-0.5) - F(0.5) on the non-cancelling tail, as in _normal_interval.
        num = (w * _normal_interval(z_half, z_edge)).sum(-1)
        den = (w * torch.special.ndtr(-z_half)).sum(-1)
        frac = (num / den.clamp_min(EPS)).clamp(0.0, 1.0)

        below = p0 + (1 - p0) * frac
        below = torch.where(tau <= 1, p0, below)
        return torch.where(tau <= 0, torch.zeros_like(below), below)

    @torch.no_grad()
    def sample(self, h: torch.Tensor, max_tries: int = 16) -> torch.Tensor:
        """Draw integer milliseconds.

        The positive part is rejection-sampled from the untruncated mixture, keeping only
        draws of at least half a millisecond. That is exactly the truncate-and-renormalise
        the likelihood uses, so the sampler and the density describe the same law instead
        of two that merely look alike.
        """
        p0, w, mu, sigma = self.params(h)
        shape = p0.shape
        k = torch.multinomial(w.reshape(-1, self.n_mix), 1).reshape(shape)
        m = mu.gather(-1, k.unsqueeze(-1)).squeeze(-1)
        s = sigma.gather(-1, k.unsqueeze(-1)).squeeze(-1)

        out = torch.zeros(shape, device=h.device)
        need = torch.ones(shape, dtype=torch.bool, device=h.device)
        for _ in range(max_tries):
            draw = torch.exp(m + s * torch.randn(shape, device=h.device))
            ok = need & (draw >= 0.5)
            out = torch.where(ok, draw, out)
            need = need & ~ok
            if not need.any():
                break
        out = torch.where(need, torch.ones_like(out), out)     # give up: shortest gap
        pos = torch.round(out).clamp_min(1.0)
        return torch.where(torch.rand(shape, device=h.device) < p0,
                           torch.zeros_like(pos), pos)
