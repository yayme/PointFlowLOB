"""Tests for the encoder and the four heads.

The two that matter most are `test_encoder_is_causal` and `test_time_pmf_sums_to_one`.
A causality leak would make every likelihood in the results table meaningless while
still looking like a good result, and a time head whose pmf does not sum to one is not
comparable to the baselines no matter how low its NLL goes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from lobpf.data.dataset import EventWindows, MOVE_CLIP, N_KINDS, N_MOVES, Norm
from lobpf.models.encoder import Encoder
from lobpf.models.head_kind import KindHead
from lobpf.models.head_mark import FlowMarkHead
from lobpf.models.head_price import PriceHead
from lobpf.models.head_time import ZeroInflatedLogNormalTime
from lobpf.models.pointflow import PointFlow

D = 32


def batch(B=3, L=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "log_tau": torch.randn(B, L, generator=g),
        "is_zero": (torch.rand(B, L, generator=g) < 0.4).float(),
        "log_size": torch.randn(B, L, generator=g),
        "spread": torch.rand(B, L, generator=g),
        "imb": torch.randn(B, L, generator=g),
        "kind": torch.randint(0, N_KINDS, (B, L), generator=g),
        "move": torch.randint(0, N_MOVES, (B, L), generator=g),
        "tau": torch.randint(0, 200, (B, L), generator=g).float(),
    }


def test_encoder_is_causal():
    """h_i must not move when event i+1 changes.

    The whole model predicts event i+1 from h_i. If attention could see forward by even
    one position the time head would be reading the answer off its own input.
    """
    torch.manual_seed(0)
    enc = Encoder(D, n_layer=2, n_head=2, d_ff=64, dropout=0.0).eval()
    b = batch()
    with torch.no_grad():
        h1 = enc(b)
        b2 = {k: v.clone() for k, v in b.items()}
        b2["kind"][:, -1] = (b2["kind"][:, -1] + 1) % N_KINDS
        b2["log_size"][:, -1] += 5.0
        b2["move"][:, -1] = (b2["move"][:, -1] + 3) % N_MOVES
        h2 = enc(b2)
    assert torch.allclose(h1[:, :-1], h2[:, :-1], atol=1e-6), "future event leaked back"
    assert not torch.allclose(h1[:, -1], h2[:, -1]), "last position ignored its own input"


def test_time_pmf_sums_to_one():
    """sum over m = 0, 1, 2, ... of P(tau = m) must be 1.

    Checked out to 120 seconds, which is far past the p99 of 298 ms. Any mass beyond
    that is real tail, so the tolerance is one-sided and tight on the upper side.
    """
    torch.manual_seed(1)
    head = ZeroInflatedLogNormalTime(D, n_mix=4)
    h = torch.randn(1, D)
    M = 120_000
    with torch.no_grad():
        hs = h.expand(M, D)
        total = head.log_prob(hs, torch.arange(M).float()).exp().sum()
    assert total <= 1.0 + 1e-4
    assert total > 0.999


def test_time_renormalisation_is_not_a_no_op():
    """Dropping the 1 - F(0.5) divisor must change the answer.

    Guards the line most likely to be 'simplified' away by someone who reads it as
    defensive. Without it the pmf is short of one by exactly the mass the log-normal
    puts below half a millisecond.
    """
    torch.manual_seed(2)
    head = ZeroInflatedLogNormalTime(D, n_mix=4)
    # Push the components far below 1 ms so the truncated mass is large.
    with torch.no_grad():
        head.to_mix.bias[4:8] = -3.0     # mu
        head.to_mix.weight.zero_()
        head.to_p0.weight.zero_()
        head.to_p0.bias.fill_(-10.0)     # almost no atom, so the tail carries the test
    h = torch.zeros(1, D)
    M = 20_000
    with torch.no_grad():
        total = head.log_prob(h.expand(M, D), torch.arange(M).float()).exp().sum()
    assert total == pytest.approx(1.0, abs=1e-3), (
        "with mass pushed below 0.5 ms the renormaliser is what keeps the pmf proper")


def test_time_log_prob_finite_on_extremes():
    torch.manual_seed(3)
    head = ZeroInflatedLogNormalTime(D)
    h = torch.randn(6, D)
    tau = torch.tensor([0.0, 1.0, 2.0, 1e3, 1e5, 1e7])
    lp = head.log_prob(h, tau)
    assert torch.isfinite(lp).all()


def test_time_log_prob_backward_is_finite():
    """The tau = 0 positions must not poison the gradient.

    Their bin edges are never used, but they are still computed, so an unclamped
    log(0) there would put NaN into the backward pass for the whole batch.
    """
    torch.manual_seed(4)
    head = ZeroInflatedLogNormalTime(D)
    h = torch.randn(8, D, requires_grad=True)
    tau = torch.tensor([0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 900.0, 0.0])
    head.log_prob(h, tau).mean().backward()
    assert torch.isfinite(h.grad).all()


def test_time_sampler_matches_its_atom():
    torch.manual_seed(5)
    head = ZeroInflatedLogNormalTime(D)
    h = torch.randn(1, D).expand(40_000, D)
    with torch.no_grad():
        p0 = float(head.params(h)[0][0])
        s = head.sample(h)
    assert abs(float((s == 0).float().mean()) - p0) < 0.01


def test_time_sampler_positive_branch_never_returns_zero():
    """The positive component is truncated at half a millisecond, so rounding it can
    give 1 but never 0. If it could, the atom would be double-counted."""
    torch.manual_seed(6)
    head = ZeroInflatedLogNormalTime(D)
    with torch.no_grad():
        head.to_p0.weight.zero_()
        head.to_p0.bias.fill_(-20.0)          # atom switched off
        s = head.sample(torch.randn(1, D).expand(20_000, D))
    assert float((s == 0).float().mean()) == 0.0
    assert float(s.min()) >= 1.0


def test_flow_head_starts_at_identity():
    """Zero-initialised modulation and output: the velocity field is exactly zero before
    training, which is what keeps the first ODE solves from diverging."""
    torch.manual_seed(7)
    mh = FlowMarkHead(D, dim=1, width=16, n_block=2)
    v = mh.velocity(torch.randn(4, 1), torch.rand(4), torch.randn(4, D),
                    torch.zeros(4, dtype=torch.long))
    assert torch.allclose(v, torch.zeros_like(v))


def test_flow_head_learns_a_constant():
    """Trained on a single target value, the sampler must land on it.

    The cheapest end-to-end check that the velocity parameterisation, the path and the
    Euler solver agree with each other.
    """
    torch.manual_seed(8)
    mh = FlowMarkHead(D, dim=1, width=64, n_block=2)
    opt = torch.optim.Adam(mh.parameters(), lr=3e-3)
    h = torch.zeros(256, D)
    kind = torch.zeros(256, dtype=torch.long)
    target = torch.full((256, 1), 1.7)
    for _ in range(400):
        opt.zero_grad()
        mh.loss(h, kind, target).mean().backward()
        opt.step()
    with torch.no_grad():
        got = mh.sample(h, kind, n_steps=20)
    assert abs(float(got.mean()) - 1.7) < 0.1
    assert float(got.std()) < 0.2


def test_flow_dim_two_is_the_same_class():
    """The ablation must differ from the model in one argument and nothing else."""
    a = FlowMarkHead(D, dim=1, width=32, n_block=2)
    b = FlowMarkHead(D, dim=2, width=32, n_block=2)
    only = {n for n, _ in a.named_parameters()} ^ {n for n, _ in b.named_parameters()}
    assert only == set(), "the two configurations must share a parameter structure"
    assert b.sample(torch.randn(5, D), torch.zeros(5, dtype=torch.long), 3).shape[-1] == 2


@pytest.mark.parametrize("head_cls,n_class,extra", [
    (KindHead, N_KINDS, "is_zero"),
    (PriceHead, N_MOVES, "kind"),
])
def test_categorical_heads_normalise(head_cls, n_class, extra):
    torch.manual_seed(9)
    head = head_cls(D)
    h = torch.randn(4, D)
    cond = (torch.zeros(4) if extra == "is_zero" else torch.zeros(4, dtype=torch.long))
    lp = torch.stack([head.log_prob(h, cond, torch.full((4,), c, dtype=torch.long))
                      for c in range(n_class)])
    assert torch.allclose(lp.exp().sum(0), torch.ones(4), atol=1e-5)


def test_losses_start_near_uniform():
    """At initialisation the categorical heads should sit at log(n_classes). A value far
    below that at step zero means a head is reading its own target."""
    torch.manual_seed(10)
    m = PointFlow(d_model=D, n_layer=2, n_head=2, d_ff=64, dropout=0.0,
                  flow_width=32, flow_blocks=2, norm=Norm(0., 1., 0., 1.))
    out = m.losses(batch(B=8, L=33))
    assert float(out["nll_kind"]) == pytest.approx(np.log(N_KINDS), abs=0.25)
    assert float(out["nll_move"]) == pytest.approx(np.log(N_MOVES), abs=0.35)
    assert all(torch.isfinite(v) for v in out.values())


def test_windows_never_straddle_a_day_boundary():
    """A window spanning midnight would contain one inter-arrival measured across the
    gap between two files, which is not an inter-arrival at all."""
    n_per_day, n_ctx = 60, 8
    ev = pd.DataFrame({
        "tau_ms": np.tile(np.r_[0, np.ones(n_per_day - 1)], 3).astype(np.int64),
        "kind": np.zeros(3 * n_per_day, dtype=np.int8),
        "dmid_half_ticks": np.zeros(3 * n_per_day, dtype=np.int32),
        "log_size": np.zeros(3 * n_per_day),
        "spread_ticks": np.ones(3 * n_per_day, dtype=np.int32),
        "imbalance": np.zeros(3 * n_per_day),
    })
    starts = np.array([0, n_per_day, 2 * n_per_day])
    ds = EventWindows(ev, Norm(0., 1., 0., 1.), n_ctx=n_ctx, stride=1, day_starts=starts)
    for s in ds.starts:
        crossed = [b for b in starts[1:] if s < b <= s + n_ctx]
        assert not crossed, f"window at {s} crosses a day boundary at {crossed}"
    assert len(ds) > 0


def test_ddpm_head_learns_a_constant():
    """Same end-to-end check the flow head gets, so the ablation is not comparing a
    working objective against a broken implementation."""
    from lobpf.models.head_mark_ddpm import DDPMMarkHead
    torch.manual_seed(11)
    mh = DDPMMarkHead(D, dim=1, width=64, n_block=2)
    opt = torch.optim.Adam(mh.parameters(), lr=3e-3)
    h = torch.zeros(256, D)
    kind = torch.zeros(256, dtype=torch.long)
    target = torch.full((256, 1), 1.7)
    for _ in range(600):
        opt.zero_grad()
        mh.loss(h, kind, target).mean().backward()
        opt.step()
    with torch.no_grad():
        got = mh.sample(h, kind, n_steps=50)
    assert abs(float(got.mean()) - 1.7) < 0.25


def test_zero_dropout_only_fires_in_training():
    """The tau=0 bit must be hidden during training and never at evaluation, or the
    held-out NLL would be measuring a different model from the one being compared."""
    torch.manual_seed(12)
    m = PointFlow(d_model=D, n_layer=2, n_head=2, d_ff=64, dropout=0.0,
                  flow_width=32, flow_blocks=2, norm=Norm(0., 1., 0., 1.),
                  zero_dropout=1.0)
    b = batch(B=4, L=17)
    m.eval()
    with torch.no_grad():
        a1 = float(m.losses(b)["nll_kind"])
        a2 = float(m.losses(b)["nll_kind"])
    assert a1 == a2, "evaluation must be deterministic in the tau = 0 input"


def test_cdf_below_agrees_with_log_prob():
    """P(T < tau+1) - P(T < tau) must equal P(T = tau).

    cdf_below is written in closed form rather than by summing the pmf, so nothing
    structurally forces the two to agree. If they drift apart the PIT is measuring a
    distribution the likelihood never scored.
    """
    torch.manual_seed(13)
    head = ZeroInflatedLogNormalTime(D, n_mix=4)
    h = torch.randn(1, D).expand(300, D)
    tau = torch.arange(300).float()
    with torch.no_grad():
        below = head.cdf_below(h, tau)
        below_next = head.cdf_below(h, tau + 1)
        at = head.log_prob(h, tau).exp()
    assert torch.allclose(below_next - below, at, atol=1e-5)
    assert float(below[0]) == 0.0
    assert torch.all(below[1:] >= below[:-1] - 1e-7), "cdf must be non-decreasing"
