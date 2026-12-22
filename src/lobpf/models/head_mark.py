"""Rectified flow matching head for the continuous marks, AdaLN-conditioned.

Rectified flow (Liu et al. 2022) trains a velocity field on straight paths between noise
and data:

    x0 ~ N(0, I),  x_t = (1 - t) x0 + t x1,  target velocity  u = x1 - x0

so the regression target is constant along each path and the learned ODE is close to
straight, which is why ~10 Euler steps are enough. Conditioning is AdaLN, as in DiT
(Peebles and Xie 2023): the context produces a per-block scale, shift and gate on a
normalised activation rather than being concatenated to the input.

`dim` is a constructor argument for one reason. With `dim=1` the head models log size
and inter-arrival time is handled by its own discrete head; with `dim=2` the same head,
same width, same budget, additionally swallows tau as a continuous channel. That second
configuration is the ablation this project is built to run, and keeping it one class
means the comparison cannot be confounded by an architecture difference.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from lobpf.data.dataset import N_KINDS


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    a = t.unsqueeze(-1) * freq
    return torch.cat([a.cos(), a.sin()], dim=-1)


class AdaLNBlock(nn.Module):
    def __init__(self, width: int, d_cond: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.mod = nn.Linear(d_cond, 3 * width)
        # Zero-init the modulation so each block starts as the identity. A residual
        # branch that begins at zero is the standard DiT initialisation and it matters
        # here: an untrained velocity field that is not near zero makes the first ODE
        # solves diverge before the loss has taught it anything.
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(c).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class FlowMarkHead(nn.Module):
    def __init__(self, d_model: int, dim: int = 1, width: int = 128, n_block: int = 3):
        super().__init__()
        self.dim = dim
        self.kind = nn.Embedding(N_KINDS, d_model)
        self.t_embed = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(),
                                     nn.Linear(d_model, d_model))
        self.d_model = d_model
        self.inp = nn.Linear(dim, width)
        self.blocks = nn.ModuleList([AdaLNBlock(width, d_model) for _ in range(n_block)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def cond(self, h: torch.Tensor, kind: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return h + self.kind(kind) + self.t_embed(timestep_embedding(t, self.d_model))

    def velocity(self, x: torch.Tensor, t: torch.Tensor, h, kind) -> torch.Tensor:
        c = self.cond(h, kind, t)
        z = self.inp(x)
        for b in self.blocks:
            z = b(z, c)
        return self.out(z)

    def loss(self, h: torch.Tensor, kind: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Mean squared error against the straight-path velocity, per position."""
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[:-1], device=x1.device)
        xt = (1 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        return ((self.velocity(xt, t, h, kind) - (x1 - x0)) ** 2).mean(-1)

    @torch.no_grad()
    def sample(self, h: torch.Tensor, kind: torch.Tensor, n_steps: int = 10) -> torch.Tensor:
        """Euler integration of the learned ODE from t = 0 to t = 1."""
        x = torch.randn(*h.shape[:-1], self.dim, device=h.device)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full(h.shape[:-1], i * dt, device=h.device)
            x = x + dt * self.velocity(x, t, h, kind)
        return x
