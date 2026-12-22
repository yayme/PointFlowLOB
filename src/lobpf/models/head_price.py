"""Categorical head over the mid-price move, in clipped half-ticks.

A mid-price move lives on a lattice and almost all of its mass sits on a few values.
Modelling it as a category represents that exactly. This is the same argument as the
atom at tau = 0, applied to a variable where the answer is uncontroversial -- which is
precisely why it is worth doing here too, and why the ablation that folds tau into a
continuous head is the interesting one rather than this.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lobpf.data.dataset import N_KINDS, N_MOVES


class PriceHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.kind = nn.Embedding(N_KINDS, d_model)
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_MOVES))

    def logits(self, h: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
        return self.net(h + self.kind(kind))

    def log_prob(self, h, kind, move) -> torch.Tensor:
        return torch.log_softmax(self.logits(h, kind), -1).gather(
            -1, move.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def sample(self, h, kind) -> torch.Tensor:
        p = torch.softmax(self.logits(h, kind), -1)
        return torch.multinomial(p.reshape(-1, N_MOVES), 1).reshape(p.shape[:-1])
