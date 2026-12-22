"""Categorical head over the five event kinds.

Conditioned on the history and on whether the gap to this event was zero. That second
input is not a free parameter to tune: `eval/ties.py` showed 84% of tied events belong
to one market action -- a sweep continuing on one side, or a quoter revising one side --
so knowing the event is simultaneous with the last one is strong evidence about what
kind of event it is.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lobpf.data.dataset import N_KINDS


class KindHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.zero = nn.Embedding(2, d_model)
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, N_KINDS))

    def logits(self, h: torch.Tensor, is_zero: torch.Tensor) -> torch.Tensor:
        return self.net(h + self.zero(is_zero.long()))

    def log_prob(self, h, is_zero, kind) -> torch.Tensor:
        return torch.log_softmax(self.logits(h, is_zero), -1).gather(
            -1, kind.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def sample(self, h, is_zero) -> torch.Tensor:
        p = torch.softmax(self.logits(h, is_zero), -1)
        return torch.multinomial(p.reshape(-1, N_KINDS), 1).reshape(p.shape[:-1])
