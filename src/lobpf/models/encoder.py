"""Causally masked transformer over the event history.

Input at position i is a description of event i. Output `h_i` is the context used to
predict event i+1, so the mask must be strictly causal: position i may attend to
0..i and never to i+1.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from lobpf.data.dataset import N_KINDS, N_MOVES


class EventEmbedding(nn.Module):
    """(tau, kind, price move, size, spread, imbalance) -> d_model."""

    def __init__(self, d_model: int):
        super().__init__()
        self.kind = nn.Embedding(N_KINDS, d_model)
        self.move = nn.Embedding(N_MOVES, d_model)
        # 5 scalars: log tau, the zero-tau flag, log size, spread, imbalance.
        # The zero flag is given explicitly rather than left for the network to read off
        # log_tau: it is the single most predictive bit in the stream and standardising
        # log1p(0) puts it at an unremarkable place on the scalar axis.
        self.scalars = nn.Linear(5, d_model)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        s = torch.stack([b["log_tau"], b["is_zero"], b["log_size"],
                         b["spread"], b["imb"]], dim=-1)
        return self.out(self.kind(b["kind"]) + self.move(b["move"]) + self.scalars(s))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class Encoder(nn.Module):
    def __init__(self, d_model: int = 128, n_layer: int = 4, n_head: int = 4,
                 d_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.embed = EventEmbedding(d_model)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_head, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, n_layer, norm=nn.LayerNorm(d_model))
        self.d_model = d_model

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.pos(self.embed(b))
        n = x.size(1)
        mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
        return self.tf(x, mask=mask, is_causal=True)
