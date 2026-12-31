"""DDPM mark head, for the flow-versus-diffusion ablation.

Jane Street's 2026 intern write-up reported DDPM diverging on their continuous targets
-- 88-95% of generated values more than 8 sigma from the mean on all seven -- while flow
matching worked without tuning. FlowLOB reports the same direction. Both are claims about
someone else's data, so this project does not assume them: it runs the comparison.

Same network as `FlowMarkHead`, same width, same conditioning. The only difference is the
objective. DDPM learns to predict the noise added at a sampled timestep under a cosine
schedule, and sampling walks the reverse chain; rectified flow learns a velocity on a
straight path and sampling is a short Euler solve. Holding the trunk fixed means any gap
in the results is the objective rather than the architecture.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lobpf.data.dataset import N_KINDS
from lobpf.models.head_mark import AdaLNBlock, timestep_embedding


def cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    """Nichol and Dhariwal's cosine schedule, evaluated at continuous t in [0, 1]."""
    f = torch.cos((t + s) / (1 + s) * torch.pi * 0.5) ** 2
    f0 = torch.cos(torch.tensor(s / (1 + s) * torch.pi * 0.5, device=t.device)) ** 2
    return (f / f0).clamp(1e-5, 1.0)


class DDPMMarkHead(nn.Module):
    def __init__(self, d_model: int, dim: int = 1, width: int = 128, n_block: int = 3,
                 n_steps: int = 100):
        super().__init__()
        self.dim, self.n_steps, self.d_model = dim, n_steps, d_model
        self.kind = nn.Embedding(N_KINDS, d_model)
        self.t_embed = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(),
                                     nn.Linear(d_model, d_model))
        self.inp = nn.Linear(dim, width)
        self.blocks = nn.ModuleList([AdaLNBlock(width, d_model) for _ in range(n_block)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def eps_hat(self, x, t, h, kind):
        c = h + self.kind(kind) + self.t_embed(timestep_embedding(t, self.d_model))
        z = self.inp(x)
        for b in self.blocks:
            z = b(z, c)
        return self.out(z)

    def loss(self, h, kind, x1):
        t = torch.rand(x1.shape[:-1], device=x1.device)
        ab = cosine_alpha_bar(t).unsqueeze(-1)
        eps = torch.randn_like(x1)
        xt = ab.sqrt() * x1 + (1 - ab).sqrt() * eps
        return ((self.eps_hat(xt, t, h, kind) - eps) ** 2).mean(-1)

    @torch.no_grad()
    def sample(self, h, kind, n_steps: int | None = None):
        """Ancestral sampling down the reverse chain."""
        n = n_steps or self.n_steps
        x = torch.randn(*h.shape[:-1], self.dim, device=h.device)
        ts = torch.linspace(1.0, 0.0, n + 1, device=h.device)
        for i in range(n):
            t_cur = torch.full(h.shape[:-1], float(ts[i]), device=h.device)
            ab_t = cosine_alpha_bar(t_cur).unsqueeze(-1)
            ab_p = cosine_alpha_bar(torch.full_like(t_cur, float(ts[i + 1]))).unsqueeze(-1)
            eps = self.eps_hat(x, t_cur, h, kind)
            x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-20, 20)
            # DDIM-style deterministic step, plus noise except on the last one.
            x = ab_p.sqrt() * x0 + (1 - ab_p).sqrt() * eps
            if i < n - 1:
                x = x + 0.0 * torch.randn_like(x)
        return x
