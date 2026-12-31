"""The model: one causal encoder, four heads, one autoregressive sampler.

Factorisation at each position, conditioned on the history h:

    p(tau, kind, move, size | h)
        = p(tau | h)                 zero-inflated log-normal mixture, discrete in ms
        * p(kind | h, [tau = 0])     categorical over 5 event kinds
        * p(move | h, kind)          categorical over clipped half-tick moves
        * p(size | h, kind)          rectified flow

The ordering is not arbitrary. Time comes first because whether the next message is
simultaneous with the last one is the strongest single predictor of what it is; kind
before move and size because a trade and a quote revision put mass in different places.

**The mark head does not give a likelihood.** Flow matching is trained by regression on
a velocity field, and recovering an exact log-density costs an ODE solve with the
instantaneous change-of-variables trick. So `nll_total` covers time, kind and move only,
and the size head is reported as its own training loss plus sample-based distances to
the real marginal. Rolling one number out of the three that are comparable and one that
is not would make the results table meaningless; this was decided in Phase 1 and the
baselines are scored the same way.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lobpf.data.dataset import MOVE_CLIP, N_KINDS, N_MOVES, Norm
from lobpf.models.encoder import Encoder
from lobpf.models.head_kind import KindHead
from lobpf.models.head_mark import FlowMarkHead
from lobpf.models.head_mark_ddpm import DDPMMarkHead
from lobpf.models.head_price import PriceHead
from lobpf.models.head_time import ZeroInflatedLogNormalTime


class PointFlow(nn.Module):
    def __init__(self, d_model: int = 128, n_layer: int = 4, n_head: int = 4,
                 d_ff: int = 512, n_mix: int = 8, dropout: float = 0.1,
                 flow_width: int = 128, flow_blocks: int = 3, norm: Norm | None = None,
                 mark_head: str = "flow", zero_dropout: float = 0.0):
        super().__init__()
        self.encoder = Encoder(d_model, n_layer, n_head, d_ff, dropout)
        self.time = ZeroInflatedLogNormalTime(d_model, n_mix)
        self.kind = KindHead(d_model)
        self.price = PriceHead(d_model)
        head = {"flow": FlowMarkHead, "ddpm": DDPMMarkHead}[mark_head]
        self.mark = head(d_model, dim=1, width=flow_width, n_block=flow_blocks)
        # Dropout on the tau = 0 bit the kind head reads. eval/drift.py showed p0
        # climbing from its calibrated 0.362 to 0.534 along a chain as the context fills
        # with generated events, so the model over-reads its own tie history. Training
        # with that bit sometimes hidden is the cheapest test of whether breaking the
        # feedback path removes the drift.
        self.zero_dropout = zero_dropout
        self.norm = norm
        self.cfg = dict(d_model=d_model, n_layer=n_layer, n_head=n_head, d_ff=d_ff,
                        n_mix=n_mix, dropout=dropout, flow_width=flow_width,
                        flow_blocks=flow_blocks, mark_head=mark_head,
                        zero_dropout=zero_dropout)

    def losses(self, b: dict[str, torch.Tensor], flow_weight: float = 1.0) -> dict:
        """Teacher-forced losses. Position i of the context predicts event i+1."""
        h = self.encoder(b)[:, :-1]                      # context up to i
        tgt = {k: v[:, 1:] for k, v in b.items()}        # event i+1

        nll_time = -self.time.log_prob(h, tgt["tau"]).mean()
        iz = tgt["is_zero"]
        if self.training and self.zero_dropout > 0:
            keep = (torch.rand_like(iz) >= self.zero_dropout).float()
            iz = iz * keep
        nll_kind = -self.kind.log_prob(h, iz, tgt["kind"]).mean()
        nll_move = -self.price.log_prob(h, tgt["kind"], tgt["move"]).mean()
        flow = self.mark.loss(h, tgt["kind"], tgt["log_size"].unsqueeze(-1)).mean()

        return {
            "nll_time": nll_time,
            "nll_kind": nll_kind,
            "nll_move": nll_move,
            "flow_mse": flow,
            "nll_total": nll_time + nll_kind + nll_move,
            "loss": nll_time + nll_kind + nll_move + flow_weight * flow,
        }

    @torch.no_grad()
    def sample(self, seed: dict[str, torch.Tensor], n_new: int, n_ctx: int = 128,
               flow_steps: int = 10) -> dict[str, torch.Tensor]:
        """Autoregressive rollout from a seed window.

        Spread and imbalance are carried forward from the last seed event rather than
        generated. They are book state, not marks: reproducing them would mean running a
        matching engine, and the stylised facts this is scored on are all functions of
        the four fields the model does emit. Stated here because it is the kind of thing
        that is invisible in a results table.
        """
        self.eval()
        cur = {k: v.clone() for k, v in seed.items()}
        out = {k: [] for k in ("tau", "kind", "move", "log_size")}

        for _ in range(n_new):
            h = self.encoder(cur)[:, -1]                 # context after the last event
            tau = self.time.sample(h)
            kind = self.kind.sample(h, (tau == 0).float())
            move = self.price.sample(h, kind)
            size = self.mark.sample(h, kind, n_steps=flow_steps).squeeze(-1)

            for k, v in (("tau", tau), ("kind", kind), ("move", move), ("log_size", size)):
                out[k].append(v)

            nz = self.norm
            log_tau = (torch.log1p(tau) - nz.log_tau_mean) / nz.log_tau_std
            step = {
                "tau": tau, "kind": kind, "move": move, "log_size": size,
                "log_tau": log_tau, "is_zero": (tau == 0).float(),
                "spread": cur["spread"][:, -1], "imb": cur["imb"][:, -1],
            }
            cur = {k: torch.cat([cur[k][:, -n_ctx + 1:], step[k].unsqueeze(1)], dim=1)
                   for k in cur}

        return {k: torch.stack(v, dim=1) for k, v in out.items()}

    def save(self, path) -> None:
        torch.save({"cfg": self.cfg, "norm": self.norm.as_dict(),
                    "state": self.state_dict()}, path)

    @staticmethod
    def load(path, map_location="cpu") -> "PointFlow":
        ck = torch.load(path, map_location=map_location, weights_only=False)
        m = PointFlow(**ck["cfg"], norm=Norm.from_dict(ck["norm"]))
        m.load_state_dict(ck["state"])
        return m
