"""Ablation: inter-arrival time folded into the flow head as one more continuous channel.

This is the configuration the project exists to argue against, and it is the one Jane
Street's 2026 intern write-up reported clumping at point masses. Everything is held
fixed against `PointFlow` except the one thing under test:

| | PointFlow | AblationJoint |
|---|---|---|
| encoder | same | same |
| kind head | categorical, conditioned on tau = 0 | categorical, conditioned on h alone |
| price head | categorical | categorical |
| continuous head | flow, dim 1: log size | flow, dim 2: log size **and** time |
| time | zero-inflated pmf over integer ms | the second flow channel |

Two choices here are deliberately generous to the ablation, because a comparison worth
reporting has to beat the strongest version of the thing it is beating:

* Time enters the flow as standardised `log1p(tau)`, not raw milliseconds. Raw
  milliseconds with a p99 of 298 and a tail in the tens of thousands would fail for
  reasons that have nothing to do with the atom.
* The kind head loses its `tau = 0` input because that bit is not available before the
  flow runs. That is not a handicap imposed on it, it is a consequence of the design:
  once time lives in the continuous head you cannot condition on a tie before drawing
  one. Part of what the discrete head buys is the ordering it makes possible.

Likelihoods are not comparable between the two and that is itself the finding. One
model reports a probability of an integer millisecond; the other reports a density over
a continuous line and assigns probability zero to every exact tie in the data. They are
compared on free-running stylised facts and marginal distances instead.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from lobpf.data.dataset import Norm
from lobpf.models.encoder import Encoder
from lobpf.models.head_kind import KindHead
from lobpf.models.head_mark import FlowMarkHead
from lobpf.models.head_price import PriceHead


class AblationJoint(nn.Module):
    def __init__(self, d_model: int = 128, n_layer: int = 4, n_head: int = 4,
                 d_ff: int = 512, dropout: float = 0.1, flow_width: int = 128,
                 flow_blocks: int = 3, norm: Norm | None = None, **_ignored):
        super().__init__()
        self.encoder = Encoder(d_model, n_layer, n_head, d_ff, dropout)
        self.kind = KindHead(d_model)
        self.price = PriceHead(d_model)
        self.mark = FlowMarkHead(d_model, dim=2, width=flow_width, n_block=flow_blocks)
        self.norm = norm
        self.cfg = dict(d_model=d_model, n_layer=n_layer, n_head=n_head, d_ff=d_ff,
                        dropout=dropout, flow_width=flow_width, flow_blocks=flow_blocks)

    def losses(self, b: dict[str, torch.Tensor], flow_weight: float = 1.0) -> dict:
        h = self.encoder(b)[:, :-1]
        tgt = {k: v[:, 1:] for k, v in b.items()}

        # No tau = 0 flag: it is not knowable before the continuous head has run.
        zeros = torch.zeros_like(tgt["is_zero"])
        nll_kind = -self.kind.log_prob(h, zeros, tgt["kind"]).mean()
        nll_move = -self.price.log_prob(h, tgt["kind"], tgt["move"]).mean()

        x1 = torch.stack([tgt["log_size"], tgt["log_tau"]], dim=-1)
        flow = self.mark.loss(h, tgt["kind"], x1).mean()

        return {
            "nll_kind": nll_kind,
            "nll_move": nll_move,
            "flow_mse": flow,
            "nll_total": nll_kind + nll_move,     # time is absent by construction
            "loss": nll_kind + nll_move + flow_weight * flow,
        }

    @torch.no_grad()
    def sample(self, seed: dict[str, torch.Tensor], n_new: int, n_ctx: int = 128,
               flow_steps: int = 10) -> dict[str, torch.Tensor]:
        self.eval()
        cur = {k: v.clone() for k, v in seed.items()}
        out = {k: [] for k in ("tau", "kind", "move", "log_size")}
        nz = self.norm

        for _ in range(n_new):
            h = self.encoder(cur)[:, -1]
            kind = self.kind.sample(h, torch.zeros(h.shape[:-1], device=h.device))
            move = self.price.sample(h, kind)
            x = self.mark.sample(h, kind, n_steps=flow_steps)
            size, log_tau = x[..., 0], x[..., 1]

            # Back to milliseconds, then to the integer grid the data lives on. Rounding
            # is the only way a continuous channel can land on an exact tie, which is
            # the whole question: it has to pile enough density below half a millisecond.
            tau = torch.expm1(log_tau * nz.log_tau_std + nz.log_tau_mean).clamp_min(0.0)
            tau = torch.round(tau)

            for k, v in (("tau", tau), ("kind", kind), ("move", move), ("log_size", size)):
                out[k].append(v)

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
                    "state": self.state_dict(), "kind": "ablation_joint"}, path)

    @staticmethod
    def load(path, map_location="cpu") -> "AblationJoint":
        ck = torch.load(path, map_location=map_location, weights_only=False)
        m = AblationJoint(**ck["cfg"], norm=Norm.from_dict(ck["norm"]))
        m.load_state_dict(ck["state"])
        return m
