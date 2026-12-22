"""Stylised facts of an order book event stream.

Every model, baseline and the real data go through `measure()`, so the results table is
produced by one code path. HRT flagged defining meaningful metrics as the hard part of
their generative work, so these are fixed before any model exists.

The facts chosen are the ones the real data actually exhibits (measured on LINKUSDT
2024-03-01, 3.44M events):

  zero_gap_frac     0.346   ms timestamps put a hard point mass at tau = 0
  tie_group_mean    1.53    events per distinct timestamp, max group 288
  dmid 1 half-tick  0.758   of nonzero mid moves; 2 half-ticks 0.178  ("pennying")
  spread 1 tick     0.912   of observations

A generator that misses the point masses will match the means and fail here.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from lobpf.data.build_stream import KIND_NAMES, N_KINDS

# Mid moves beyond this many half-ticks are pooled into a tail bucket.
MOVE_CLIP = 6
SPREAD_CLIP = 5


def _hist_frac(x: np.ndarray, values: np.ndarray) -> dict[int, float]:
    """Fraction of `x` equal to each of `values`; the last bucket absorbs the tail."""
    n = max(len(x), 1)
    out = {int(v): float((x == v).sum()) / n for v in values[:-1]}
    out[int(values[-1])] = float((x >= values[-1]).sum()) / n
    return out


def fano_factor(t_ms: np.ndarray, window_ms: int = 1000) -> float:
    """Variance-to-mean ratio of event counts per window. 1.0 = Poisson, >1 = bursty."""
    if len(t_ms) < 2:
        return float("nan")
    span = t_ms[-1] - t_ms[0]
    if span <= 0:
        return float("nan")
    edges = np.arange(t_ms[0], t_ms[-1] + window_ms, window_ms)
    counts = np.histogram(t_ms, bins=edges)[0]
    m = counts.mean()
    return float(counts.var() / m) if m > 0 else float("nan")


def count_acf(t_ms: np.ndarray, window_ms: int = 1000, max_lag: int = 20) -> np.ndarray:
    """Autocorrelation of windowed event counts. Nonzero at lag>0 means self-excitation."""
    if len(t_ms) < 2 or t_ms[-1] <= t_ms[0]:
        return np.full(max_lag, np.nan)
    edges = np.arange(t_ms[0], t_ms[-1] + window_ms, window_ms)
    c = np.histogram(t_ms, bins=edges)[0].astype(np.float64)
    c -= c.mean()
    denom = (c * c).sum()
    if denom <= 0:
        return np.full(max_lag, np.nan)
    return np.array([float((c[:-k] * c[k:]).sum() / denom) for k in range(1, max_lag + 1)])


def cross_excitation(kind: np.ndarray, horizon: int = 10) -> float:
    """Lift in book-update rate just after a trade, over the unconditional rate.

    1.0 means a trade tells you nothing about the next few events; >1 means trades
    trigger book activity, which is the microstructure effect a Poisson model cannot have.
    """
    from lobpf.data.build_stream import TRADE_BUY

    is_trade = kind >= TRADE_BUY
    is_book = ~is_trade
    base = is_book.mean()
    if base <= 0 or not is_trade.any():
        return float("nan")
    idx = np.flatnonzero(is_trade)
    idx = idx[idx + horizon < len(kind)]
    if idx.size == 0:
        return float("nan")
    # Mean book-update share in the `horizon` events following each trade.
    offs = np.arange(1, horizon + 1)
    after = is_book[idx[:, None] + offs[None, :]].mean()
    return float(after / base)


def measure(
    tau_ms: np.ndarray,
    kind: np.ndarray,
    dmid_half_ticks: np.ndarray,
    log_size: np.ndarray,
    spread_ticks: np.ndarray | None = None,
    *,
    window_ms: int = 1000,
) -> dict[str, float | np.ndarray]:
    """Compute every stylised fact from raw event arrays.

    Takes arrays rather than a DataFrame so synthetic rollouts, which have no book state,
    can be scored without first being materialised into the full schema.
    """
    tau_ms = np.asarray(tau_ms)
    kind = np.asarray(kind)
    dmid = np.asarray(dmid_half_ticks)
    log_size = np.asarray(log_size, dtype=np.float64)

    t_ms = np.cumsum(tau_ms)
    nz = dmid[dmid != 0]
    finite_ls = log_size[np.isfinite(log_size)]

    out: dict[str, float | np.ndarray] = {
        # --- timing -------------------------------------------------------
        "n_events": float(len(tau_ms)),
        "zero_gap_frac": float((tau_ms == 0).mean()),
        "tau_median": float(np.median(tau_ms)),
        "tau_p90": float(np.percentile(tau_ms, 90)),
        "tau_p99": float(np.percentile(tau_ms, 99)),
        "tau_mean": float(tau_ms.mean()),
        "fano_factor": fano_factor(t_ms, window_ms),
        "count_acf": count_acf(t_ms, window_ms),
        "count_acf_lag1": float("nan"),
        # --- marks --------------------------------------------------------
        "dmid_zero_frac": float((dmid == 0).mean()),
        "move_dist": _hist_frac(np.abs(nz), np.arange(1, MOVE_CLIP + 1)) if nz.size else {},
        "log_size_mean": float(finite_ls.mean()) if finite_ls.size else float("nan"),
        "log_size_std": float(finite_ls.std()) if finite_ls.size else float("nan"),
        "log_size_p99": float(np.percentile(finite_ls, 99)) if finite_ls.size else float("nan"),
        # --- kinds and dependence ------------------------------------------
        "kind_dist": {
            KIND_NAMES[k]: float((kind == k).mean()) for k in range(N_KINDS)
        },
        "cross_excitation": cross_excitation(kind),
    }
    acf = out["count_acf"]
    out["count_acf_lag1"] = float(acf[0]) if isinstance(acf, np.ndarray) and acf.size else float("nan")

    if spread_ticks is not None:
        sp = np.asarray(spread_ticks)
        out["spread_dist"] = _hist_frac(sp, np.arange(1, SPREAD_CLIP + 1))

    # Tie structure: how many events share a timestamp.
    _, counts = np.unique(t_ms, return_counts=True)
    out["tie_group_mean"] = float(len(t_ms) / max(len(counts), 1))
    out["tie_group_max"] = float(counts.max()) if counts.size else float("nan")
    out["in_tie_group_frac"] = float(counts[counts > 1].sum() / max(len(t_ms), 1))
    return out


def measure_frame(df: pd.DataFrame, **kw) -> dict[str, float | np.ndarray]:
    """`measure()` for a stream built by `lobpf.data.build_stream`."""
    return measure(
        df.tau_ms.to_numpy(),
        df.kind.to_numpy(),
        df.dmid_half_ticks.to_numpy(),
        df.log_size.to_numpy(),
        df.spread_ticks.to_numpy() if "spread_ticks" in df else None,
        **kw,
    )


# Scalar facts worth putting in a results table, and whether bigger is closer to real.
TABLE_KEYS = (
    "zero_gap_frac",
    "tau_median",
    "tau_p99",
    "fano_factor",
    "count_acf_lag1",
    "dmid_zero_frac",
    "cross_excitation",
    "log_size_std",
    "in_tie_group_frac",
)


def compare(real: Mapping, synth: Mapping) -> pd.DataFrame:
    """Side-by-side of scalar stylised facts, with relative error against the real data."""
    rows = []
    for k in TABLE_KEYS:
        r, s = real.get(k, np.nan), synth.get(k, np.nan)
        denom = abs(r) if abs(r) > 0 else np.nan
        rows.append(
            {"fact": k, "real": r, "synthetic": s, "rel_err": abs(s - r) / denom}
        )
    return pd.DataFrame(rows)
