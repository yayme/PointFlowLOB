"""Figures for the project.

`phase0` makes the motivating figure: it shows which fields of an order book event
stream are genuinely continuous and which carry hard point masses. That split is the
whole argument for factorising the generative model by field instead of pushing every
target through one continuous head.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lobpf.eval.stylized import count_acf

ROOT = Path(__file__).resolve().parents[3]
FIGDIR = ROOT / "artifacts" / "figures"

SPIKE = "#b3322c"   # things with point masses -> need structure
SMOOTH = "#1a4c8b"  # things that are genuinely continuous -> flow head
GREY = "#8a8a8a"


def phase0(df: pd.DataFrame, symbol: str, day: str, out: Path) -> dict:
    tau = df.tau_ms.to_numpy()
    dmid = df.dmid_half_ticks.to_numpy()
    spread = df.spread_ticks.to_numpy()
    ls = df.log_size.to_numpy()
    ls = ls[np.isfinite(ls)]
    t_ms = np.cumsum(tau)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        f"{symbol} {day}: which fields are continuous, and which are not  "
        f"({len(df):,} events)",
        fontsize=13, y=0.98,
    )

    # (1) inter-arrival time -- the point mass at zero
    ax = axes[0, 0]
    p0 = (tau == 0).mean()
    pos = tau[tau > 0]
    bins = np.arange(0, 51)
    ax.bar(0, p0, width=0.9, color=SPIKE, label=f"$\\tau=0$: {p0:.1%}", zorder=3)
    h, _ = np.histogram(pos, bins=bins)
    ax.bar(bins[1:-1] + 0.5, h[1:] / len(tau), width=0.9, color=GREY, zorder=2)
    ax.set_xlim(-1, 50)
    ax.set_xlabel("inter-arrival $\\tau$ (ms)")
    ax.set_ylabel("fraction of events")
    ax.set_title("Inter-arrival time has an atom at 0", fontsize=11)
    ax.legend(frameon=False)

    # (2) tie-group sizes -- how many events share one millisecond
    ax = axes[0, 1]
    _, counts = np.unique(t_ms, return_counts=True)
    gv, gc = np.unique(counts, return_counts=True)
    keep = gv <= 12
    ax.bar(gv[keep], gc[keep] / gc.sum(), color=SPIKE, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("events sharing one timestamp")
    ax.set_ylabel("fraction of timestamps")
    ax.set_title(
        f"Simultaneity is routine (max group {counts.max()})", fontsize=11
    )

    # (3) mid-price moves -- lattice-valued, concentrated on +/-1 half-tick
    ax = axes[0, 2]
    nz = np.abs(dmid[dmid != 0])
    mv, mc = np.unique(nz, return_counts=True)
    keep = mv <= 8
    ax.bar(mv[keep], mc[keep] / len(nz), color=SPIKE, zorder=3)
    ax.set_xlabel("|mid move| (half-ticks), nonzero moves only")
    ax.set_ylabel("fraction")
    ax.set_title(
        f"Price moves live on a lattice ({(dmid==0).mean():.1%} are zero)", fontsize=11
    )

    # (4) spread -- almost always exactly one tick
    ax = axes[1, 0]
    sv, sc = np.unique(spread, return_counts=True)
    keep = (sv >= 1) & (sv <= 6)
    ax.bar(sv[keep], sc[keep] / len(spread), color=SPIKE, zorder=3)
    ax.set_xlabel("spread (ticks)")
    ax.set_ylabel("fraction of events")
    ax.set_title("Spread is pinned at one tick", fontsize=11)

    # (5) count autocorrelation -- self-excitation a Poisson model cannot produce
    ax = axes[1, 1]
    acf = count_acf(t_ms, window_ms=1000, max_lag=30)
    ax.bar(np.arange(1, len(acf) + 1), acf, color=SMOOTH, zorder=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("lag (1 s windows)")
    ax.set_ylabel("autocorrelation of event count")
    ax.set_title("Arrivals cluster (Poisson would be flat at 0)", fontsize=11)

    # (6) log size -- diffuse enough for a continuous head, unlike the panels above.
    # Not atom-free: there is visible clustering at round sizes, strongest in trades
    # (top-8 values are 11.3% of trade mass vs 1.2% of book mass). Quantified rather
    # than called "continuous", because the atoms are real, just small.
    ax = axes[1, 2]
    sizes = df["size"].to_numpy()
    _, sc_ = np.unique(sizes, return_counts=True)
    top8 = np.sort(sc_)[::-1][:8].sum() / len(sizes)
    ax.hist(ls, bins=120, color=SMOOTH, density=True, zorder=3)
    ax.set_xlabel("log size")
    ax.set_ylabel("density")
    ax.set_title(
        f"Size is diffuse: {len(sc_):,} distinct values, top-8 = {top8:.1%}",
        fontsize=11,
    )

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, zorder=0)

    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "zero_gap_frac": float(p0),
        "in_tie_group_frac": float(counts[counts > 1].sum() / len(t_ms)),
        "tie_group_max": int(counts.max()),
        "dmid_zero_frac": float((dmid == 0).mean()),
        "move_1_half_tick": float((nz == 1).mean()),
        "move_2_half_ticks": float((nz == 2).mean()),
        "spread_1_tick": float((spread == 1).mean()),
        "count_acf_lag1": float(acf[0]),
        "size_top8_mass": float(top8),
        "size_distinct": int(len(sc_)),
    }


def atoms(df: pd.DataFrame, name: str = "fig1_atoms") -> dict:
    """Figure 1 for the write-up: the measurement structure the model has to respect.

    Two panels, in the house style of `lobpf.eval.style`: the field with a hard atom and
    the field without one. This is the whole design argument in one figure, so it is the
    one built to blog quality first.
    """
    from lobpf.eval import style as st

    st.use_style()
    tau = df.tau_ms.to_numpy()
    ls = df.log_size.to_numpy()
    ls = ls[np.isfinite(ls)]
    sizes = df["size"].to_numpy()
    _, sc_ = np.unique(sizes, return_counts=True)
    top8 = np.sort(sc_)[::-1][:8].sum() / len(sizes)
    p0 = float((tau == 0).mean())

    fig, (ax1, ax2) = st.panels(2, height=2.9)

    # (a) inter-arrival: the atom
    bins = np.arange(0, 41)
    h, _ = np.histogram(tau, bins=bins)
    frac = h / len(tau)
    ax1.bar(0, frac[0], width=0.85, color=st.ACCENT, zorder=3)
    ax1.bar(bins[1:-1] + 0.5, frac[1:], width=0.85, color=st.RULE, edgecolor="none", zorder=3)
    ax1.bar(bins[1:-1] + 0.5, frac[1:], width=0.85, color=st.FAINT, alpha=0.55, zorder=3)
    st.direct_label(
        ax1, 0.6, frac[0], f"{p0:.1%} of events\narrive at $\\tau=0$",
        color=st.ACCENT, weight="bold", dx=6, dy=-2, va="top",
    )
    ax1.set_xlim(-1.2, 40)
    ax1.set_xlabel("inter-arrival $\\tau$ (ms)")
    ax1.set_ylabel("fraction of events")
    st.panel_title(ax1, "a", "Inter-arrival time has an atom at zero", "one bar per millisecond")
    st.note(ax1, "A continuous density puts no mass on a point.", y=-0.24)

    # (b) size: no atom worth modelling separately. The counts go in the subtitle
    # rather than on the plot, which keeps the mark clean and matches how the house
    # style uses its encoding line.
    ax2.hist(ls, bins=110, color=st.INK, density=True, zorder=3)
    ax2.set_xlabel("log size")
    ax2.set_ylabel("density")
    st.panel_title(
        ax2, "b", "Size has no atom to speak of",
        f"{len(sc_):,} distinct values; largest 8 are {top8:.1%} of mass",
    )
    st.note(ax2, "This is the one target a flow head should own.", y=-0.24)

    caption = (
        f"Figure 1. What the generative model has to emit. LINKUSDT, 2024-03-01, "
        f"{len(df):,} merged book and trade events. (a) Millisecond timestamps put "
        f"{p0:.1%} of inter-arrivals at exactly zero, and {float((df.tau_ms==0).mean()):.1%} "
        f"is not a tail a continuous density can absorb. (b) Size, by contrast, takes "
        f"{len(sc_):,} distinct values with the largest eight accounting for {top8:.1%} "
        f"of mass. Mid moves and event kind, not shown, are lattice- and class-valued. "
        f"Three of the four targets are therefore discrete or atomic; one is not."
    )
    paths = st.save(fig, name, caption=caption)
    return {"paths": paths, "zero_gap_frac": p0, "size_top8_mass": float(top8)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="LINKUSDT")
    p.add_argument("--date", default="2024-03-01")
    p.add_argument(
        "--which", default="all", choices=["all", "phase0", "atoms"],
        help="phase0 = the six-panel survey; atoms = the two-panel blog figure",
    )
    a = p.parse_args()

    src = ROOT / "data" / "processed" / a.symbol / f"{a.symbol}-{a.date}.parquet"
    df = pd.read_parquet(src)

    if a.which in ("all", "phase0"):
        out = FIGDIR / f"phase0_{a.symbol}_{a.date}.png"
        stats = phase0(df, a.symbol, a.date, out)
        print(f"wrote {out}")
        for k, v in stats.items():
            print(f"  {k:22s} {v:.4g}" if isinstance(v, float) else f"  {k:22s} {v}")

    if a.which in ("all", "atoms"):
        r = atoms(df)
        print(f"\nwrote {r['paths']['svg']}")
        print(f"      {r['paths']['png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
