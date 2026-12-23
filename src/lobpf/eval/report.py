"""Build the results table. One command, every baseline, reproducible from the parquet.

    python -m lobpf.eval.report --train 2024-03-01 2024-03-02 2024-03-03 2024-03-04 \
                                --test  2024-03-05

Writes `artifacts/phase1_results.md` and the same numbers as CSV. Phase 2 models are
added to the same table by registering them alongside the baselines, so the model is
always read against the hand-written reference rather than on its own.

**The sanity gate.** The matched-rate Poisson baseline must lose on burstiness and count
autocorrelation and roughly tie on the mark marginals. A homogeneous Poisson process has
Fano factor exactly 1 and zero autocorrelation at every lag, and the marks are drawn
from the same empirical pools as every other baseline, so any other outcome means the
metric is broken rather than the baseline being good. `--check` enforces it and exits
nonzero if it fails, which is what makes this harness trustworthy enough to judge a
model with.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from lobpf.baselines import BASELINES, Sample, categorical_nll
from lobpf.data.dataset import MOVE_CLIP, N_MOVES
from lobpf.data.build_stream import N_KINDS, PROCESSED
from lobpf.eval.distances import mark_distances
from lobpf.eval.stylized import TABLE_KEYS, measure

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "artifacts"

# Facts a timing model is responsible for, as opposed to ones the shared mark law fixes.
TIMING_FACTS = ("zero_gap_frac", "tau_median", "tau_p99", "fano_factor",
                "count_acf_lag1", "in_tie_group_frac")


def load(symbol: str, days: list[date]) -> pd.DataFrame:
    frames = []
    for d in days:
        p = PROCESSED / symbol / f"{symbol}-{d.isoformat()}.parquet"
        if not p.exists():
            raise SystemExit(f"missing {p}\nrun: python -m lobpf.data.build_stream --dates {d}")
        frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)


def as_sample(df: pd.DataFrame) -> Sample:
    return Sample(
        tau_ms=df.tau_ms.to_numpy(),
        kind=df.kind.to_numpy(),
        dmid_half_ticks=df.dmid_half_ticks.to_numpy(),
        log_size=df.log_size.to_numpy(),
    )


def measure_sample(s: Sample) -> dict:
    return measure(s.tau_ms, s.kind, s.dmid_half_ticks, s.log_size)


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return "--"
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:.2f}"
    if a >= 1e-3:
        return f"{v:.4f}"
    return f"{v:.2e}"


def markdown_table(rows: list[dict], cols: list[str], index: str) -> str:
    head = f"| {index} | " + " | ".join(cols) + " |"
    rule = "|" + "---|" * (len(cols) + 1)
    body = [
        f"| {r[index]} | " + " | ".join(_fmt(r.get(c, np.nan)) for c in cols) + " |"
        for r in rows
    ]
    return "\n".join([head, rule, *body])


def run(symbol: str, train_days: list[date], test_days: list[date], seed: int, check: bool,
        sweep: bool = False) -> int:
    train = load(symbol, train_days)
    # Held-out days are concatenated rather than averaged per day: the stylised facts are
    # already aggregates, and one day is not a validation protocol for a model whose whole
    # claim is about a distributional property.
    test = load(symbol, test_days)
    real = as_sample(test)
    real_facts = measure_sample(real)
    n = len(test)

    print(f"train {len(train):,} events over {len(train_days)} day(s); "
          f"test {n:,} events over {len(test_days)} day(s)")

    fit_notes: dict[str, str] = {}
    fact_rows = [{"model": "real (held out)", **{k: real_facts[k] for k in TABLE_KEYS}}]
    score_rows: list[dict] = []
    dist_rows: list[dict] = []

    for name, cls in BASELINES.items():
        print(f"  fitting {name} ...", flush=True)
        m = cls().fit(train.tau_ms.to_numpy(), train.kind.to_numpy(),
                      train.dmid_half_ticks.to_numpy(), train.log_size.to_numpy())

        synth = m.sample(n, seed=seed)
        facts = measure_sample(synth)
        fact_rows.append({"model": name, **{k: facts[k] for k in TABLE_KEYS}})

        # Hawkes needs the kind sequence to reconstruct its conditional intensity;
        # the others are history-free. Keyword-only so the signatures stay honest.
        if name == "hawkes":
            nll_t = m.nll_time(test.tau_ms.to_numpy(), test.kind.to_numpy())
            fit_notes[name] = (f"beta = {m.beta:g} /ms, branching ratio "
                               f"{m.branching_ratio:.3f}, fitted on {m.fit_events:,} events")
        else:
            nll_t = m.nll_time(test.tau_ms.to_numpy())
        nll_k = categorical_nll(train.kind.to_numpy(), test.kind.to_numpy(), N_KINDS)
        # The price move is scored on the same clipped lattice the model's categorical
        # head uses, so the two totals cover the same three components. Leaving it out
        # would make the baseline total look better than the model's by omission.
        nll_m = categorical_nll(
            np.clip(train.dmid_half_ticks.to_numpy(), -MOVE_CLIP, MOVE_CLIP) + MOVE_CLIP,
            np.clip(test.dmid_half_ticks.to_numpy(), -MOVE_CLIP, MOVE_CLIP) + MOVE_CLIP,
            N_MOVES)
        score_rows.append({"model": name, "nll_time": nll_t, "nll_kind": nll_k,
                           "nll_move": nll_m, "nll_total": nll_t + nll_k + nll_m,
                           "n_sampled": float(len(synth.tau_ms))})
        dist_rows.append({"model": name, **mark_distances(real, synth, seed=seed)})

    fact_cols = list(TABLE_KEYS)
    score_cols = ["nll_time", "nll_kind", "nll_move", "nll_total", "n_sampled"]
    dist_cols = ["w1_tau", "w1_log_size", "energy_log_size", "mmd_log_size", "js_kind", "js_dmid"]

    ARTIFACTS.mkdir(exist_ok=True)
    md = [
        f"# Phase 1 results -- {symbol}",
        "",
        f"Train: {', '.join(d.isoformat() for d in train_days)} ({len(train):,} events). "
        f"Held out: {', '.join(d.isoformat() for d in test_days)} ({n:,} events). Seed {seed}.",
        "",
        "All three baselines share one mark law: kind, mid move and size are drawn i.i.d.",
        "from the training marginals. Only the law of time differs, so the mark columns",
        "are identical by construction and the timing columns isolate the time model.",
        "",
        "## Stylised facts",
        "",
        markdown_table(fact_rows, fact_cols, "model"),
        "",
        "## Held-out NLL (nats per event, lower is better)",
        "",
        "Time is scored as a pmf over integer milliseconds, not as a density, so these",
        "are comparable across discrete and continuous time models. See `baselines/base.py`.",
        "",
        markdown_table(score_rows, score_cols, "model"),
        "",
        "## Distance to the real marginals (lower is better)",
        "",
        markdown_table(dist_rows, dist_cols, "model"),
        "",
    ]
    if fit_notes:
        md += ["## Fitted parameters", ""] + [f"- **{k}**: {v}" for k, v in fit_notes.items()] + [""]

    if sweep:
        print("  sweeping hawkes decay ...", flush=True)
        table, rows = beta_sweep(train, real_facts, min(n, 400_000), seed)
        pd.DataFrame(rows).to_csv(ARTIFACTS / "phase1_hawkes_beta_sweep.csv", index=False)
        md += [
            "## Why the Hawkes fit abandons self-excitation",
            "",
            "The fitted decay landed at the fast end of the grid and the sampled stream then",
            "showed essentially no count autocorrelation. Refitting at fixed decays shows why:",
            "one shared decay cannot cover both timescales, and the likelihood is dominated by",
            "the tau = 0 atom, so the fit spends the kernel on ties rather than on burstiness.",
            "",
            table,
            "",
        ]

    out_md = ARTIFACTS / "phase1_results.md"
    out_md.write_text("\n".join(md))
    pd.DataFrame(fact_rows).to_csv(ARTIFACTS / "phase1_facts.csv", index=False)
    pd.DataFrame(score_rows).to_csv(ARTIFACTS / "phase1_nll.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(ARTIFACTS / "phase1_distances.csv", index=False)
    print("\n".join(md))
    print(f"\nwrote {out_md}")

    if check:
        return sanity_gate(real_facts, {r["model"]: r for r in fact_rows})
    return 0


def beta_sweep(train: pd.DataFrame, real_facts: dict, n: int, seed: int) -> tuple[str, list[dict]]:
    """Refit the Hawkes baseline at each fixed decay and measure what it then produces.

    This exists because the fitted model landed on the fastest decay in the grid and
    then showed almost no count autocorrelation, which looks like a broken fit. It is
    not. The sweep shows a single shared decay has to choose: a slow kernel reproduces
    burstiness and autocorrelation but almost none of the tau = 0 atom, a fast kernel
    reproduces the atom and almost none of the burstiness. Maximum likelihood picks the
    fast end, because 40% of the events are ties and that is where the likelihood mass
    is -- so fitting the atom costs the baseline the very structure it exists to model.
    """
    import warnings
    import lobpf.baselines.hawkes as H

    grid = [1e-3, 1e-2, 1e-1, 1.0]
    saved = H.BETA_GRID
    rows = []
    try:
        for b in grid:
            H.BETA_GRID = np.array([b])
            m = H.HawkesBaseline()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # beta is pinned on purpose
                m.fit(train.tau_ms.to_numpy(), train.kind.to_numpy(),
                      train.dmid_half_ticks.to_numpy(), train.log_size.to_numpy())
            f = measure_sample(m.sample(n, seed=seed))
            rows.append({"beta_per_ms": b, "branching_ratio": m.branching_ratio,
                         "fano_factor": f["fano_factor"], "count_acf_lag1": f["count_acf_lag1"],
                         "zero_gap_frac": f["zero_gap_frac"]})
    finally:
        H.BETA_GRID = saved

    cols = ["branching_ratio", "fano_factor", "count_acf_lag1", "zero_gap_frac"]
    body = [{"beta (1/ms)": _fmt(r["beta_per_ms"]), **r} for r in rows]
    table = markdown_table(body, cols, "beta (1/ms)")
    real_line = ("| real (held out) | -- | "
                 f"{_fmt(real_facts['fano_factor'])} | {_fmt(real_facts['count_acf_lag1'])} | "
                 f"{_fmt(real_facts['zero_gap_frac'])} |")
    return table + "\n" + real_line, rows


def sanity_gate(real: dict, by_model: dict) -> int:
    """Poisson must lose on burstiness and autocorrelation. Nonzero exit if it does not."""
    p = by_model.get("poisson")
    if p is None:
        print("GATE: no poisson row", file=sys.stderr)
        return 1
    failures = []
    if not (p["fano_factor"] < real["fano_factor"]):
        failures.append(f"fano {p['fano_factor']:.2f} not below real {real['fano_factor']:.2f}")
    if not (abs(p["count_acf_lag1"]) < abs(real["count_acf_lag1"])):
        failures.append(
            f"acf1 {p['count_acf_lag1']:.3f} not below real {real['count_acf_lag1']:.3f}")
    if not (p["zero_gap_frac"] < real["zero_gap_frac"]):
        failures.append(
            f"zero-gap {p['zero_gap_frac']:.3f} not below real {real['zero_gap_frac']:.3f}")
    if failures:
        print("GATE FAILED -- the harness is measuring the wrong thing:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("GATE PASSED: Poisson loses on burstiness, autocorrelation and the tau=0 atom.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--train", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--test", nargs="+", required=True, type=date.fromisoformat)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="enforce the Poisson sanity gate")
    ap.add_argument("--beta-sweep", action="store_true",
                    help="refit hawkes at fixed decays to show the atom/burstiness trade-off")
    a = ap.parse_args()
    return run(a.symbol, a.train, a.test, a.seed, a.check, a.beta_sweep)


if __name__ == "__main__":
    raise SystemExit(main())
