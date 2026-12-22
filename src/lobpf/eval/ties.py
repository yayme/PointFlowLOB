"""Is the atom at tau = 0 a market property, or an artifact of millisecond timestamps?

This decides whether the project's premise holds. If 36% of inter-arrivals are zero only
because Binance rounds to the millisecond and the feed is fast, then the "atom" is a
clock property, a finer timestamp would dissolve it, and building an architecture around
it is building around a measurement artifact.

Three questions, in order of how much they would hurt:

1. **Could random collision explain it?** If events arrived independently at the observed
   rate and were then rounded to the millisecond, how much tie mass would that produce?
   This is the matched-rate Poisson null and it is the cheapest decisive test.

2. **Are ties one market action or several?** A marketable order sweeping three price
   levels emits several messages at one instant. Those are simultaneous in the feed but
   they are one decision. If nearly all tie mass is of this form, the atom is real at the
   message level and absent at the decision level, and which one you model is a choice
   that has to be stated rather than assumed.

3. **What survives collapsing?** If every tie group is collapsed to a single logical
   event, how much of the stream is left, and is the remaining structure still bursty?

Run:
    python -m lobpf.eval.ties --symbol LINKUSDT --dates 2024-03-05 2024-03-06
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from lobpf.data.build_stream import KIND_NAMES, PROCESSED, TRADE_BUY, TRADE_SELL


def poisson_tie_null(n_events: int, span_ms: float) -> dict[str, float]:
    """Tie mass expected from rounding an independent-arrival stream to the millisecond.

    With rate lam per ms, the count in a given millisecond is Poisson(lam). The share of
    events landing in a millisecond that holds two or more of them is

        1 - P(a given event is alone) = 1 - exp(-lam)

    by the size-biased argument: pick an event, the other events in its millisecond are
    Poisson(lam) by the Poisson property, so it is alone with probability exp(-lam).
    """
    lam = n_events / span_ms
    return {
        "rate_per_ms": lam,
        "in_tie_group_frac": float(1.0 - np.exp(-lam)),
        "mean_group_size": float(lam / (1.0 - np.exp(-lam))) if lam > 0 else 1.0,
    }


def analyse(ev: pd.DataFrame) -> dict:
    t = ev.t_ms.to_numpy()
    kind = ev.kind.to_numpy()
    is_trade = (kind == TRADE_BUY) | (kind == TRADE_SELL)

    # Group ids for runs of equal timestamp. The stream is sorted, so a run is a group.
    new_group = np.empty(len(t), dtype=bool)
    new_group[0] = True
    new_group[1:] = t[1:] != t[:-1]
    gid = np.cumsum(new_group) - 1
    n_groups = int(gid[-1]) + 1

    size = np.bincount(gid, minlength=n_groups)
    n_trades = np.bincount(gid, weights=is_trade, minlength=n_groups).astype(np.int64)
    n_books = size - n_trades

    multi = size > 1
    # Composition of the groups that actually contain a tie.
    pure_book = multi & (n_trades == 0)
    pure_trade = multi & (n_books == 0)
    mixed = multi & (n_trades > 0) & (n_books > 0)

    # Sweep signature: every trade in the group is on the same side. One aggressive order
    # walking the book produces same-side prints; two independent traders usually do not.
    same_side = np.zeros(n_groups, dtype=bool)
    tr_idx = np.flatnonzero(is_trade)
    if tr_idx.size:
        buys = np.bincount(gid[tr_idx], weights=(kind[tr_idx] == TRADE_BUY),
                           minlength=n_groups)
        same_side = (buys == n_trades) | (buys == 0)

    # Same question for the book-only groups, which the sweep story does not cover.
    # A group that only ever touches one side looks like one participant revising its
    # quote in several messages; a group touching both sides is harder to attribute to
    # a single actor.
    from lobpf.data.build_stream import ASK_UPDATE, BID_UPDATE, BOTH_UPDATE

    bid_only = np.bincount(gid, weights=(kind == BID_UPDATE), minlength=n_groups)
    ask_only = np.bincount(gid, weights=(kind == ASK_UPDATE), minlength=n_groups)
    both_upd = np.bincount(gid, weights=(kind == BOTH_UPDATE), minlength=n_groups)
    one_sided_book = (both_upd == 0) & ((bid_only == 0) | (ask_only == 0))

    ev_in = lambda mask: float(size[mask].sum()) / len(t)  # share of events, not groups

    span = float(ev.tau_ms.to_numpy().sum())
    null = poisson_tie_null(len(t), span)

    with_trade = multi & (n_trades > 0)
    return {
        "n_events": len(t),
        "n_groups": n_groups,
        "zero_gap_frac": float((ev.tau_ms.to_numpy() == 0).mean()),
        "in_tie_group_frac": ev_in(multi),
        "poisson_null_in_tie_frac": null["in_tie_group_frac"],
        "rate_per_ms": null["rate_per_ms"],
        "max_group": int(size.max()),
        "mean_group_size_multi": float(size[multi].mean()) if multi.any() else 1.0,
        # share of all events sitting in each kind of tie group
        "ev_pure_book": ev_in(pure_book),
        "ev_pure_trade": ev_in(pure_trade),
        "ev_mixed": ev_in(mixed),
        "ev_trade_groups_same_side": ev_in(with_trade & same_side),
        "ev_trade_groups_mixed_side": ev_in(with_trade & ~same_side),
        "ev_book_groups_one_sided": ev_in(pure_book & one_sided_book),
        "ev_book_groups_two_sided": ev_in(pure_book & ~one_sided_book),
        # what is left if each tie group collapses to one logical event
        "collapsed_frac_remaining": n_groups / len(t),
    }


def report(res: dict) -> str:
    L = []
    A = L.append
    A(f"events                      {res['n_events']:,}")
    A(f"distinct timestamps         {res['n_groups']:,}")
    A(f"tau = 0 share               {res['zero_gap_frac']:.3f}")
    A(f"events sharing a timestamp  {res['in_tie_group_frac']:.3f}")
    A(f"  same, Poisson null        {res['poisson_null_in_tie_frac']:.3f}"
      f"   (rate {res['rate_per_ms']:.4f}/ms)")
    A(f"largest group               {res['max_group']}")
    A(f"mean size of tied groups    {res['mean_group_size_multi']:.2f}")
    A("")
    A("Share of ALL events, by the kind of tie group they sit in:")
    A(f"  book updates only         {res['ev_pure_book']:.3f}")
    A(f"  trades only               {res['ev_pure_trade']:.3f}")
    A(f"  trades + book updates     {res['ev_mixed']:.3f}")
    A("")
    A("Of the events in tie groups that contain a trade:")
    A(f"  all trades on one side    {res['ev_trade_groups_same_side']:.3f}  (sweep-shaped)")
    A(f"  trades on both sides      {res['ev_trade_groups_mixed_side']:.3f}")
    A("")
    A("Of the events in book-only tie groups:")
    A(f"  one side of the book only {res['ev_book_groups_one_sided']:.3f}  (one quoter revising)")
    A(f"  both sides touched        {res['ev_book_groups_two_sided']:.3f}")
    A("")
    A(f"collapsing every tie group to one event leaves "
      f"{res['collapsed_frac_remaining']:.3f} of the stream")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="LINKUSDT")
    ap.add_argument("--dates", nargs="+", required=True, type=date.fromisoformat)
    a = ap.parse_args()
    frames = [pd.read_parquet(PROCESSED / a.symbol / f"{a.symbol}-{d.isoformat()}.parquet")
              for d in a.dates]
    ev = pd.concat(frames, ignore_index=True)
    print(f"{a.symbol}, {len(a.dates)} day(s)\n")
    print(report(analyse(ev)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
