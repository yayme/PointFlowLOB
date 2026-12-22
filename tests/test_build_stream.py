"""Tests for the event-stream merge.

The merge is load-bearing: ~35% of inter-arrivals are exactly zero, so ordering within a
tied millisecond is a modelling choice, not an implementation detail. These tests pin it
down. Unit tests run on synthetic archives; the integration tests are skipped unless real
data has been downloaded.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lobpf.data import build_stream as bs
from lobpf.data.build_stream import (
    ASK_UPDATE,
    BID_UPDATE,
    BOTH_UPDATE,
    N_KINDS,
    TRADE_BUY,
    TRADE_SELL,
)

SYMBOL = "TESTUSDT"
DAY = date(2024, 3, 1)


def _write_zip(path: Path, name: str, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, buf.getvalue())


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A tiny hand-built day with known ties, both-side changes and trades."""
    book = pd.DataFrame(
        {
            "update_id": [1, 2, 3, 4, 5],
            # t=100 state seed (not an event)
            # t=101 bid price moves only      -> BID_UPDATE
            # t=101 ask price moves only      -> ASK_UPDATE   (tied with the above)
            # t=103 both sides move           -> BOTH_UPDATE
            # t=105 bid quantity only         -> BID_UPDATE
            "best_bid_price": [10.000, 10.001, 10.001, 10.002, 10.002],
            "best_bid_qty": [5.0, 5.0, 5.0, 9.0, 4.0],
            "best_ask_price": [10.002, 10.002, 10.003, 10.004, 10.004],
            "best_ask_qty": [6.0, 6.0, 6.0, 3.0, 3.0],
            "transaction_time": [100, 101, 101, 103, 105],
            "event_time": [106, 107, 107, 109, 111],
        }
    )
    trades = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "price": [10.001, 10.001, 10.004],
            "qty": [2.0, 3.0, 1.5],
            "quote_qty": [20.0, 30.0, 15.0],
            "time": [101, 101, 103],  # both tie with book updates
            "is_buyer_maker": [True, False, False],
        }
    )
    raw = tmp_path / "raw"
    _write_zip(
        raw / "bookTicker" / SYMBOL / f"{SYMBOL}-bookTicker-{DAY}.zip",
        f"{SYMBOL}-bookTicker-{DAY}.csv",
        book,
    )
    _write_zip(
        raw / "trades" / SYMBOL / f"{SYMBOL}-trades-{DAY}.zip",
        f"{SYMBOL}-trades-{DAY}.csv",
        trades,
    )
    monkeypatch.setattr(bs, "RAW", raw)
    return book, trades


def test_tick_inference():
    bid = np.array([10.000, 10.001, 10.002])
    ask = np.array([10.001, 10.003])
    assert bs.infer_tick(bid, ask) == pytest.approx(0.001)


def test_tick_inference_needs_two_prices():
    with pytest.raises(ValueError):
        bs.infer_tick(np.array([10.0]), np.array([10.0]))


def test_no_events_dropped(synthetic):
    book, trades = synthetic
    ev = bs.build_day(SYMBOL, DAY)
    # Row 0 of bookTicker seeds the state and is not itself an event.
    assert len(ev) == (len(book) - 1) + len(trades)


def test_time_is_monotone(synthetic):
    ev = bs.build_day(SYMBOL, DAY)
    assert (np.diff(ev.t_ms.to_numpy()) >= 0).all()
    assert (ev.tau_ms.to_numpy() >= 0).all()
    assert ev.tau_ms.iloc[0] == 0


def test_tau_matches_timestamp_diff(synthetic):
    ev = bs.build_day(SYMBOL, DAY)
    expected = np.diff(ev.t_ms.to_numpy(), prepend=ev.t_ms.iloc[0])
    assert (ev.tau_ms.to_numpy() == expected).all()


def test_trades_precede_book_updates_within_a_tie(synthetic):
    """A trade is what causes the book to change, so it is ordered first."""
    ev = bs.build_day(SYMBOL, DAY)
    tied = ev[ev.t_ms == 101]
    kinds = tied.kind.tolist()
    n_trades = sum(k >= TRADE_BUY for k in kinds)
    assert n_trades == 2
    # every trade index comes before every book-update index in the tie group
    assert kinds[:n_trades] == sorted(kinds[:n_trades], key=lambda k: k < TRADE_BUY)
    assert all(k >= TRADE_BUY for k in kinds[:n_trades])
    assert all(k < TRADE_BUY for k in kinds[n_trades:])


def test_kind_classification(synthetic):
    ev = bs.build_day(SYMBOL, DAY)
    book_only = ev[ev.kind < TRADE_BUY]
    # bid moved; ask moved; both moved; bid qty changed -> bid
    assert book_only.kind.tolist() == [BID_UPDATE, ASK_UPDATE, BOTH_UPDATE, BID_UPDATE]
    assert ev.kind.between(0, N_KINDS - 1).all()


def test_trade_side_mapping(synthetic):
    """is_buyer_maker=True means the aggressor sold."""
    ev = bs.build_day(SYMBOL, DAY)
    trades = ev[ev.kind >= TRADE_BUY]
    assert trades.kind.tolist() == [TRADE_SELL, TRADE_BUY, TRADE_BUY]


def test_book_state_carried_across_trades(synthetic):
    ev = bs.build_day(SYMBOL, DAY)
    assert ev.bid_px.notna().all() and ev.ask_px.notna().all()
    assert (ev.ask_px >= ev.bid_px).all()


def test_dmid_is_integral_in_half_ticks(synthetic):
    ev = bs.build_day(SYMBOL, DAY)
    assert ev.dmid_half_ticks.dtype.kind == "i"
    assert ev.spread_ticks.dtype.kind == "i"
    assert (ev.spread_ticks >= 1).all()


# --- integration: only runs once real data is on disk ----------------------

REAL = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "LINKUSDT"
    / "LINKUSDT-2024-03-01.parquet"
)
needs_real = pytest.mark.skipif(not REAL.exists(), reason="run lobpf.data.build_stream first")


@needs_real
def test_real_stream_invariants():
    ev = pd.read_parquet(REAL)
    assert (np.diff(ev.t_ms.to_numpy()) >= 0).all()
    assert (ev.tau_ms.to_numpy() >= 0).all()
    assert ev.kind.between(0, N_KINDS - 1).all()
    assert (ev.spread_ticks >= 1).all()
    assert ev["size"].gt(0).all()


@needs_real
def test_real_point_masses_are_present():
    """The premise of the project, asserted on real data."""
    ev = pd.read_parquet(REAL)
    assert (ev.tau_ms == 0).mean() > 0.25, "the atom at tau=0 is the reason for the time head"
    assert (ev.dmid_half_ticks == 0).mean() > 0.80, "mid moves should be mostly zero"
    nz = ev.dmid_half_ticks[ev.dmid_half_ticks != 0].abs()
    assert (nz <= 2).mean() > 0.85, "nonzero moves should concentrate on 1-2 half-ticks"
