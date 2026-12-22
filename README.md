# Order book events as a marked point process with a flow-matching mark head

A generative model of limit order book event streams that factorises by **how each field
is actually measured** — an atom-aware head for inter-arrival time, categorical heads for
lattice-valued fields, and flow matching only for the fields that are genuinely diffuse.

## Why

Jane Street's 2026 summer intern built an event-level generative model of order book data:
a causally masked transformer encoder, a categorical head for event kind, and a diffusion
head for the continuous targets. Two things came out of it. DDPM diverged — 88–95% of
generated values landed more than 8σ from the mean on all seven continuous targets —
while flow matching worked out of the box. And the central problem went unsolved: market
data is neither continuous nor discrete. Elapsed time was modelled as one more continuous
channel in the diffusion head, and it clumped at point masses.

The literature splits the same way and leaves the same hole:

- **Token models** (Nagy et al. 2023, LOBERT, ByteGen) discretise everything, time included.
- **Continuous-grid models** (FlowLOB, DiffVolume) resample onto a fixed 0.1s/1s/10s grid,
  so there are no event times at all.
- **Neural Hawkes LOB models** keep event times but give the marks simple parametric heads.

Nobody has given time a point-process treatment *and* the marks a flow-matching head.

**Claim under test:** factorising the generative model by the measurement structure of
each field beats pushing every target through one continuous head.

## Phase 0 result: the premise, measured

LINKUSDT, 2024-03-01, 3,438,378 merged events.

![Phase 0](artifacts/figures/phase0_LINKUSDT_2024-03-01.png)

| Fact | Value | Consequence for the model |
|---|---|---|
| inter-arrival `τ = 0` | **34.6%** | a continuous density cannot put mass on an atom |
| events sharing a timestamp | **48.9%** (largest group 288) | simultaneity is routine, not an edge case |
| mid-price move `= 0` | **93.6%** | |
| nonzero moves of 1 half-tick | **75.8%** (2 half-ticks: 17.8%) | price lives on a lattice → categorical, not continuous |
| spread `= 1` tick | **91.7%** | |
| count autocorrelation, lag 1 | **0.20** | arrivals cluster; Poisson is flat at 0 by construction |
| distinct trade/quote sizes | **117,345**, top-8 = 2.8% of mass | diffuse enough for a flow head |

The first four rows are the argument. Three of the four fields a generative model has to
emit are concentrated on atoms or a lattice; only size is diffuse. Pushing all of them
through one continuous head is what produced the failure mode in the published work.

Sizes are not atom-free — clustering at round values is stronger in trades (top-8 values
are 11.3% of trade mass) than in book updates (1.2%). Small, but real, and reported rather
than smoothed over.

## Data

Binance USD-M futures, free and event-level, no registration.

| Feed | Contents | Coverage (checked 2026-12-22) |
|---|---|---|
| `bookTicker` | BBO update events | 2023-01-01 → **2024-03-30** (retired) |
| `trades` | individual trades | 2021-01-01 → current |

Usable window is the overlap, **2023-01-01 to 2024-03-30**. Timestamps are milliseconds,
which is what produces the atom at `τ = 0`.

Merging the two feeds gives five event classes: `bid_update` (40.3%), `ask_update`
(39.8%), `both_update` (1.9%), `trade_buy` (9.1%), `trade_sell` (8.9%).

Two conventions, both asserted in tests:

- `transaction_time` (matching-engine time) is used, not `event_time`, which runs ~6 ms
  later (p99 16 ms).
- Within a tied millisecond, trades are ordered before book updates, because a trade is
  what causes the book to change. With 35% of inter-arrivals at exactly zero this is a
  modelling choice, not an implementation detail.

## Design

A causally masked transformer over the last N events produces a latent `h`, with four
heads hanging off it, each matched to the measurement structure of its field:

| Field | Structure in the data | Head |
|---|---|---|
| inter-arrival `τ` | atom at 0, then a heavy right tail | zero-inflated log-normal mixture |
| event kind | 5 classes | categorical |
| mid move | integer half-ticks, 93.6% zero | categorical over clipped tick offsets |
| size | 117k distinct values | **rectified flow matching**, AdaLN-conditioned on `h` and kind |

Flow matching rather than DDPM follows the reported findings, but the DDPM comparison is
kept as an ablation rather than assumed.

## Status

- [x] **Phase 0** — data pipeline, merge conventions, point masses measured
- [ ] **Phase 1** — evaluation harness and the three classical baselines
- [ ] **Phase 2** — the model
- [ ] **Phase 3** — ablations
- [ ] **Phase 4** — writeup

### Planned baselines and ablations

Baselines land before the model, so every result is reported against something.

| # | Baseline | Question |
|---|---|---|
| 1 | i.i.d. resampling from empirical marginals | does the model learn anything? |
| 2 | matched-rate homogeneous Poisson | does timing structure matter? |
| 3 | multivariate exponential Hawkes | beat the classical microstructure model |
| **4** | **same model, every target in one flow head** | **the published setup — the actual experiment** |
| 5 | mark head as DDPM instead of rectified flow | does the divergence finding reproduce? |

Ablation 4 is the result. If factorising by field does not beat folding everything
together, that is the finding and it gets reported as one.

## Usage

```bash
python -m venv .venv && ./.venv/bin/pip install -e ".[dev]"
```

```bash
python -m lobpf.data.download --symbol LINKUSDT --start 2024-02-01 --end 2024-03-25
```

```bash
python -m lobpf.data.build_stream --symbol LINKUSDT --dates 2024-03-01
```

```bash
python -m lobpf.eval.figures --symbol LINKUSDT --date 2024-03-01
```

```bash
python -m pytest tests/ -q
```

Downloads are checksum-verified against Binance's published SHA-256 and the archive is
opened before anything downstream trusts it. The merge is covered by tests for event
conservation, monotone time, tie ordering, and kind classification, plus assertions that
the point masses are present in the real data — if the premise ever stops holding, the
suite says so.
