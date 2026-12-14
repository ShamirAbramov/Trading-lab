# Trading engine and strategy upgrade (strategy lab)

Owner's spec: his message of 14.12.2026 ("Trading-Lab — שדרוג מקיף של מנוע המסחר ואסטרטגיות המסחר", 15 sections).
Branch `feat/strategy-lab`. Research only until a stage passes its tests and is merged in coordination with the live
(signals) thread and the AI-upgrade thread (`feat/ai-brain`). Paper money only. No signups, no purchases.

Rules kept from the spec: existing accounts and their history are never reset or deleted; no retroactive entries
(signal on a closed candle, fill at a price that existed after the signal); missing data is never a positive
condition; no stop is ever moved further away; no strategy goes live without walk-forward, out-of-sample test,
cost test, versioning and a way back; if nothing is profitable after costs, the report says so.

## Stage 0 — review of what exists (14.12.2026)

### Where strategies live today (28 entry methods in 4 places, with overlaps)

| Place | What | Status today |
|---|---|---|
| `tradinglab/strategies/intraday.py` + `engine/` | 12 day strategies on 5m bars: orb (15 min), vwap_reclaim, vwap_revert, gap_go, gap_reversal, ema_pullback, hod_breakout, bb_squeeze, opening_drive, vwap_bounce, first_pullback_gap, red_to_green. Long only, fill next bar open, forced exit 15:55. | Record only since 14.12: all 12 negative in all five half-years 2024-8.2026 (Hugging Face data). |
| `tradinglab/opening.py` (+ `missed.signals`) | Opening momentum: orb5, gapgo (pre-market high), pullback, vwap. Gates: gap 3%+, RVOL 2+ (and a no-volume twin account), SPY/QQQ above VWAP, stronger than QQQ. 0.5% risk, 2R, entries to 11:30. | Live paper accounts `opening.json`, `opening_novol.json` (₪20,000 each). Out of sample 2023-8.2026: -0.063R after 0.25% cost. |
| `tradinglab/radar.py` | "A" breakouts: price over high of day, +MIN_UP_PCT from prev close, above VWAP, RVOL vs expected volume curve; stop 1.5 ATR(5m) under the level; 2R. | Tracking only (US_TRADING False), -0.15R avg on 60 days. |
| `tradinglab/strategies/swing.py` | 12 swing: sma_cross, donchian, rsi2, bb_revert, macd_trend, ma_pullback, high52, nr7, mom6m, pocket_pivot, golden_cross, ibs. | Swing book; trend trades ≈ index return with ~1/3 smaller worst drawdown. |
| `experiments/` | earnings_drift, gap_continuation, gap_fade, xs_momentum, stocks_in_play, pyramid, early_exit … | One-off research, not reusable as a library. |

Tel Aviv (gap robot, `tase.py`) is a different market and is out of this upgrade's scope.

### Gaps against the spec

| Spec section | What exists | Missing (built in this upgrade) |
|---|---|---|
| 1 Scanner | Pre-open gappers (opening.py), radar HOD breakouts on a top-250 list, missed-movers report after the close. | Intraday detection of *starting* moves on stocks that did not gap (CIEN/DDOG/SNDK/STX type, many above $100); abnormal move vs the stock's own same-time-of-day history; RS vs index; volatility compression; acceleration; a test of which features *precede* big moves. |
| 2 Strategies | 28 methods, scattered, ORB only at 5/15 min, no bull flag / second wave / volatility expansion / consolidation / RS breakout / failed breakout / exhaustion / PEAD. | One registry with a written formula per strategy, all families of the spec, existing ones mapped instead of duplicated. |
| 3 Move phase | none | 10-state classifier from measured inputs, tested on history (forward return by state). |
| 4 Dynamic choice | none (each engine always on) | Selector by context (index state, volatility, RVOL, time, gap, liquidity, phase), trained only on the past, compared with "always on". |
| 5 Entries | breakout / next-bar only | 6 entry methods per strategy (breakout, confirmation, pullback, retest, volume renewal, RS improvement). |
| 6 Trade management | fixed stop + 2R + 15:55, trailing/BE only in the swing engine | 12 exit methods tested separately; stop can only move toward profit (enforced in code and tests). |
| 7 Expected value | ML scores in shadow (AUC ~0.55) | Per-candidate probability of target-before-stop, expected R after costs, expected hold, false-breakout risk — from data-trained models only, labelled apart from LLM opinions. |
| 8 Filters | gates are fixed | With/without test per filter, keeping everything else equal, including what the rejected trades would have made. |
| 9 Accounts A-D | opening, opening_novol, robot | A/B/C/D comparison on the same data, period, costs and risk; history kept. |
| 10 Debrief | missed.py (movers, did setups catch them) | Per mover: was it scanned in time, which phase we saw, which filter blocked, which strategy would have fit; each finding becomes a hypothesis for the research lab (AI thread). |
| 11 Optimization | walk-forward in `backtest/research.py` (folds), bootstrap with Bonferroni in `metrics.evidence` | Walk-forward over quarters, a final hold-out never touched while building, sensitivity, multiple-testing count, Monte Carlo, cost/slippage stress, liquidity cap. |
| 12 Metrics | most in `metrics.summarize` | Same set per strategy and per account in one table, plus by hour / market type, capital use, AI contribution. |
| 13 Lifecycle | `authority.py` (agents) | research → historical → independent → virtual → evaluation → approved, demotion back to research, versions and rollback. |
| 14 App | cards for opening/robot/desk | Strategy card: active / research / rejected + reasons, per-strategy results, A-D comparison, debrief. |

### Data and execution reliability (priority before strategy research)

Known problems found by the other threads and in this review:
1. Yahoo gives 0 pre-market volume → any PM-volume rule silently fails. Rule here: a missing value blocks the
   condition that needs it (never counts as passed), and is reported.
2. Hugging Face minute data (research only): volume level changes between years and some files are not
   split-adjusted → split back-adjustment (`data/hf_minute.py`) + volume only compared with the previous 10-20
   sessions, never across years. Survivorship bias (delisted names missing) flatters long setups; stated in every result.
3. Bars can be missing or late; a signal is computed only on a bar whose close time has passed, and a bar older
   than its freshness limit blocks entries.
4. Fills: next bar's open + slippage, stop first when stop and target share a bar, a gap through the stop fills at
   the open (worse), costs counted on both sides.
5. LLM verdicts cannot be back-tested on past dates (the model may know what happened). Account C is therefore
   back-tested with the data-trained filter only; the LLM part is measured forward only.

## Stage reports
(added below as each stage lands)
