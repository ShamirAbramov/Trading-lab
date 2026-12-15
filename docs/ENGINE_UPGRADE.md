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

### Stages 1-3 (14.12.2026): library, execution, research run — result: nothing passes

Built (branch feat/strategy-lab, 15 tests): `tradinglab/strategylab/` features (point in time, truncation-tested),
26 intraday strategies with written rules (opening / intraday momentum / reversals incl. 4 shorts), 7 swing
strategies (`experiments/strategylab_swing.py`), 10-state move-phase classifier, execution with 6 entries and
15 exits (incl. the owner's stepped stop), stats (day-cluster bootstrap, Holm, FDR, Monte Carlo), A-E account
simulator, lifecycle registry with versions and rollback, after-close forward tracker, app tab.
Sanity: on a pure random walk every configuration loses about the slippage (no look-ahead artefact).

Research run (Hugging Face 1-minute data, 2,382 stocks, 704k eligible stock-days, 2.9M signals; Actions run
49340868435 after two timing fixes found by the replay thread: bull_flag earliest trigger, previous-day data quality; costs 0.05%/side slippage + 0.15% fees):
- All 26 intraday strategies x 17 entry/exit configurations negative in development (2023-6.2025) AND in the
  independent hold-out (7.2025-10.2026). No configuration has a confidence interval above 0. Even with zero fees
  (slippage only) they lose: there is no gross edge to protect with exits.
- Accounts (₪20,000 each, 0.5% risk, max 3 open), walk-forward 7.2023-6.2025 / hold-out: A (live opening rules)
  -31.8% / -18.3%; B and C 0 trades (no strategy qualified on its training window); D (dynamic choice) -83% / -67%;
  E (all on) -98.8% / -95.3%. The dynamic model chooses among losers, so it loses less than E but more than A.
- Exits on opening-range entries (owner's question): trailing / hold-while-strong lose slightly less
  (orb5 hold-out -0.18R vs -0.20R fixed 2R); the stepped stop (break-even at 1R, then under the last 2 candles'
  lows) lifts the win rate to ~43% but not the average (-0.19R; worse in the in-play subset). Tel Aviv, 59 days
  Yahoo 5m: same picture (orb5 all exits -0.22% .. -0.35% per trade after 0.3% costs; best: 2-ATR trail -0.23%).
- Filters (development, pass vs blocked): VWAP side, first 2h, gap >= 2%, ATR 2-8%, price <= $100, S&P in the
  trade's direction, RS vs QQQ each separate better from worse trades; price >= $10 and $50M liquidity do not.
  Missing inputs never count as passing. Even the passing side stays negative.
- Move phases: joining at the first bar of any state (2-10) returns about the cost (-0.22..-0.25% after 0.25%);
  no phase has a positive expectancy.
- Precursors: a data model predicts a +3% move within 60 min well (hold-out AUC 0.89, 6.6x the base rate in its
  top 10%) but not its direction (top-10% average next-60-min return -0.01%): it finds volatility, not profit.
- Big intraday movers (>= +6% open-to-high, high after 10:00; 20,918 cases): 80% had no gap >= 2%, 18% were above
  $100 (the old $5-100 scanner could not see them), half of the move was done by a median 45 min after the open;
  an unusual-activity state fired before half the move in 60%.
- Swing (daily, 2016-2023 walk-forward): all 7 fail; in the 2024-2026 hold-out momentum/pullback/RS are positive
  but negative in 2026 and in development: they follow the market. PEAD-proxy and VCP are positive but too few and
  not significant.
Registry: 32 strategies rejected with their reasons, 1 (VCP swing) stays in research (too few trades).
Next: forward record after each NY close (needs numpy in live.yml; merge coordinated with the live thread),
research on combined filters with a fresh hold-out, and hypotheses to the AI thread's research lab.

### Issue #5 additions (14.12.2026): published 'Stocks in Play' ORB under Trading-Lab's costs and caps — nothing passes
Script experiments/strategylab_sip.py on the research branch research/sip-orb (it imports the replay thread's
tradinglab/replay/policies.py unchanged; that branch is never merged). Run 49376174484, 2,382 stocks, 19,096 top-20
stock-days, 956 days. Pre-declared: DEV 2023-01..2024-04, TEST 2024-05..2026-10 (not pristine: paper-rule results on
it were already read), main cost 0.25% round trip, our exit chosen on DEV only, week-block CIs, Holm over 20 configs.
- Paper rules (stop 10% ATR14 ≈ 0.3% of price, exit at the close), mean R on TEST at 0.10 / 0.25 / 0.50% cost:
  -0.39 / -0.53 / -0.65 (best case for a stop touched in the entry minute: -0.10 / -0.31 / -0.49). With a stop that
  tight every 0.1% of cost costs about 0.3R, so the result is decided by costs.
- The paper's signal with our execution (fill the next minute) and our exits: best stop = the far end of the first
  5-minute candle; chosen on DEV = exit at the close: DEV -0.12R, TEST -0.10R [-0.13, -0.08] at 0.25%; at 0.10% TEST
  -0.03R. All six exits within 0.01R of each other.
- Our own orb5 (long only) on the same stock-days, chosen on DEV = exit at the close: TEST -0.12R [-0.16, -0.09].
- 20,000 cash account (0.5% risk, max 3 open, max 50% per trade), TEST at 0.25%: paper rules -100%, our orb5 -72%,
  paper signal with our stop and step exit -81%.
- Holm-adjusted p = 1.0 for every configuration; nothing passes. Cheapest-cost variants come closest to zero, so a
  test with real per-share commissions belongs to the forward record, not to more back-testing.

### Night of 14-15.12.2026: what the owner asked next ("find what IS profitable, any family") — still nothing passes
All pre-registered in each script's docstring; costs 0.25% round trip unless stated; Holm over every configuration.
- **30-minute opening range** (owner: "פריצה בחצי שעה הראשונה"), experiments/strategylab_sip.py on research/sip-orb,
  run 49398701199, same 19,096 top-20 stock-days as the 5-minute test: less bad than 5 minutes, still negative.
  Best TEST (2024-05..2026-10): -0.08R [-0.10, -0.06]; 20,000 account -54% to -60% (5 minutes: -72%). 40 configs, Holm 1.0.
  orb30 is in the library and the forward record on feat/strategy-lab (not on main: merge waits for the owner).
- **Multi-day swings for 5 / 7.5 / 10%** (owner: "סווינגים של כמה ימים להשגת תשואה של 5-10 אחוז"),
  experiments/strategylab_swing2.py, run 49403120019 (+ regimes 49447508851), 2016-2026, four entries against a
  RANDOM-ENTRY baseline with the same exits. No entry beats random entry (Holm 1.0 vs random). Random entry itself
  earns about the market's drift. TEST 2024-2026 net per trade: pullback + trail +0.63% (random + trail +0.22%),
  after-event + trail +0.90% [-0.53, +2.60], oversold + 7.5% target +1.27% [+0.06, +2.49] but -0.64% on DEV.
  20,000 account with Trading-Lab caps, TEST: after-event +13.9% (drawdown 5.7%), random +3.0%; SPY held: +60.8%.
  By regime the sign flips between DEV and TEST (oversold in a falling market: DEV -1.48%, TEST +3.70%): no stable filter.
- **Post-earnings 5-day hold** (ChatGPT's proposed design, collab issue 1), experiments/strategylab_pead.py on
  research/pead, run 49446204185: SEC 8-K 2.02 acceptance times for 2,349 companies (39,731 releases), 24,033
  reaction days. No drift: excess over SPY is negative in every reaction bucket on DEV and TEST. Reaction >= +5%:
  TEST -0.01% net, reaches +5% in 45% of cases, but big moves WITHOUT earnings reach +5% in 56%. Holm 1.0.
- **Indices** (owner: "מדדים יותר אמין ממניות לאורך טווח"), experiments/strategylab_index.py, run 49445168341:
  buy and hold beat every timing rule. TA-125 since 1992 9.7% a year (20,000 -> 469,000, worst drawdown 54%);
  2016-2026 10.9% a year (drawdown 34%). Trend rules (200-day average, 50/200, 10-month, 50/20-day breakout) halve the
  drawdown but earn 1-4 points a year less; buying dips earns ~1% a year; sector rotation 7.0% vs 9.3% for equal sectors.
  Cash earned nothing in the test (a deposit rate would narrow the gap a little, not close it).
- **Item 20, regimes**: tradinglab/strategylab/regime.py (SPY trend and volatility from the previous close; tests).
- **Item 31, splits**: run 49447391457 found the source already split-adjusted for most known splits, but the old
  adjuster made 21 volume-unconfirmed 'splits' (e.g. CRWD 2026, five times) and left 192 reverse-split-shaped jumps in
  142 stocks. data.back_adjust now needs raw volume to confirm a split and handles 1:n reverse splits (tests).
- **Item 22, positive net expectancy out of sample**: not reached by any family tested so far.
- **Low-turnover families** (experiments/strategylab_lowturn.py, run 49484636632; robustness run 49486203125),
  20,000 account, 0.25% round trip on turnover. SPY: DEV 2016-2023 11.4% a year, TEST 2024-2026.10 18.2%.
  12-1 momentum (20 strongest stocks, monthly): DEV 19.6% a year (drawdown 47%), TEST 36.9% (drawdown 34%) - the
  first rule here that beat SPY in both periods, after costs. NOT significant (Holm 0.28; daily-excess CI includes 0).
  Robust to size (10/30/50 stocks), to 4x the cost (0.5% one-way: DEV 16.1%, TEST 32.8%), to 12-0; weaker with 6-1
  (TEST 21.7%). By year it lost to SPY in 2016-2019 and 2021 and won big in 2020 (+155% vs +16%) and 2022-2026; the 5
  best stock-months are 16% of the summed gain. Big caveat: the universe is TODAY's index members (survivorship) and
  'S&P 500 only' uses today's membership too (look-ahead: stocks that rose joined the index), which flatters momentum
  most of all - its TEST 69.8% is NOT evidence. Weekly reversal, low volatility and overnight drift all lost to SPY.
  Monthly momentum is now in the forward record (track_daily.py, on the ~250-name live list): the clean test.

### Momentum, 2-year windows (15.12)
The minute-bar source starts in 2016, so a test from 2000 is not possible with it. In rolling 2-year windows the monthly 12-1 momentum (top 20, 0.25% round trip) beat SPY in 7 of 9 windows. It lost 2017-18 (-5.6% vs +11.9%) and 2018-19 (+5.0% vs +20.6%). The result still depends on 2020 and on today's index members (survivorship), so it stays a forward-record candidate, not a live rule.
