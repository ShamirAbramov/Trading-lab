# Opening watch research (offline only)

This explicit opt-in CLI subcommand does not modify the active scanner, send alerts, connect to a broker or place orders, and adds no dependencies.

Use one predeclared group of symbols, a consistent split/share basis and chronological windows. Prepare CSV columns `symbol,timestamp,open,high,low,close,volume`; timestamps are one-minute **bar starts** with UTC offsets. Optional `bid,ask,quote_timestamp` must be point-in-time bids/asks with timestamps representing availability to the strategy, not just vendor event times. Do not turn five-minute bars into minute observations. Actual data provenance and any market-data licensing remain part of each replay manifest.

```sh
python -m tradinglab opening-watch-replay --input research.csv \
  --universe AAPL,AMD,MSFT,NVDA,QQQ,SPY --begin 2026-07-01 \
  --holdout-from 2026-10-01 --end 2026-10-23 --output research-report.json \
  --records per-symbol-local.json --exit-style trailing
```

Run the same locked sample again with `--exit-style close` to compare a trailing stop with a scheduled end-of-session fallback. Confirmed arms retain the planned ATR target in both exit modes. Run `--feed-lag 15` as a sensitivity if investigating delayed provider behavior; actual live latency is not measured by these replays. Default modeled execution waits one further minute after decision availability and prices at the actual next eligible bar's open plus modeled slippage. Each arm holds at most one signal per symbol/session.

- A closed +1% regular-open move is **watch-only** in the continuation arms. Plain +1% and five-minute tests are explicitly counterfactual baselines, not entry constraints for the new rule.
- Confirm only above the last completed regular session high, including at the modeled fill. The target is planned from the prior close plus at most one prior ATR. The open gap and observed move consume that same price budget; the modeled next open must leave at least 0.15 ATR after estimated costs, or the setup is cancelled. Require two consecutive strong closes, above VWAP and near the observed session high, same-time relative volume at least 1.5×, and the declared observed dollar-volume floor. The confirming closed candle needs a directional body of at least 75% of the candle, or a directional body of at least 55% with no more than 20% breakout-facing wick (mirrored for bearish monitoring). These are preregistered research defaults, not validated thresholds. A fill open at/below the prior high cancels rather than repricing the entry. The strict quote arm also requires a recent, non-crossed quote and at most 20 bps spread; OHLCV-only results are exploratory.
- A preopen preview uses only available extended-hours prints before 09:30 ET; the separately timestamped opening gap uses the observed regular open. Previous high/low and Wilder ATR14 use completed regular sessions only. ATR is unknown until warmed; a suspected split-like basis break conservatively quarantines the session and restarts history. Without point-in-time corporate actions, no vendor correctness is assumed.
- Bearish evidence below the previous low is reported as **monitor-only**. No modeled short fills without an independently specified borrow and locate model.
- Portfolio results account for fees, per-side slippage, position limits, cash and settlement. They are separate from average signal returns. Post-entry high of day is strictly a hindsight ceiling and never determines modeled exits. Report stocks with no signal or missing sessions as well as trades. Same-session losses and lack of a further 1% high are named, distinct diagnostics.

For the separate pre-session planner append `--preplan-date YYYY-MM-DD --preplan-output preplan.json`.
It lists every declared symbol, excludes the current regular open even in a historical data file, and leaves missing or stale premarket prices unclassified. Each classification is a watch tag only.

## Existing saved data, without any live change

Use `--series-dir PATH` **instead of** `--input` with genuine `SYMBOL_1m.csv` files in the
existing `save_series` format (`time,open,high,low,close,volume`, with UTC offset in each bar
open). Each has `SYMBOL_1m.csv.meta.json` containing a source name, Boolean `synthetic` and
Boolean `adjusted`. If provided, sidecar `interval` or `timeframe` must say `1m`.
Each priced session still needs an exact complete one-minute grid; file names do not manufacture it.
Explicit synthetic fixtures require `--allow-synthetic-cache`, and synthetic and real-declared
files cannot be mixed. Missing files and invalid sidecars are reported by symbol; when there are
no eligible saved observations the command fails rather than showing zero performance.

The existing day-mode `fetch` command saves 5-minute bars. Chart snapshots, research output JSON
and old paper fills are not minute or quote inputs and never get upgraded implicitly. Standard
saved series do not include quote or arrival timestamps, so the strict quote arm remains
unavailable and configured feed lag remains an assumption. To test a full data repository, export
an authorized local minute store to combined CSV or canonical per-symbol caches; use point-in-time
membership/market cap and historical liquidity rather than current stock lists for historical eligibility.

The report separates dates with no required inputs from adequately observed dates with no confirmation
and from adequately observed dates with zero fills. It never relaxes a gate to fill a quota.

## Large, liquid names only

For the large/liquid run, pass `--eligibility point-in-time-universe.csv`. Required columns:
`symbol,session,available_at,security_type,market_cap_usd,median_dollar_volume_20d_usd`.
All amounts are USD, timestamp includes an offset, and the median dollar turnover must use the prior 20 completed sessions only. Use a historical security master and point-in-time market caps/fundamentals; don't apply current index membership retroactively. One row per symbol and session. Missing, same-bell/future, duplicate or invalid records cannot qualify. ETF and non-common-stock rows do not qualify. The default comparison floors are $10 billion capitalization and $100 million median daily dollar volume; these are configurable research defaults, not backtest findings. All benchmark arms receive the same eligibility filter. Without `--eligibility` the output is explicitly unfiltered research, not a validated large-cap run.

No minimum trade count. The report separates no eligible names, unavailable/unwarmed minute data and testable days with no priced continuation. The strict quote arm remains separately reported and may have no observations when quotes are absent.

Coverage interpretation: a missing, future or incomplete PIT snapshot is unresolved eligibility,
not proof that the stock fails the market-cap or liquidity floor. The full-session no-priced-long
count requires all eligible names to have warmed complete OHLCV inputs and no unresolved eligibility.
The separate observed-subset count may include sessions with other eligible names missing data.
Unfiltered runs remain exploratory, even with complete input coverage.
