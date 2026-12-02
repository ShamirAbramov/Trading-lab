# Trading Lab: roadmap and manager review (2026-12-02)

> Paper trading only. Nothing here shows a profitable strategy. Every result below comes from real
> market data run on GitHub Actions.

## Current state (measured)
- Weekly research on real data (549 symbols, 8 years swing; 50 symbols, ~60 days day trading):
  **no strategy has positive out-of-sample evidence.** Swing: 10 of 12 are negative, sma_cross and donchian are
  inconclusive, and golden_cross has too few trades. Day: all 12 are negative or have too few trades. The AI meta-model is in shadow mode
  (swing AUC 0.571, but the top half of its picks still loses -0.167R; day AUC 0.49).
- The live chain runs (live run 46826713033 since 06:42 UTC). The app republished at 09:51 with the new
  files (market_breadth, track_swing, data/bars with 549 files).

## Health findings
1. **SEC EDGAR returns 403 to GitHub runners.** The responses are "Undeclared Automated Tool" and "Request Rate Threshold Exceeded".
   Filings risk flags never load, yet the app showed the news risk as "low". Earnings dates come only from
   Finnhub, which needs a key, so the **earnings blackout and SEC-filing risk gates are effectively off**. Fixed on
   this branch: risk is now "unknown". The owner should add a `SEC_USER_AGENT` secret ("Name email").
2. **The backup data source is dead.** Stooq returns an HTML page for every symbol, so Yahoo is a single
   point of failure for daily and intraday data.
3. The kill switch reached the running live job only at its hourly state commit. Fixed: it now syncs before every scan.
4. For up to about an hour after each research run, the app showed the previous evidence and dropped the AI files, because
   the live job publishes from a working tree that is up to an hour old. Fixed: publishing refreshes the research outputs from main.
5. The live track record booked a stop gap at the stop price, not the open, which was optimistic. Signals that could
   never resolve stayed "waiting" forever. Fixed.
6. No alert channel is configured (`settings.alerts.channels` is empty). GitHub cron did not fire in the
   first hours, so the chain relies on self-dispatch.
7. Not verified today: in-session timing (scan every 5 min, 1-minute watch). The market opens at 14:30 UTC, which is after this review.
   The new watchdog checks it automatically.

## Done today on `exp/manager`
- `d65c082` changed the evidence grading to a **week-block bootstrap with Bonferroni correction across all strategies tested**. "Positive" now needs
  `ci_low_adj > 0`, and ranking uses the adjusted bound. On real data the intervals are 20–50% wider, and today's grades do not change.
  The same commit adds **`watchdog.yml`** (every 30 min, independent of the live chain). It opens or closes a GitHub issue, which
  notifies the owner even without ntfy. It sends one phone alert per incident and restarts the chain if it died.
  It also contains the track-record fixes, the AI-activation fix (the model goes active only if its top-half picks have mean R above 0), and the kill-switch sync.
- `00d119b` adds `experiments/manager_audit.py`, which measures evidence rigor, inclusion bias and failover.
- `41c7716` adds the SEC "unknown" risk, the `SEC_USER_AGENT` secret pass-through and the publish refresh.
- Tests: 159 pass (146 before).

## Index-inclusion (survivorship) bias, measured
About 10% of out-of-sample swing trades fall before the stock joined the S&P 500. They are much better than
trades in stocks that were already members. Examples: momentum +0.17R vs −0.14R, nr7 +0.03R vs −0.23R, sma_cross +0.28R vs +0.01R.
The real edge of today's strategies is therefore *lower* than reported. Stocks that left the index cannot be measured with free data.

## Prioritised gap list
1. Data failover: replace the dead Stooq source with a working free daily source. Add a cross-check and alert when Yahoo fails.
2. Earnings and filings protection: SEC access (user agent, slower pacing, cached company files) plus a free earnings calendar.
3. Survivorship: point-in-time membership filter in research (Wikipedia date-added plus the list of changes); report member-only evidence.
4. Track record and evidence after costs: tracked signals ignore commissions and slippage. Report net returns.
5. Correlation and concentration: the sector cap ignores "other" and "index" and does not measure correlation. Add a cap on correlation among open positions.
6. Slippage realism for 5-minute fills: a fixed 2/5 bps. Calibrate it against volatility and the size of the opening auction.
7. Paper-vs-backtest drift monitor: compare live paper trades with the research expectancy for each strategy.
8. Benchmark and attribution: compare each strategy's return against SPY buy-and-hold in research, not only in the paper view.
9. AI validation: the single 70/30 split has no purge or embargo, because training labels overlap the test period. Use purged walk-forward folds.
10. Strategy research itself: every current strategy loses money after costs. New hypotheses must be registered before
    they are tested, and each one counts toward `n_tests`.

## Verdicts on the agent branches (at 10:15 UTC)
- **exp/exits (355da16): merge with changes.** The research knobs are useful, defaults are unchanged and tests pass (154). **Blocker:**
  `_DayStrategy.on_bar` indexes `p["x_*"]` directly. The pickled live day book has no such keys, which causes a KeyError on every day scan.
  I reproduced it. Use `.get()` and add a test for an old pickle. Results: no variant turns any strategy positive (swing pooled
  −0.137R → best about −0.126R; day −0.346R). Do not change defaults. Single-variant "wins" are selection noise across about 180 tests.
- **exp/fundamentals (2ffa5b2/6ad39bf/7bfa8ce): do not merge yet.** The point-in-time logic looks correct, but SEC blocked
  every request, so there is **no result**. Its liquid-220 subset showing sma_cross as "positive" is a subset and multiple-testing artifact.
  Evaluate it with the new evidence(n_tests) on member-at-entry trades only.

## Owner actions
1. Add the `NTFY_TOPIC` secret so phone alerts work.
2. Add a `SEC_USER_AGENT` secret, e.g. `Your Name your@email`.
3. Optional: add a free `FINNHUB_API_KEY` for earnings dates.
4. Watch for GitHub issues titled "Trading Lab watchdog".

## Unfinished
- In-session verification (after 14:30 UTC).
- A replacement backup data source.
- The point-in-time membership filter inside the weekly research (it is only measured so far).
