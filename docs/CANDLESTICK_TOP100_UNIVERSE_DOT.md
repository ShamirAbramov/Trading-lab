# Dynamic top100 US equity research archive [DOT]

Offline research/data acquisition only. No production changes, broker orders,
premium purchase, live stream, or public redistribution.

## Verified historical input and eligibility

The pinned private daily artifact ID 17338908552 (run 50560750709,
SHA256 846f650c4f6c3299493a639bfd6c508ee7de45f60ad7244a603db4618c2ae83f)
contains 13,305,617 OHLCV records. The 2024 warmup + 2025-01-01 to
2026-12-18 sample is read from that archive. Prior-day ranking uses completed
XNYS sessions only (prior 20 consecutive valid sessions for average dollar
volume, prior Wilder ATR14 seeded with 14 true ranges, reset on missing data).
Eligibility: prior close >= $15; prior mean 20-day close×volume >=$50M;
ATR14 / prior close >=2%; rank by descending 20-day average dollar volume,
ticker lexical tie, cap 100. No current day's gap, close, future-return
information or current asset listing participates. Known ETF collection is
explicitly excluded; remaining tickers are **unverified equity proxies**, not
a proven historical common-stock listing universe. The archive has no
point-in-time security IDs, classification, complete delisting metadata,
or raw price/volume. Price floor is split-adjusted proxy only. Original
archive's legacy data client could fall back SIP→IEX, so historical daily
per-row feed is not attested. The newer raw minute source does not fall back.

Other private artifacts 17341311531 (2021–2026 min5) and 17401173160 (smallgap)
were inspected at their exact source commits 61be7d47222660f4788526656f9da895b484c45f
and b308dae5af80d0a988cc8c34691f27e15c9afe6a. They select same-day opening-gap
cohorts and random calm names. They use the legacy feed fallback. They are
not an unbiased prior-session top100 archive and cannot replace missing target
sessions. The fixed39 archive only overlaps a subset of the dynamic universe.

## Acquisition and replay contract

```sh
python -m tradinglab.candlestick_engine.backtest.top100_universe \
  --archive /tmp/daily-17338908552.zip --out /tmp/top100-universe
python -m tradinglab.candlestick_engine.backtest.top100_minute_archive \
  --universe /tmp/top100-universe --out /tmp/top100-raw-sip \
  --from-month 2025-01 --through-month 2026-12
```

Selection produces `top100_membership.parquet` (session_date, evidence_date,
symbol, rank, prior_close, adv20_usd, atr14, atr_pct), `eligibility.json`
(day→ranked symbols) and `top100_universe_coverage.json` (checksums and
daily eligible/selected/missing counters). Acquisition collects each eligible
symbol-date plus prior 20 calendar trading sessions as warmup, deduplicated
across membership changes, and SPY benchmark. **Warmup-only dates never
qualify for trades.** Native source is explicitly Alpaca raw SIP minute bars,
with symbol mapping disabled via asof="-", using the existing strict data
client and SDK pagination. No IEX fallback, no inferred quotes or price fills,
no requests to broker trading service. Every completed daily partition gets
SHA256 and explicit per-symbol observed/expected/COMPLETE/PARTIAL/MISSING.
Failures and dates not requested after failure circuit-breaker are separately
accounted, not falsely labeled no signals or genuine vendor gaps. Rerunning
same local path verifies checksums and resumes only successful partitions.
Month-range shards permit bounded acquisition; overlapping raw warmup must
be deduplicated and conflicts rejected, not stitched silently. 150-minute
workflow limit; plan is bounded at 70,000 symbol-sessions. On a new hosted
runner, download the prior private shard artifact if resuming.

Raw minute path: `sessions/YYYY-MM-DD.parquet` (symbol/timestamp UTC 1m bar
start and OHLCV); `symbols/SYMBOL.parquet` (timestamp + OHLCV, per-symbol
sorted row groups); `coverage.json`, `eligibility.json`. Use
`Top100MinuteArchive(path).sessions(start,end,symbols=...)` to yield
`SessionData` with missing/failed/unplanned context resets. This is
compatible with existing grouped research replay; when replaying, filter
eligibility by `archive.eligibility`, not archive-wide membership. Raw
price/sizing and prior raw liquidity should be independently validated before
a simulated trade. Split-adjusted eligibility and raw minute execution are
different price bases. Raw split/reuse boundaries and actual availability
cannot be inferred from an abrupt gap alone; no separate historical action
manifest is supplied; label this limitation and avoid interpreting split
discontinuities as profit. No claim of return or >=200 trades merely from
data acquisition.

Workflow only operates in private repositories and uploads private,
short-lived artifacts. Data is never committed or published to Pages.
Historical SIP data access may be available without premium subscription
when queries end at least 15 minutes in the past, but actual entitlement is
checked by the authenticated runner; failures are explicitly recorded.

Official Alpaca references: [Stock SDK requests](https://alpaca.markets/sdks/python/api_reference/data/stock/requests.html),
[StockHistoricalDataClient](https://alpaca.markets/sdks/python/api_reference/data/stock/historical.html),
[Historical SIP limitation](https://docs.alpaca.markets/us/v1.4.2/docs/market-data-faq).

## Repository visibility guard [DOT]
If the code repository is public, the acquisition and replay can run only in ephemeral runner storage; raw minute bars, membership lists, and resumable chunks are not uploaded or committed. Only sanitized counts and aggregate replay metrics are retained. If the repository is private, a bounded raw artifact can be retained for an independently verified replay. Credentials stay in configured GitHub secrets and the API uses read-only market-data calls. A public repository cannot serve as the private permanent historical archive.
