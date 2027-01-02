# Alpaca crypto archive acquisition [DOT]

Research-only, read-only, explicit Alpaca US spot feed. No brokerage orders,
trading configuration, production scanner, or alternate vendor calls.

Run locally (optional SDK and PyArrow installed):

```sh
python -m pip install alpaca-py==0.45.0 pandas numpy pyarrow
python -m tradinglab.candlestick_engine.crypto_archive \
  --out /tmp/alpaca-us-crypto \
  --start 2025-01-01 --end-exclusive 2026-12-19 --timeframe 1m --chunk-days 7
```

The default range includes every UTC day from 2025-01-01 through 2026-12-18.
The three symbols are BTC/USD, ETH/USD, SOL/USD. The existing
`AlpacaBarDataClient` uses the official SDK `CryptoHistoricalDataClient`
and explicit `CryptoFeed.US`. SDK pagination has no artificial total row
limit. Authentication is optional for crypto; if both authorized environment
credentials are provided the SDK uses them without logging. No fallback to
Binance, Coinbase or aggregated exchanges.

Files:
- `BTC_USD.parquet`, `ETH_USD.parquet`, `SOL_USD.parquet`: UTC-aware
  DatetimeIndex named timestamp, **bar opening timestamps**, lowercase OHLCV;
  ascending, unique, strict minute grid. Optional `--timeframe 5m` is an
  aggregate of complete consecutive 1m bars, not independently fetched native
  5m bars. Use 1m to preserve causal intrabar replay checks.
- `chunks/`: verified individual date-range files written atomically, kept
  locally for restart. Reruns resume only checksummed compatible chunks.
- `coverage.json`: source, range, UTC, per-chunk checksums, per-day observed
  vs missing bar counts, final checksums and coverage. Vendor-missing rows and
  failed requests are distinctly reported; partial grids are never zero-filled.
  A request/validation failure produces a nonzero exit code; valid but gapped
  archives have explicit FETCHED_WITH_GAPS status and may be replayed only
  with appropriate missing-data policy.

The optional workflow is manual and runs only in a **private** repository.
It uploads coverage metadata by default, not raw market data. Raw Parquet
files are retained as a private short-lived artifact only if explicitly
selected. No artifact or market-data archive is committed to any branch.
The replay itself consumes local/private files and must not publish raw
vendor records.

Limitations: the modern historical API returns Alpaca's own crypto venue,
not a whole-market composite. No executed bid/ask or guarantee of fill;
zero-volume OHLC can reflect quote midpoints. REST historical snapshots
may contain later corrections rather than original receipt-time data. A
complete timestamp grid does not establish historical order acceptance,
fees, liquidity, depth, or point-in-time tradability. A source data
download establishes availability, not strategy profitability.

Official references:
- [Alpaca-py crypto historical data](https://alpaca.markets/sdks/python/api_reference/data/crypto/historical.html)
- [Historical endpoint and pagination](https://docs.alpaca.markets/us/reference/cryptobars-1)
- [Historical spot crypto semantics](https://docs.alpaca.markets/us/docs/historical-crypto-data-1)

### Optional native 5m sensitivity

`python -m tradinglab.candlestick_engine.crypto_native_archive --out /tmp/alpaca-native-5m`
uses official SDK `TimeFrame(5, TimeFrameUnit.Minute)` and the **same** Alpaca
US pairs/range, in a **separate** archive with explicit
`aggregation_mode: ALPACA_NATIVE_5M`. Native provider aggregates can exist
even where some of the five component minutes were missing. Such bars are
useful for separate signal sensitivity, but are not proof of a complete
minute-by-minute path, fill, or depth; they are never combined with or used
to patch missing primary 1m records. Native 5m requests are batched into
14-day windows, with the same checksums and missing-data metadata.
