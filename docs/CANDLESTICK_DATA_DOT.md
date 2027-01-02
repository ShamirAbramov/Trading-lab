# Candlestick market data adapter [DOT]

This is opt-in research code. It does not change the existing scanner, dashboard,
legacy Alpaca HTTP archive provider, broker, or trading flags. It never starts a
connection, posts an order, or switches from SIP to IEX automatically.
Install the optional SDK (`alpaca-py==0.45.0` tested locally) before using live or
historical client constructors. Unit fixtures do not require Alpaca credentials.

## Contract

- `AlpacaBarDataClient(stock_feed="sip")` explicitly requests SIP. IEX is
  supported only by explicit selection; its volume is IEX-only, not whole-market
  volume. Delayed SIP is explicitly labeled and historical requests use the SIP
  endpoint with a 15-minute availability lag. Authentication or entitlement
  failure raises an error without an alternate feed.
- `historical(symbols, asset_class, timeframe, start, end, as_of)` returns
  a dict of DataFrames with bar **start** UTC DatetimeIndex, lowercase numeric
  OHLCV, and provenance attrs; 1m, 5m, 15m and 1h are built from minute bars.
  Equities use regular XNYS hours, anchored to 09:30 ET and closing early
  when the existing calendar says so; 1h terminal half-hour is not a full hour.
  Crypto uses US Alpaca stream/REST, slash-delimited pairs, UTC 24/7.
- Only closed bars whose full duration precedes the as-of watermark are
  returned. Missing minute data means an absent aggregate; no price or volume
  is fabricated. Identical records dedupe; contradictory snapshot rows fail.
  A later REST retrieval is **not** receipt-time historical data: raw snapshots
  can incorporate provider revisions or stock splits. Equity raw price and
  symbol remapping disabled prevent one class of retrospective adjustment,
  but historical event time does not prove what a user could have known then.
- `warmup(...)` requires at least 100 complete bars and 20 full prior equity
  sessions for time-of-day RVOL (plus any completed current-session bars).
  Missing data is explicitly labeled and blocks readiness. Crypto requires
  consecutive 100 bars. A 20-session warmup is not enough to fabricate RVOL
  for a time of day absent on one or more shortened sessions.
- `new_stream_buffer(...)`, `build_stream(buffer)` create and register
  official SDK callbacks for original and revised 1-minute bars. No SDK
  `run()` is called. A caller may drive `advance(as_of)` or use
  `run_watermark_timer` on the SDK callback event loop. The default 60-second
  grace allows late minute updates after the minute boundary. This adds one
  minute of deliberate decision latency. A zero-grace policy can be chosen
  explicitly but cannot guarantee handling revisions. Late data after a
  bucket is sealed does not rewrite published decisions, and conflicting
  original bars quarantine the buffer. Restart/reconnect orchestration must
  rebuild history and persist downstream deduplication; this adapter's buffer
  is not durable and cannot prove all messages arrived.
- No authenticated market-data request or WebSocket connection, real or paper
  order, or live integration replay was attempted with user credentials.
  Tests validate fixture behavior and locally installed SDK request
  construction/stream registration with dummy credentials, not entitlement.

## Official SDK/API references

- [Stock requests](https://alpaca.markets/sdks/python/api_reference/data/stock/requests.html)
- [Stock historical bars](https://alpaca.markets/sdks/python/api_reference/data/stock/historical.html)
- [Historical stock bars endpoint](https://docs.alpaca.markets/us/reference/stockbars)
- [Stock streaming](https://alpaca.markets/sdks/python/api_reference/data/stock/live.html)
- [Real-time stock message timestamps and updates](https://docs.alpaca.markets/us/docs/real-time-stock-pricing-data)
- [Crypto historical bars](https://alpaca.markets/sdks/python/api_reference/data/crypto/historical.html)
- [Crypto streaming](https://alpaca.markets/sdks/python/api_reference/data/crypto/live.html)
- [Real-time crypto message semantics](https://docs.alpaca.markets/us/docs/real-time-crypto-pricing-data)
- [Bar models](https://alpaca.markets/sdks/python/api_reference/data/models.html)
