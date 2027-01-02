# Dynamic Alpaca watch universe [DOT]

Opt-in, research/watch-only. No scheduler, open WebSocket, production scanner,
order routing, broker submission, or production configuration changes.

## Evidence and selection
- Equity asset enumeration: SDK `get_all_assets(GetAssetsRequest(
  asset_class=US_EQUITY,status=ACTIVE))`; check active/tradable metadata
  explicitly. Optional fractionability and shortability/easy-to-borrow
  restrictions. Borrow metadata is not a locate or executable short permission.
- Equity cut-off 09:15 ET on a session day using the existing exchange calendar.
  Require 21 prior daily sessions for 20-day mean dollar volume (close × volume,
  approximation) and Wilder ATR14 (seed 14 true ranges, five subsequent updates
  from the available 21 closes). Price $10–$500, ADV ≥ $20M, ATR/close ≥1.5%.
  Use presession 04:00–09:14 ET completed minute windows, leaving 60 seconds
  for revisions at 09:15. Delayed SIP adds 15 minutes (ends 08:59). A gap is
  estimated from the last eligible minute close against the prior daily close;
  no bid/ask or executable quote implied. Require |gap|≥1.5% or RVOL≥1.5×
  versus 20 prior same-time windows. Missing minute rows are never zero-filled;
  if RVOL evidence is missing, a valid gap still qualifies. Ranking takes the
  maximum of normalized absolute gap / threshold and RVOL / threshold; ties
  use ticker order. Cap at 50 or smaller caller-specified plan capacity.
- Crypto enumeration: SDK active/tradable spot `CRYPTO` only, explicit USD
  pairs (not perpetuals or cross pairs). Run every four UTC hours after the
  final hourly bar's revision grace (e.g. 16:01 UTC). Require 60 consecutive
  complete hourly bars, from the existing data client. Aggregate into 15 complete
  UTC-anchored four-hour candles and use the 14 true ranges with known previous
  close as ATR14 seed. ATR/close≥2% refers to 4-hour ATR, NOT daily. Require
  24-hour approximate dollar volume ≥$10M (hourly close×volume); rank descending
  by volume then symbol. Crypto venue is Alpaca US, not aggregated exchanges.
- Raw prices are not split-adjusted. Daily close×volume and hourly close×volume
  approximate turnover, not exact execution notional. REST snapshots are not
  original receipt-time data, and the current asset list is not historical
  membership. Asset snapshots must be contemporaneous; historical membership
  requires separately archived and verified assets/eligibility. Results explicitly
  do not claim point-in-time universe reconstruction.
- Evidence source and timestamp must match the chosen decision feed. Missing,
  stale, future, invalid, mismapped, restricted, and capacity-blocked symbols
  stay visible with a stable reason. No branch silently falls back to another
  feed. Active and blocked entries remain WATCH_ONLY; no simulated fill.
- `subscription_diff` plans unsubscribe before subscribe, preserves pinned
  symbols (e.g. open positions), deduplicates and respects caller-supplied
  capacity. It cannot assume a subscription entitlement, send orders, or alter
  an actual stream.

## Usage and limitations
`discover_assets(client, "EQUITY")` queries SDK metadata using an injected
authenticated client. `collect_equity_evidence(stock_history_client, symbols,
screen_time, "sip")` collects raw daily/minute evidence in bounded symbol
batches; source timestamps are assigned when each batch is received. It uses
the existing data adapter SDK/normalization rather than the legacy provider
that falls back between feeds. For crypto, `collect_crypto_evidence` uses
`AlpacaBarDataClient.historical`. Pass returned evidence and current asset
snapshot to `screen(..., as_of, feed, ScreenerConfig(subscription_capacity=...))`.
The caller must supply a declared entitlement capacity, not a guessed plan size.
SDK collection is read-only; a production scheduler should cache prior-day
statistics and premarket windows to avoid full-universe history requests at
09:15. Latency/entitlement, live collection coverage and API rate limits have
not been authenticated or benchmarked, and a batch that misses the screening
decision cannot be claimed as an on-time signal.

## SDK references
- [Assets](https://alpaca.markets/sdks/python/api_reference/trading/assets.html)
- [GetAssetsRequest](https://alpaca.markets/sdks/python/api_reference/trading/requests.html)
- [Asset models](https://alpaca.markets/sdks/python/api_reference/trading/models.html)
- [Asset enums](https://alpaca.markets/sdks/python/api_reference/trading/enums.html)
- [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars)
- [Market Data FAQ: timestamps and data feeds](https://docs.alpaca.markets/us/v1.1/docs/market-data-faq)
- [Real-time stock and bar revisions](https://docs.alpaca.markets/us/docs/real-time-stock-pricing-data)
