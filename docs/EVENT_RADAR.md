# Event Radar phase 1 — Tel Aviv watch observations only

This is an offline scaffold, not a deployment or replacement for the existing
scanner. No notifications, API defaults, paid subscriptions, credentials,
broker API, signals or orders are introduced. US news/snapshot and a separate
closed-candle confirmation stage are intentionally not implemented in phase 1.

## Sources and contracts

- [TASE Data Services](https://www.tase.co.il/en/content/products_lobby/data_services)
  and [TASE data product terms/catalogue](https://www.tase.co.il/en/content/products_lobby/datastore_pricelist):
  use the subscribed, documented MAYA feed for actual transport. Do not infer
  an endpoint from the public Maya website or treat delayed display data as a
  realtime feed. No authenticated payload was tested.
- `fetch_maya_events(fetch_rows, detection_time=..., category_map=...)` accepts
  an explicitly supplied authorized transport mapped to the local contract:
  report_id, symbol, title, published_at (offset-aware), category, source_url.
  Map provider category codes to contract, order, regulatory_approval, or
  guidance, using verified documentation. No headline-only guess is treated
  as material. Bad timestamps and unsupported categories are excluded; fetch
  errors propagate. Dedup is within a batch only.
- The opening adapter requires a dated, authorized **all listed equities** roster,
  not TA-125/TA-SME60 memberships. Index metadata is no longer an eligibility
  gate. IDs must be unique and reconcile with the official independent count.
  The [official TASE All Shares list](https://market.tase.co.il/he/market_data/securities/info/all?cl1=1&dType=1)
  displayed **556 records as of 2026-12-21** (19 pages), including different
  trading statuses. Its CSV export required registered-user login; a full
  authorized export and provider symbol mapping have **not** been obtained.
  Do not infer Yahoo `.TA` symbols from exchange display names.
- `load_equity_roster(path)` accepts a normalized authorized JSON export with
  existing `issuers` rows (security_id, verified provider symbol when available,
  verified MAYA name/aliases), and an `equity_roster` object containing
  `effective_session` (ISO date), `available_at` (offset-aware), `security_ids`,
  `official_count`, and `all_equities_verified: true`. The last flag is a
  caller attestation, not proof of live authorization. No complete export
  means unavailable opening coverage, never index-only coverage masquerading
  as the whole exchange.
- `scan_opening(now=..., verified_trading_session=..., roster=..., snapshots=...)`
  uses a verified TASE calendar session, roster available before 09:25,
  comparable opening and previous-close prices, an actual opening print
  and current ILS turnover. At 10:05 local, a gap **strictly above 3%** and
  turnover **at least 2x** the comparable median (five prior sessions minimum)
  remain the opening-gap tests; an absolute **₪250,000** turnover floor is
  also mandatory. A later explicitly configured checkpoint requires its
  own matching baseline, useful for Group B's 10:15 opening or extended
  auctions. A not-yet-open instrument remains blocked, not a zero gap.
- For all material MAYA events, retain unrecognized companies with the
  original name, report ID/link and `UNMAPPED.TA` as a non-tradable
  placeholder. The dashboard records `UNKNOWN_SYMBOL_MAPPING`.
  With a verified mapped identity, pre-opening or closed-session reports
  remain `PRE_OPEN_PENDING_LIQUIDITY`; after open, missing quote/price/turnover
  means `MISSING_DATA`, stale quotes mean `STALE_DATA`, and turnover below
  ₪250,000 means `LOW_TURNOVER_ILS`. An active watch needs a valid positive
  price and verified current session quote, never an invented clock.
  Re-evaluation may change block status without replacing the original
  detection clock. All remain watches; no orders or simulated fills.
- `watch_payload` returns a canonical `WATCH_ONLY` record with `event_time`
  (exchange opening or provider publication) and `detection_time` distinct.
  Opening snapshots also keep `snapshot_time`, not an invented bid/ask quote time.
  UTC is serialized with an offset, while time-window decisions use Asia/Jerusalem.

## Validate

`PYTHONPATH=. python -m unittest discover -s tests -p 'test_event_radar*.py' -v`

All tests use fixtures; do not call live services or enable trading on the strength
of passing fixtures. Before connecting live, verify authenticated catalogue access,
provider schema and time precision, legal use of any derived public display, official
effective all-equity roster, exchange session/auction state and same-time comparable
turnover availability. Then observe coverage and alert lag in a private paper pilot.

## Scanner facade and user-supplied example
The scanner-facing module is `tradinglab/tase_event_radar.py`.
`python -m tradinglab.tase_event_radar` inspects the local universe; it cannot
make requests or trigger trades. The canonical payload carries `status`,
`is_simulated_fill=False`, source `event_time` and `detection_time` in UTC,
and explicit `event_time_ist` and `detection_time_ist` with Israel offsets.

The user-proposed path is `https://mayaapi.tase.co.il/api/report/filter`.
It has not been verified as a documented, authorized feed by us. Do not send
guessed authentication headers, assume `Reports/RptCode/PubDate` are current,
or turn fetch errors into empty results. The response adapter is configured
with the verified provider envelope and field map; fixtures demonstrate the
contract only. A missing publication time cannot fall back to detection time.
Issuer fallback strips the legal suffix from a name only when it matches
exactly one validated issuer; stable security ID takes precedence. The bundled
`tase_universe.json` is an explicitly partial historical index roster; a verified complete
all-equity dataset and mappings are still needed; it is not passed to a live scheduler.

`PYTHONPATH=. python -m pytest -q tests/test_event_radar_maya.py tests/test_event_radar_opening.py tests/test_tase_event_radar.py`

The included historical roster is derived from the public TASE weights exports
for 2026-12-21 at index IDs 137 and 147, with exactly 124 and 60 displayed
constituents. It stores identifiers and display names only, not weights/prices
or licensed raw records. Unknown Yahoo and authenticated MAYA names stay null.
The snapshot's existence later in the day is not evidence it was available
before the morning scan; a separately timestamped full-equity roster is required.
The MTRN seed is discovery-only: this roster does not include it in either index.

## Unified dashboard export

The TASE `build_tase_snapshot` consumes the normalized MAYA watches, the
10:05 opening scan and independently timestamped quotes. The US
`build_us_snapshot` consumes normalized Alpaca/Finnhub headlines or SEC
filings and an authorized quote snapshot. Spread uses the bid/ask midpoint.
US volume means USD traded notional on the caller's documented intraday
window, not share count. A snapshot's capture clock is not a quote clock.

Pass each batch to `tradinglab.radar_aggregator.write_batch(home, market=...,
batch=...)`, with `market="TASE"` or `market="US"`. The default makes the data
private. Specify `distribution_approved=True` **only** after verifying the
provider's redistribution terms for the exact payload: Pages is public.
The existing site builder reads those approved batches and emits
`data/live_radar.json`. The Pages publish script carries yesterday's public
output forward; the aggregator deduplicates event IDs and expires detections
older than 24 hours. If sources are not configured, the UI reports unavailable
coverage rather than claiming a successful empty scan.

Documented provider interfaces: [Alpaca stock snapshots](https://docs.alpaca.markets/us/reference/stocksnapshots),
[Finnhub company news](https://finnhub.io/docs/api/company-news), and
[SEC RSS](https://www.sec.gov/about/rss-feeds). Provider transport still
needs deployment with authorized credentials and verified MAYA field mapping.
No schedule, brokerage integration, fake fills, or live transport is enabled here.
