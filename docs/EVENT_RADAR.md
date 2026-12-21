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
- Index adapter inputs are normalized point-in-time memberships of both
  [TA-125](https://market.tase.co.il/en/market_data/index/137/components/securities_data)
  and [TA-SME60](https://market.tase.co.il/en/market_data/index/147/components/securities_data).
  Membership effective session must be today's verified session, with
  information available before pre-opening. Deduplicate on exchange security
  IDs, not on the issuer title. User-supplied fixtures are not an official stock list.
- `scan_opening(now=..., verified_trading_session=..., memberships=..., snapshots=...)` is
  pure logic. The caller supplies a verified TASE calendar session (not inferred from
  weekday), verified comparable opening and previous-close prices on the same basis,
  a timestamped regular opening print and cumulative ILS turnover snapshot captured
  during 10:05 local, and median turnover at the same time from completed prior sessions.
- At 10:05 Asia/Jerusalem the default test is upward gap **strictly above 3%**
  and turnover **at least 2x** its comparable median (research default, minimum
  five historical sessions). This tests opening price / previous close, not last price.
  [Official TASE schedule](https://www.tase.co.il/en/content/knowledge_center/trading_vacation_schedule)
  lists shares in Group B as opening at 10:15, and openings can be extended.
  Instruments without a confirmed open are counted under missing/not-open, never
  as zero gappers or fake prices. A later observation is a separate future stage.
- `watch_payload` returns a canonical `WATCH_ONLY` record with `event_time`
  (exchange opening or provider publication) and `detection_time` distinct.
  Opening snapshots also keep `snapshot_time`, not an invented bid/ask quote time.
  UTC is serialized with an offset, while time-window decisions use Asia/Jerusalem.

## Validate

`PYTHONPATH=. python -m unittest discover -s tests -p 'test_event_radar*.py' -v`

All tests use fixtures; do not call live services or enable trading on the strength
of passing fixtures. Before connecting live, verify authenticated catalogue access,
provider schema and time precision, legal use of any derived public display, official
effective constituent history, exchange session/auction state and same-time comparable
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
`tase_universe.json` remains incomplete until both memberships and mapping
are sourced and date-validated; it is not passed to a live scheduler.

`PYTHONPATH=. python -m pytest -q tests/test_event_radar_maya.py tests/test_event_radar_opening.py tests/test_tase_event_radar.py`

The included historical roster is derived from the public TASE weights exports
for 2026-12-21 at index IDs 137 and 147, with exactly 124 and 60 displayed
constituents. It stores identifiers and display names only, not weights/prices
or licensed raw records. Unknown Yahoo and authenticated MAYA names stay null.
The snapshot's existence later in the day is not evidence it was available
before the morning scan; a separately timestamped membership feed is required.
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
