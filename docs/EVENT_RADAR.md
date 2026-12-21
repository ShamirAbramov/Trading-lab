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
