# Independent end-of-day paper replay
Run from the repository root with Python 3.11+.
Use only a completed normal 09:30–16:00 New York session. The project NYSE calendar rejects holidays and early closes; verify any exceptional historical closures against the exchange. The chart snapshot has a shared date and cannot establish every bar's date or availability independently.

    python3 -B -m unittest discover -s experiments/codex_isolated
    python3 -m experiments.codex_isolated.replay track_radar.json market_intraday.json > review.json

Use lab/signals/track_radar.json and the matching Pages data/market_intraday.json. Keep input and output local. No external requests, scheduling, broker, risk configuration or production state writes.
One independent long scenario per symbol and strategy, first eligible signal even if fill fails. First five-minute open strictly after signal and observation. Stop before target on ambiguous bars, gap exit at open, otherwise close at session end. Zero volume or missing bar prevents fills or leaves an unresolved position. Signal prices are rounded by the source. Estimated round trip 25 bp, stress 50 bp. This is a retrospective chart approximation without quote depth, capital limits, FX or a portfolio return. Repeated names across strategies are correlated. Post-close corrections and incomplete coverage can bias estimates.

## Session verification

A top-level day and updated timestamp cannot establish a bar's session. For each
symbol, supply full ISO timestamps in the first column of every five-minute bar
(e.g. 2023-03-13T13:30:00Z), or use HH:MM New York labels together with a
session_by_symbol mapping derived from the original timestamps after filtering
each series to one day. Never copy the shared chart day into this mapping.
A conflicting date invalidates the entire series. ISO timestamps require seconds,
an offset and at most six fractional digits. Dates are checked in America/New_York.

    {"updated":"2023-03-13T21:00:00Z","day":"2023-03-13",
     "session_by_symbol":{"AAA":"2023-03-13"},
     "bars":{"AAA":[["15:55",100,101,99,100,10]],
             "BBB":[["2023-03-13T19:55:00Z",100,101,99,100,10]]}}

unverified_session, wrong_session and invalid_time have no return. Quarantine
such records, retain missing fills separately and never substitute a zero return.
Tests include order reversal, both US daylight saving transitions, stale symbols
and a one-nanosecond offset. This consumer does not modify the chart producer.
