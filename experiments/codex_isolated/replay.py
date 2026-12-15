"""Offline, one independent long simulation per setup and symbol on a full NY session.
python replay.py track_radar.json market_intraday.json > review.json
The chart file has one shared day, not per-symbol dates. Verify provenance before use.
"""
import json
import math
import sys
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo('America/New_York')
STEP = timedelta(minutes=5)


def instant(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError('timestamp without offset')
    return dt.astimezone(NY)


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def simulate(signal, bars, start, close):
    stop, target = signal['stop'], signal['target']
    if not positive(stop) or not positive(target) or stop >= target:
        return dict(status='invalid_setup')
    table = {}
    for row in bars:
        stamp, *values = row
        if stamp in table:
            return dict(status='duplicate_bar')
        table[stamp] = values
    result = {}
    t = start
    while t < close:
        bar = table.get(t.strftime('%H:%M'))
        if not bar or len(bar) != 5 or not all(map(positive, bar)):
            return dict(result, status='pending' if result else 'no_fill', missing=t.isoformat())
        o, h, l, c, volume = bar
        if not l <= min(o, c) <= max(o, c) <= h:
            return dict(result, status='invalid_bar')
        if t == start:
            if not stop < o < target:
                return dict(status='gap_cancel')
            result = dict(entry=o, entry_time=t.isoformat())
        if o <= stop or o >= target:
            why, price = 'gap', o
        elif l <= stop:
            why, price = 'stop', stop
        elif h >= target:
            why, price = 'target', target
        elif t + STEP == close:
            why, price = 'time', c
        else:
            t += STEP
            continue
        gross = (price / result['entry'] - 1) * 100
        return dict(result, status='closed', reason=why, exit_price=price,
                    exit_bar_start=t.isoformat(), net_pct=round(gross - .25, 6),
                    stress_pct=round(gross - .50, 6))
    return dict(status='outside_session')


def replay(records, chart):
    day = datetime.fromisoformat(chart['day']).date()
    opening = datetime.combine(day, time(9, 30), NY)
    close = datetime.combine(day, time(16), NY)
    if instant(chart['updated']) < close:
        raise ValueError('requires post-close chart')
    events = {}
    for r in records:
        stamp = instant(r['signal_time'])
        if stamp.date() != day:
            continue
        available = max(stamp, instant(r['seen']))
        key = (r['strategy'], r['symbol'], stamp)
        event = (available, r['stop'], r['target'])
        if key in events and events[key] != event:
            raise ValueError('conflicting event')
        events[key] = event
    seen, ledger = set(), []
    for key, event in sorted(events.items(), key=lambda kv: (kv[1][0], kv[0])):
        strategy, symbol, stamp = key
        known, stop, target = event
        start = opening + ((known - opening) // STEP + 1) * STEP
        if not opening <= stamp <= known < close or start >= close:
            result = dict(status='outside_session')
        elif key[:2] in seen:
            result = dict(status='repeat')
        else:
            seen.add(key[:2])
            result = simulate(dict(stop=stop, target=target), chart['bars'].get(symbol, []), start, close)
        ledger.append(dict(strategy=strategy, symbol=symbol, signal=stamp.isoformat(),
                           available=known.isoformat(), **result))
    return ledger


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf8') as f, open(sys.argv[2], encoding='utf8') as g:
        print(json.dumps(replay(json.load(f)['signals'], json.load(g)), indent=2, allow_nan=False))
