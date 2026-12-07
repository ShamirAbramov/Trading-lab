"""Why did the radar miss a breakout today? Replays one symbol minute by minute with the radar's own rules.

usage: python experiments/missed_breakout.py DOGZ [YYYY-MM-DD]
Prints, for every minute, the armed levels (as the 5-minute scan would have set them) and the first rule
that rejected the breakout, plus what the live spark quote looks like right now.
"""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import radar  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

sym = sys.argv[1].upper()
day = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else datetime.now(timezone.utc).astimezone(cal.ET).date()
yp = YahooProvider(HttpClient(cache_dir="/tmp/cache"))
one = [b for b in yp.intraday(sym, "1m", 1).bars if cal.to_et(b.time).date() == day]
five = [b for b in yp.intraday(sym, "5m", 2).bars if cal.to_et(b.time).date() == day]
d = yp.daily(sym, day - timedelta(days=45), day).bars
prior = [b for b in d if cal.to_et(b.time).date() < day]
prev_close = prior[-1].close if prior else None
adv = sum(b.volume for b in prior[-20:]) / len(prior[-20:]) if prior else None
print(f"{sym} {day}: 1m bars {len(one)}, 5m bars {len(five)}, prev_close {prev_close}, adv(20d) {adv}")
print("spark now:", json.dumps({k: str(v) for k, v in (yp.spark([sym]).get(sym) or {}).items()}))
open_t = cal.session(day)[0]
cum = 0
for b in one:
    cum += b.volume
    t = b.time
    mins = (t - open_t).total_seconds() / 60 + 1
    if mins > 150:
        break
    scan_t = t - timedelta(seconds=(t.minute % 5) * 60 + t.second)        # last 5-minute scan before this minute
    today5 = [x for x in five if x.time + timedelta(minutes=5) <= scan_t]
    lv = radar.arm_levels(today5, prev_close, adv)
    q = dict(price=b.high, day_volume=cum, prev_close=prev_close)
    why = "ok"
    if not lv:
        why = f"not armed yet ({len(today5)} closed 5m bars, needs 3)"
    elif mins < radar.MIN_MINUTES:
        why = "first 15 min"
    elif b.high < lv["hod"] * (1 + radar.BREAK_MARGIN):
        why = f"no new high (hod {lv['hod']})"
    else:
        chg = 100 * (b.high / prev_close - 1) if prev_close else None
        rv = cum / (adv * radar.expected_volume_fraction(mins)) if adv else None
        if chg is None or chg < radar.MIN_UP_PCT:
            why = f"up only {chg}"
        elif lv["vwap"] and b.high <= lv["vwap"]:
            why = f"below vwap {lv['vwap']}"
        elif rv is None or rv < radar.MIN_RVOL:
            why = f"rvol {rv}"
    ev = radar.check(sym, lv, q, mins, day_on=True) if lv else None
    print(f"{cal.to_et(t):%H:%M} hi {b.high:.4f} cumvol {cum:>10,} -> {'BREAKOUT ' + str(ev['score']) if ev else why}")
