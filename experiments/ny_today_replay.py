"""New York today: what the radar rules would have done on every stock of the day universe (first breakout per stock,
15-120 min after the open, new high above the closed-5m high, up >= 2%, above VWAP), entering at the NEXT minute's
open + 0.05% slippage, stop 1.5 ATR below the broken high, target 2R, otherwise marked at the last price now.
Shown with and without the volume rule, and with the owner's $20M-so-far rule. Costs 0.25% per round trip."""
import json
import os
import sys
from datetime import timedelta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import radar  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

yp = YahooProvider()
syms = sorted(set(json.load(open("lab/day_universe.json"))["symbols"]) | set(sys.argv[1:]))
COST = 0.25


def one(s):
    m1 = yp.intraday(s, "1m", 1).bars
    day = cal.to_et(m1[-1].time).date()
    m1 = [b for b in m1 if cal.to_et(b.time).date() == day and (9, 30) <= (cal.to_et(b.time).hour, cal.to_et(b.time).minute) < (16, 0)]
    d = yp.daily(s, day - timedelta(days=45), day).bars
    prior = [b for b in d if cal.to_et(b.time).date() < day]
    vols = sorted(b.volume for b in prior[-20:])
    adv, pc = vols[len(vols) // 2], prior[-1].close
    cum, dol = 0.0, 0.0
    groups = {}
    for x in m1:
        k5 = int(((cal.to_et(x.time) - cal.to_et(x.time).replace(hour=9, minute=30)).total_seconds() / 60) // 5)
        groups.setdefault(k5, []).append(x)
    bars5 = {k5: type(g[0])(g[0].time, g[0].open, max(x.high for x in g), min(x.low for x in g), g[-1].close, sum(x.volume for x in g))
             for k5, g in groups.items()}
    for i, b in enumerate(m1):
        cum += b.volume
        dol += b.volume * b.close
        mins = (cal.to_et(b.time) - cal.to_et(b.time).replace(hour=9, minute=30)).total_seconds() / 60 + 1
        k = int((mins - 1) // 5)
        closed = [bars5[j] for j in range(k) if j in bars5]
        lv = radar.arm_levels(closed, pc, adv)
        if not lv or mins < 15 or mins > 120 or i + 1 >= len(m1):
            continue
        ev = radar.check(s, lv, dict(price=b.close, day_volume=cum, prev_close=pc), mins, min_rvol=0)
        if not ev:
            continue
        e = m1[i + 1].open * 1.0005
        atr = lv.get("atr5") or e * 0.004
        stop = max(min(lv["hod"] - 1.5 * atr, e * 0.995), e * 0.94)
        tgt = e + 2 * (e - stop)
        px, how = None, "open"
        for x in m1[i + 1:]:
            if x.low <= stop:
                px, how = min(stop, x.open), "stop"; break
            if x.high >= tgt:
                px, how = max(tgt, x.open), "target"; break
        px = px if px is not None else m1[-1].close
        ret = 100 * (px / e - 1) - COST
        return dict(sym=s, at=cal.to_et(b.time).strftime("%H:%M"), entry=round(e, 2), how=how, ret=round(ret, 2),
                    R=round(ret / (100 * (e - stop) / e + COST), 2), rvol=round(ev["rvol"], 2), vol_ok=ev["rvol"] >= 1.5,
                    dollars_m=round(dol / 1e6), day_chg=round(100 * (m1[-1].close / pc - 1), 1))
    return None


got = [r for s, (ok, r) in pmap(one, syms, workers=8).items() if ok and r]
print("RESULT stocks checked", len(syms), "with a first breakout", len(got), flush=True)
for r in sorted(got, key=lambda r: -r["day_chg"])[:25]:
    print("RESULT", json.dumps(r), flush=True)


def tot(name, rows):
    if rows:
        print("RESULT total", name, f"n={len(rows)} wins={sum(1 for r in rows if r['ret'] > 0)} sum_ret={sum(r['ret'] for r in rows):+.1f}% "
              f"avg_ret={sum(r['ret'] for r in rows) / len(rows):+.2f}% avg_R={sum(r['R'] for r in rows) / len(rows):+.2f} "
              f"stops={sum(1 for r in rows if r['how'] == 'stop')} targets={sum(1 for r in rows if r['how'] == 'target')}", flush=True)


tot("all breakouts", got)
tot("volume rule passed (live radar)", [r for r in got if r["vol_ok"]])
tot("volume rule failed", [r for r in got if not r["vol_ok"]])
tot("owner rule >= $20M so far", [r for r in got if r["dollars_m"] >= 20])
