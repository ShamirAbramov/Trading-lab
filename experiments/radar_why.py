"""Why did the radar not flag today's big risers? Replays radar.check minute by minute (1m bars) for given symbols:
armed levels from the closed 5-minute bars, live price = 1m close, day volume = cumulative, ADV = 20-day median."""
import os
import sys
from datetime import timedelta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import radar  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

yp = YahooProvider()
for s in sys.argv[1:]:
    try:
        m1 = yp.intraday(s, "1m", 1).bars
        b5 = yp.intraday(s, "5m", 1).bars
        day = cal.to_et(m1[-1].time).date()
        m1 = [b for b in m1 if cal.to_et(b.time).date() == day]
        b5 = [b for b in b5 if cal.to_et(b.time).date() == day]
        d = yp.daily(s, day - timedelta(days=45), day).bars
        prior = [b for b in d if cal.to_et(b.time).date() < day]
        vols = sorted(b.volume for b in prior[-20:])
        adv = vols[len(vols) // 2]
        pc = prior[-1].close
        reasons, first_ok = {}, None
        cum = 0
        for b in m1:
            cum += b.volume
            mins = (cal.to_et(b.time) - cal.to_et(b.time).replace(hour=9, minute=30)).total_seconds() / 60 + 1
            closed5 = [x for x in b5 if x.time + timedelta(minutes=5) <= b.time]
            lv = radar.arm_levels(closed5, pc, adv)
            if not lv:
                continue
            q = dict(price=b.close, day_volume=cum, prev_close=pc)
            ev = radar.check(s, lv, q, mins)
            if ev and not first_ok:
                first_ok = (cal.to_et(b.time).strftime("%H:%M"), ev["change_pct"], ev["rvol"])
            if not ev and mins >= 15 and mins <= 120:
                if b.close < lv["hod"] * 1.001:
                    k = "no new high"
                elif 100 * (b.close / pc - 1) < 2:
                    k = "up < 2%"
                elif lv.get("vwap") and b.close <= lv["vwap"]:
                    k = "below vwap"
                else:
                    rv = cum / (adv * radar.expected_volume_fraction(mins))
                    k = f"rvol<1.5 ({rv:.2f})" if rv < 1.5 else "other"
                    k = "rvol<1.5" if rv < 1.5 else "other"
                reasons[k] = reasons.get(k, 0) + 1
        rv_now = cum / (adv * radar.expected_volume_fraction(min(390, (cal.to_et(m1[-1].time) - cal.to_et(m1[-1].time).replace(hour=9, minute=30)).total_seconds() / 60)))
        print("RESULT", s, "first radar breakout:", first_ok, "| rejected minutes (first 2h):", reasons, f"| day rvol now {rv_now:.2f} adv {adv:,.0f}", flush=True)
    except Exception as e:
        print("RESULT", s, "error", repr(e)[:150], flush=True)
