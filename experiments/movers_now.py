"""Right now in New York: the biggest risers since the open across S&P 500 + extras + the day universe, split into
the overnight gap and the move since the open, with price, first-candle RVOL and whether they were on the scanner list."""
import json
import os
import sys
from statistics import mean
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402

yp = YahooProvider()
syms = sorted(set(SP500) | set(EXTRAS) | set(json.load(open("lab/day_universe.json"))["symbols"]))
WATCH = set(sys.argv[1:])


def one(s):
    b = yp.intraday(s, "5m", 5).bars
    days = sorted({x.time.astimezone(cal.ET).date() for x in b})
    d = days[-1]
    t = [x for x in b if x.time.astimezone(cal.ET).date() == d and (x.time.astimezone(cal.ET).hour, x.time.astimezone(cal.ET).minute) >= (9, 30)]
    prevd = [x for x in b if x.time.astimezone(cal.ET).date() == days[-2]]
    pc = prevd[-1].close
    firsts = [[x for x in b if x.time.astimezone(cal.ET).date() == k][0].volume for k in days[:-1]]
    rv = t[0].volume / mean(firsts) if firsts and mean(firsts) else None
    o = t[0].open
    hi = max(x.high for x in t)
    return dict(sym=s, price=t[-1].close, gap=100 * (o / pc - 1), since_open=100 * (t[-1].close / o - 1),
                day=100 * (t[-1].close / pc - 1), open_to_high=100 * (hi / o - 1), rvol=rv, dollar=sum(x.close * x.volume for x in t),
                time=t[-1].time.astimezone(cal.ET).strftime("%H:%M"))


got = [r for s, (ok, r) in pmap(one, syms, workers=8).items() if ok and r]
print("RESULT checked", len(got), "of", len(syms), flush=True)
for r in sorted(got, key=lambda r: -r["since_open"])[:15]:
    print("RESULT up", f"{r['sym']:6s} since_open {r['since_open']:+.1f}% gap {r['gap']:+.1f}% day {r['day']:+.1f}% "
          f"open->high {r['open_to_high']:+.1f}% price {r['price']:.2f} rvol1 {r['rvol'] or 0:.1f} $vol {r['dollar'] / 1e6:.0f}M "
          f"{'WATCH' if r['sym'] in WATCH else ''} at {r['time']}", flush=True)
print("RESULT breadth since open: up", sum(1 for r in got if r["since_open"] > 0), "down", sum(1 for r in got if r["since_open"] < 0), flush=True)
print("RESULT up 3%+ since open", sum(1 for r in got if r["since_open"] >= 3), "up 5%+", sum(1 for r in got if r["since_open"] >= 5), flush=True)
