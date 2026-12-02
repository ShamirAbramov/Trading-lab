"""Probe free sources for a whole-market US universe (beyond the S&P 500). Prints results to the log."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

UA = {"User-Agent": YahooProvider.UA["User-Agent"] if hasattr(YahooProvider, "UA") else "Mozilla/5.0"}
http = HttpClient()


def show(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"OK   {name} ({time.time() - t:.1f}s): {r}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[:200]}")


def nasdaq_lists():
    out = {}
    for f in ("nasdaqlisted.txt", "otherlisted.txt"):
        txt = http.get(f"https://www.nasdaqtrader.com/dynamic/SymDir/{f}", headers=UA).decode("utf-8", "replace")
        rows = [r.split("|") for r in txt.splitlines()[1:] if "|" in r and not r.startswith("File Creation")]
        out[f] = len(rows)
        out[f + "_sample"] = [r[0] for r in rows[:5]]
    return out


def screener(scr):
    j = http.get_json(f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?scrIds={scr}&count=100",
                      headers=UA)
    q = j["finance"]["result"][0]["quotes"]
    return dict(n=len(q), sample=[(x.get("symbol"), x.get("regularMarketPrice"), x.get("regularMarketVolume"),
                                   x.get("marketCap")) for x in q[:5]])


def dogz():
    p = YahooProvider(http)
    from datetime import date, timedelta
    s = p.daily("DOGZ", date.today() - timedelta(days=60), date.today())
    b = s.bars[-20:]
    dv = sorted(x.close * x.volume for x in b)[len(b) // 2]
    rets = [abs(b[i].close / b[i - 1].close - 1) for i in range(1, len(b))]
    return dict(last=b[-1].close, median_dollar_vol=round(dv), avg_abs_daily_move_pct=round(100 * sum(rets) / len(rets), 2))


show("nasdaqtrader symbol lists", nasdaq_lists)
for scr in ("most_actives", "day_gainers", "small_cap_gainers", "aggressive_small_caps"):
    show(f"yahoo screener {scr}", lambda s=scr: screener(s))
show("DOGZ daily", dogz)
print(json.dumps({"done": True}))
