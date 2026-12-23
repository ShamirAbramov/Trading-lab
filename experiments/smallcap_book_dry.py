"""Dry run of tradinglab.smallcap_book on the radar records already on main (from 2026-12-08), to check the
selection and the dollar-volume lookup before the book starts. Writes nothing to lab/."""
import json, os, subprocess, sys
BR = sys.argv[1] if len(sys.argv) > 1 else "feat/smallcap-book"
subprocess.run(["git", "fetch", "-q", "origin", BR, "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab"], check=True)
subprocess.run(["git", "checkout", "-q", "origin/main", "--", "lab/strategy_track"], check=True)
sys.path.insert(0, os.getcwd())
from tradinglab import smallcap_book as sb, tracking  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from datetime import date, timedelta  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
p = YahooProvider(HttpClient())
def adv(sym, day):
    d = date.fromisoformat(day)
    try:
        bars = [b for b in p.daily(sym, d - timedelta(days=45), d).bars if cal.to_et(b.time).date() < d]
    except Exception as e:
        return None
    dv = [b.close * b.volume for b in bars[-20:]]
    return sum(dv) / len(dv) if len(dv) >= 10 else None
recs = tracking.load("lab", "radar")
a = [r for r in recs if r.get("strategy") == "radar_a"]
print("radar records", len(recs), "grade A", len(a))
picks = sb.select(recs, adv, start="2026-12-08")
d = sb.book(picks, fx=3.2)
print("MP_JSON " + json.dumps(dict(picks=[(x["symbol"], x["signal_time"][:16], round(x["adv_usd"] / 1e6, 1), x.get("ret_final")) for x in picks],
                                   equity=d["equity_ils"], n=d["n_trades"], wins=d["wins"]), ensure_ascii=False))
