"""Why the Tel Aviv evening settlement of a day has not booked: replays tase.evaluate() for that day with the live
plan, live rows and admission refs from lab/, and prints what each admitted symbol would book and why it may be dropped."""
import json, sys
from datetime import date, timedelta
sys.path.insert(0, ".")
from tradinglab import tase
from tradinglab.data.providers import YahooProvider
day = sys.argv[1] if len(sys.argv) > 1 else "2026-12-25"
doc = json.load(open("lab/tase.json"))["days"][day]
bot = json.load(open("lab/robot.json"))["days"][day]
fixed, refs = bot.get("tase_admissions") or {}, bot.get("tase_admission_refs") or {}
yp = YahooProvider()
d = date.fromisoformat(day)
for r in doc["plan"]:
    if r["symbol"] in fixed:
        bars = yp.daily(r["ta"], d - timedelta(days=5), d + timedelta(days=1)).bars
        print("MP_JSON", json.dumps(dict(sym=r["symbol"], daily=[(b.time.isoformat(), b.open, b.close) for b in bars][-3:],
                                         ref=refs.get(r["symbol"])), ensure_ascii=False))
tr = tase.evaluate(yp, day, doc["plan"], 1.0, budget=19428, cap=6476, equity=19428, live=doc.get("live"), fixed_sizes=fixed)
for t in tr:
    ref = refs.get(t["symbol"]) or {}
    print("MP_JSON", json.dumps(dict(sym=t["symbol"], open=t.get("open"), side=t.get("side"), ret=t.get("ret_pct"), pnl=t.get("pnl_ils"),
                                     exit=t.get("exit"), entry=t.get("entry"), ref_open=ref.get("open"),
                                     kept=all(ref.get(k) is None or ref[k] == t.get(k) for k in ("open", "side"))), ensure_ascii=False))
print("MP_JSON", json.dumps(dict(evaluated=len(tr), admitted=sorted(fixed))))
