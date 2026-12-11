"""How long does the wider day scan take to fetch its 5-minute bars? (top 250 by dollar volume + 80 movers)
Read-only timing check: fetches data, writes out/day_scan_timing.json, trades and alerts nothing."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.cloud import Cloud                       # noqa: E402
from tradinglab.core.parallel import pmap                # noqa: E402
from tradinglab.data.market_universe import movers       # noqa: E402

c = Cloud("lab")
rows = sorted((json.load(open("lab/universe_all.json"))["symbols"]).items(), key=lambda kv: -kv[1].get("dv", 0))
top = [k for k, _ in rows[:250]]
t0 = time.time()
mv = [m["symbol"] for m in movers(c.http, cap=80)]
t_mv = time.time() - t0
syms = list(dict.fromkeys(top + mv))
res = {}
for workers in (6, 10):
    c.http.cache_dir = None                               # no cache: measure real network time
    t0 = time.time()
    out = pmap(lambda s: c.provider.intraday(s, "5m", 3), syms, workers=workers)
    res[workers] = dict(seconds=round(time.time() - t0, 1), ok=sum(1 for ok, _ in out.values() if ok), total=len(syms))
    print(workers, res[workers], flush=True)
os.makedirs("out", exist_ok=True)
json.dump(dict(movers=len(mv), movers_seconds=round(t_mv, 1), fetch=res), open("out/day_scan_timing.json", "w"), indent=1)
print(json.dumps(dict(movers=len(mv), fetch=res)))
