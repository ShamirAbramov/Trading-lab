"""Dry run of today's opening scanner on real pre-market data (temp folder, no state, no alerts)."""
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import opening  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402

yp = YahooProvider()
syms = sorted(set(SP500) | set(EXTRAS))
liq = {s: 1e9 for s in syms}
home = tempfile.mkdtemp()
now = datetime.now(timezone.utc)
res = opening.scan(home, yp, syms, now, None, liq)
print("RESULT scan", json.dumps(res, default=str)[:600], flush=True)
dd = opening.load(home)["days"]
for d, v in dd.items():
    print("RESULT day", d, "checked", v.get("checked"), "scanned_at", v.get("scanned_at"), flush=True)
    print("RESULT index", json.dumps(v.get("premarket_market"), default=str)[:400], flush=True)
    for w in v.get("watch", []):
        print("RESULT watch", json.dumps(w, default=str)[:300], flush=True)
