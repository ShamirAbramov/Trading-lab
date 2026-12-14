"""Probe: does Yahoo report pre-market volume? Today's pre-market for the S&P 500 + extras (read-only)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.data.universe import EXTRAS, SP500  # noqa: E402

prov = YahooProvider()
syms = sorted(set(SP500) | set(EXTRAS))[:400]
got = {s: r for s, (ok, r) in pmap(prov.premarket, syms, workers=8).items() if ok and r}
vols = sorted((r["volume"] for r in got.values()), reverse=True)
print("RESULT got", len(got), "of", len(syms), "zero volume", sum(1 for v in vols if not v), flush=True)
print("RESULT top volumes", vols[:15], flush=True)
gap = sorted(got.items(), key=lambda kv: -abs(kv[1]["gap_pct"]))[:15]
for s, r in gap:
    print("RESULT", s, r, flush=True)
js = prov._get(f"{prov.BASE}AAPL?range=1d&interval=5m&includePrePost=true", ttl=0)
q = js["chart"]["result"][0]["indicators"]["quote"][0]
print("RESULT AAPL first bars vol", q["volume"][:20], "n", len(q["volume"]), flush=True)
