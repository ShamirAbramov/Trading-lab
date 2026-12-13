"""Walk-forward test of the market-regime layer (tradinglab/ml_regime.py) on ~5 years of Tel Aviv gap signals."""
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_regime, ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

now = datetime.now(timezone.utc)
prov = YahooProvider(HttpClient())
rows = ml_tase.samples(ml_tase.fetch(prov, now.date()))
vix, spy = ml_regime.fetch(prov, now.date())
print("RESULT vix days", len(vix), "spy", len(spy), flush=True)
doc = ml_regime.build(rows, vix, spy, now)
wf = doc["walk_forward"]
print("RESULT n", doc["n"], "active", doc["active"], flush=True)
print("RESULT wf", {k: v for k, v in wf.items() if k != "folds"}, flush=True)
for k, v in sorted(doc["regimes"].items()):
    print("RESULT regime", k, v, flush=True)
for f in wf["folds"]:
    print("RESULT fold", f, flush=True)
