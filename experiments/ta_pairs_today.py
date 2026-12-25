"""Which Tel Aviv pairs the daily pick (owner 25.12 'כן, להחליף') chooses today, from the robot's own roster."""
import json, sys, time
from datetime import date, timedelta
sys.path.insert(0, ".")
from tradinglab import tase
from tradinglab.data.providers import YahooProvider
roster = json.load(open("lab/tase_universe.json"))["symbols"]
t0 = time.time()
p = tase.dual_pairs(YahooProvider(), roster, date.today() + timedelta(days=1))
print("MP_JSON", json.dumps(dict(n=len(p), pairs=sorted(p), old=sorted(tase.PAIRS), sec=round(time.time() - t0)), ensure_ascii=False))
