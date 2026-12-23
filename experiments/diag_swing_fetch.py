"""Why does the swing scan's daily fetch keep only 1-3 of 1,526 series since 23.12 01:14Z? Fetch a sample of the
swing universe exactly as Cloud._scan does (provider chain from lab/config.json, Scanner.fetch_daily, completed())
and print, per symbol, the source, the last bar's time and whether swing_fetch.valid_series accepts it."""
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone

BR = sys.argv[1] if len(sys.argv) > 1 else "main"
subprocess.run(["git", "fetch", "-q", "origin", BR], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab", "lab/config.json"], check=True)
sys.path.insert(0, os.getcwd())
from tradinglab.config import Workspace  # noqa: E402
from tradinglab.cloud import Cloud  # noqa: E402
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab import swing_fetch  # noqa: E402
from tradinglab.paper import completed  # noqa: E402
from tradinglab.scanner import ScanFilters, Scanner  # noqa: E402

c = Cloud("lab")
now = datetime.now(timezone.utc)
syms = c.universe("swing")
print("universe", len(syms), "now", now.isoformat(), "expected", swing_fetch.completed_session(now))
sample = syms[:30] + syms[-10:]
sc = Scanner(c.provider, sample, ScanFilters(), None, lambda s: None, log=print)
got = sc.fetch_daily(now.astimezone(cal.ET).date(), symbols=sample)
exp = swing_fetch.completed_session(now)
cnt = Counter()
for s in sample:
    se = got.get(s)
    if se is None:
        print("MISSING", s, sc.errors.get(s) if hasattr(sc, "errors") else "")
        cnt["missing"] += 1
        continue
    raw_last = se.bars[-1].time if se.bars else None
    cs = completed(se, now)
    ok = swing_fetch.valid_series(s, cs, exp)
    cnt[(se.source, ok)] += 1
    print(s, se.source, "synthetic" if se.synthetic else "", se.timeframe, "raw_last", raw_last, "completed_last",
          cs.bars[-1].time if cs.bars else None, "valid", ok)
print("SUMMARY", {str(k): v for k, v in cnt.items()})
