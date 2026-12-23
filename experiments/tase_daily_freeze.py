"""Freeze the Tel Aviv daily bars (ml_tase.PAIRS, Yahoo, 20 years) to out/tase_daily.csv + sha256, so the honest
tests run on data that does not change. Read-only fetch; the file goes to the private collab repo, not this one."""
import csv, hashlib, json, os, sys
from datetime import datetime, timezone
sys.path.insert(0, os.getcwd())
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
os.makedirs("out", exist_ok=True)
D = ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date(), days=7300)
rows = 0
with open("out/tase_daily.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["symbol", "date", "open", "high", "low", "close", "volume", "source", "adjusted"])
    for s in sorted(D):
        se = D[s]
        bars = se.bars if hasattr(se, "bars") else se          # ml_tase.fetch returns {symbol: [Bar, ...]}
        src = getattr(se, "source", "yahoo")
        for b in bars:
            w.writerow([s, b.time.date().isoformat(), b.open, b.high, b.low, b.close, b.volume, src,
                        getattr(se, "adjusted", "")]); rows += 1
h = hashlib.sha256(open("out/tase_daily.csv", "rb").read()).hexdigest()
print("MP_JSON " + json.dumps(dict(symbols=len(D), rows=rows, sha256=h, at=datetime.now(timezone.utc).isoformat())))
import base64, gzip
blob = base64.b64encode(gzip.compress(open("out/tase_daily.csv", "rb").read(), mtime=0)).decode()
for i in range(0, len(blob), 4000):
    print("TASEB64 %06d %s" % (i // 4000, blob[i:i + 4000]))
print("TASEB64_END", len(blob))
