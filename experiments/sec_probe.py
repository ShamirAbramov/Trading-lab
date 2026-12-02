"""Diagnose SEC access from the runner (retries over several minutes) + Yahoo fundamentals timeseries depth."""
import json
import sys
import time
import urllib.error
import urllib.request

UA = "TradingLab research tradinglab@users.noreply.github.com"
URLS = ["https://www.sec.gov/files/company_tickers.json",
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"]


def get(u, ua=UA):
    req = urllib.request.Request(u, headers={"User-Agent": ua, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        b = e.read(400)
        i = b.find(b"<title>")
        return e.code, b[i:i + 90]
    except Exception as e:
        return type(e).__name__, str(e).encode()


try:
    ip = get("https://api.ipify.org")[1][:40]
except Exception:
    ip = b"?"
print("runner ip", ip, flush=True)
mins = float(sys.argv[1]) if len(sys.argv) > 1 else 8
t0 = time.time()
while time.time() - t0 < mins * 60:
    res = [(u.split("/")[-1], *get(u)) for u in URLS]
    print(time.strftime("%H:%M:%S"), [(n, s, b[:80] if s != 200 else len(b)) for n, s, b in res], flush=True)
    if all(s == 200 for _, s, _ in res):
        print("SEC OK", flush=True)
        break
    time.sleep(60)
y = ("https://query1.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/AAPL?symbol=AAPL"
     "&type=quarterlyTotalRevenue,annualTotalRevenue,quarterlyNetIncome,quarterlyDilutedEPS,quarterlyDilutedAverageShares"
     "&period1=1420070400&period2=1800000000")
s, b = get(y, "Mozilla/5.0")
print("yahoo", s, flush=True)
if s == 200:
    js = json.loads(b)
    for r in js["timeseries"]["result"]:
        t = r["meta"]["type"][0]
        pts = r.get(t) or []
        print(" ", t, len(pts), [p and p.get("asOfDate") for p in pts[:1] + pts[-1:]], flush=True)
