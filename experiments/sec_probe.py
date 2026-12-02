"""Diagnose SEC access from the runner: status per endpoint and User-Agent (no data kept)."""
import time
import urllib.error
import urllib.request

UAS = ["TradingLab research tradinglab@users.noreply.github.com",
       "TradingLab research (paper-trading study) tradinglab@users.noreply.github.com",
       "TradingLab tradinglab@users.noreply.github.com",
       "Mozilla/5.0 (compatible; TradingLab research; tradinglab@users.noreply.github.com)"]
URLS = ["https://www.sec.gov/files/company_tickers.json",
        "https://www.sec.gov/include/ticker.txt",
        "https://data.sec.gov/submissions/CIK0000320193.json",
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/2024q1_form345.zip"]
for ua in UAS:
    for u in URLS:
        req = urllib.request.Request(u, headers={"User-Agent": ua, "Accept-Encoding": "identity", "Accept": "*/*"},
                                     method="HEAD" if u.endswith(".zip") else "GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read(200) if req.method == "GET" else b""
                print("OK ", r.status, ua[:40], u, body[:60], flush=True)
        except urllib.error.HTTPError as e:
            print("ERR", e.code, ua[:40], u, e.read(300)[:300], flush=True)
        except Exception as e:
            print("EXC", type(e).__name__, ua[:40], u, e, flush=True)
        time.sleep(0.5)
