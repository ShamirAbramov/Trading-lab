"""Item 30, step 2: delisted US stocks from Tiingo (owner chose a free Tiingo account, 15.12).

Read-only research, run in experiment.yml. The token comes from the repository secret TIINGO_API_TOKEN,
is sent only in the Authorization header, and is never printed, logged or saved.
1. Tiingo's public ticker list (supported_tickers.zip): US stocks on NYSE / NASDAQ / AMEX whose endDate is
   2016-2026, per year = how many delisted stocks our current lists miss.
2. With the token: for the 22 sample stocks of delisted_probe.py, every Tiingo listing of that ticker (a reused
   ticker shows more than one row) and the last daily bars before its endDate.
Writes out/tiingo_delisted.csv (the delisted list) and out/tiingo_sample.csv. Nothing is stored in the repository.
"""
import csv
import io
import json
import urllib.parse
import os
import sys
import time
import urllib.request
import zipfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delisted_probe import SAMPLE  # noqa: E402

LIST_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
API = "https://api.tiingo.com/tiingo/daily/"
US = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS"}
GAP_SEC = 80          # free plan: stay well under its hourly request limit


def ticker_list():
    req = urllib.request.Request(LIST_URL, headers={"User-Agent": "trading-lab research"})
    with urllib.request.urlopen(req, timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    with z.open(z.namelist()[0]) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, "utf-8")))


def delisted(rows, start="2016-01-01", end="2026-11-30"):
    return [r for r in rows if (r.get("assetType") or "").lower() == "stock" and r.get("exchange") in US
            and r.get("endDate") and start <= r["endDate"] <= end]


def prices(ticker, start, end, token):
    url = f"{API}{urllib.parse.quote(ticker)}/prices?startDate={start}&endDate={end}"
    req = urllib.request.Request(url, headers={"Authorization": f"Token {token}",
                                               "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main():
    os.makedirs("out", exist_ok=True)
    rows = ticker_list()
    dl = delisted(rows)
    print(f"Tiingo list: {len(rows)} rows; US stocks that ended 2016-2026: {len(dl)}", flush=True)
    print("by year:", dict(sorted(Counter(r["endDate"][:4] for r in dl).items())), flush=True)
    with open("out/tiingo_delisted.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dl[0]) if dl else ["ticker"])
        w.writeheader()
        w.writerows(dl)
    token = os.environ.get("TIINGO_API_TOKEN", "").strip()
    out = []
    for sym, left, why in SAMPLE:
        listings = [r for r in rows if r.get("ticker", "").upper() == sym]
        near = sorted({r.get("ticker", "") for r in rows if r.get("ticker", "").upper().startswith(sym)
                       and r.get("ticker", "").upper() != sym})[:6]
        line = dict(symbol=sym, left_approx=left, reason=why, listings=len(listings),
                    ranges=" | ".join(f"{r.get('exchange')} {r.get('startDate')}..{r.get('endDate')}" for r in listings),
                    bars=0, last_date="", last_close="", error="", similar=" ".join(near))
        if not token:
            line["error"] = "no token"
        else:
            try:
                js = prices(sym, "2016-01-01", "2026-11-30", token)
                if js:
                    line.update(bars=len(js), last_date=js[-1]["date"][:10], last_close=js[-1].get("adjClose"))
            except Exception as e:
                code = getattr(e, "code", None)
                line["error"] = f"HTTP {code}" if code else type(e).__name__
            time.sleep(GAP_SEC)
        out.append(line)
        print(f"{sym:5} left~{left} listings={line['listings']} [{line['ranges']}] bars={line['bars']} "
              f"last={line['last_date']} close={line['last_close']} {line['error']} similar={line['similar']}", flush=True)
    with open("out/tiingo_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"prices for {sum(1 for r in out if r['bars'])}/{len(out)} sample stocks", flush=True)


if __name__ == "__main__":
    main()
