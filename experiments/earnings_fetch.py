"""Free, point-in-time earnings dates (and a free surprise measure) from SEC EDGAR (owner 20.12: "קודם הדוחות").

Runs in data-sources.yml (needs SEC_CONTACT_EMAIL for the SEC's required User-Agent; the address is only sent to
sec.gov in that header and never printed). Two bulk files, downloaded once each:
  submissions.zip  -> every 8-K with Item 2.02 "Results of Operations" = the earnings release, with the exact
                      acceptance time (after 16:00 New York the first trading reaction is the next day).
  companyfacts.zip -> quarterly diluted (else basic) EPS from 10-Q/10-K XBRL, each with the date it was filed.
Ticker -> CIK from sec.gov company_tickers.json (current tickers only: delisted names are mostly missing, counted).
Output: out/earnings_8k.parquet (symbol, cik, filed, accepted_utc), out/eps_quarterly.parquet (cik, frame, end, eps,
filed, form), coverage printed as EARN_JSON.
"""
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import pandas as pd  # noqa: E402

EMAIL = os.environ.get("SEC_CONTACT_EMAIL", "").strip()
UA = {"User-Agent": f"TradingLab research {EMAIL}".strip(), "Accept-Encoding": "identity"}
COV = {}


def emit(k, v):
    COV[k] = v
    print("EARN_JSON " + json.dumps({k: v}), flush=True)


def download(url, path):
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            return os.path.getsize(path)
        except Exception as e:
            print("download retry", url.rsplit("/", 1)[-1], type(e).__name__, flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError("download failed " + url)


def main():
    if not EMAIL:
        raise SystemExit("SEC_CONTACT_EMAIL is not set")
    os.makedirs("out", exist_ok=True)
    tick = json.loads(urllib.request.urlopen(urllib.request.Request(
        "https://www.sec.gov/files/company_tickers.json", headers=UA), timeout=120).read())
    t2c = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in tick.values()}
    import ai_daily_edge as E
    d = E.load_daily()
    syms = sorted(set(d["symbol"]) - {"SPY"})
    last = d.groupby("symbol")["date"].max()
    del d
    mapped = {s: t2c[s.upper()] for s in syms if s.upper() in t2c}
    alive = set(last.index[last >= last.max() - pd.Timedelta(days=10)])
    emit("mapping", dict(symbols=len(syms), mapped=len(mapped), alive=len(alive & set(syms)),
                         alive_mapped=len(alive & set(mapped)), delisted_mapped=len(set(mapped) - alive)))
    ciks = {}
    for s, c in mapped.items():
        ciks.setdefault(c, []).append(s)

    # 1. 8-K item 2.02 filings
    t0 = time.time()
    size = download("https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip", "/tmp/sub.zip")
    print(f"submissions.zip {size / 1e9:.2f} GB {time.time() - t0:.0f}s", flush=True)
    rows = []
    with zipfile.ZipFile("/tmp/sub.zip") as z:
        names = set(z.namelist())
        for c, ss in ciks.items():
            base = f"CIK{c:010d}"
            files = [n for n in (f"{base}.json",) if n in names]
            if not files:
                continue
            js = json.loads(z.read(files[0]))
            blocks = [js.get("filings", {}).get("recent", {})]
            for extra in js.get("filings", {}).get("files", []):
                if extra.get("name") in names:
                    blocks.append(json.loads(z.read(extra["name"])))
            for b in blocks:
                for form, fd, acc, items in zip(b.get("form", []), b.get("filingDate", []),
                                                b.get("acceptanceDateTime", []), b.get("items", [])):
                    if form in ("8-K", "8-K/A") and "2.02" in str(items) and fd >= "2015-06-01":
                        for s in ss:
                            rows.append((s, c, fd, acc, form))
    ek = pd.DataFrame(rows, columns=["symbol", "cik", "filed", "accepted", "form"])
    ek["filed"] = pd.to_datetime(ek["filed"])
    ek["accepted_utc"] = pd.to_datetime(ek["accepted"], errors="coerce", utc=True)
    ek = ek.drop(columns="accepted").drop_duplicates(["symbol", "filed"])
    ek.to_parquet("out/earnings_8k.parquet", index=False)
    os.remove("/tmp/sub.zip")
    per_year = ek.groupby(ek["filed"].dt.year).agg(events=("symbol", "size"), symbols=("symbol", "nunique"))
    emit("earnings_8k", dict(events=int(len(ek)), symbols=int(ek["symbol"].nunique()),
                             per_year={str(k): [int(a), int(b)] for k, (a, b) in per_year.iterrows()}))

    # 2. quarterly EPS from XBRL
    t0 = time.time()
    size = download("https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip", "/tmp/cf.zip")
    print(f"companyfacts.zip {size / 1e9:.2f} GB {time.time() - t0:.0f}s", flush=True)
    rows = []
    qre = re.compile(r"^CY\d{4}Q[1-4]$")
    with zipfile.ZipFile("/tmp/cf.zip") as z:
        names = set(z.namelist())
        for c in ciks:
            n = f"CIK{c:010d}.json"
            if n not in names:
                continue
            g = json.loads(z.read(n)).get("facts", {}).get("us-gaap", {})
            for tag in ("EarningsPerShareDiluted", "EarningsPerShareBasic"):
                units = g.get(tag, {}).get("units", {})
                facts = units.get("USD/shares", [])
                got = [f for f in facts if qre.match(str(f.get("frame", ""))) and f.get("form") in ("10-Q", "10-K", "10-Q/A", "10-K/A")]
                if got:
                    for f in got:
                        rows.append((c, f["frame"], f.get("end"), float(f["val"]), f.get("filed"), f.get("form"), tag))
                    break
    eps = pd.DataFrame(rows, columns=["cik", "frame", "end", "eps", "filed", "form", "tag"])
    eps["filed"] = pd.to_datetime(eps["filed"])
    eps = eps.sort_values("filed").drop_duplicates(["cik", "frame"], keep="first")   # first report, not restatements
    eps.to_parquet("out/eps_quarterly.parquet", index=False)
    emit("eps_quarterly", dict(rows=int(len(eps)), ciks=int(eps["cik"].nunique()),
                               first=str(eps["frame"].min()), last=str(eps["frame"].max())))
    json.dump(COV, open("out/earnings_coverage.json", "w"), indent=1)
    print("EARN_DONE")


if __name__ == "__main__":
    main()
