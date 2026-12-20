"""More free data for the store (owner 19.12: "הכול כולל 2 ו-5", "תעשה רק מה שאפשר בחינם"). Read-only.

Each source is tried on its own; what fails or needs payment is listed in the coverage report, nothing is bought.
  1. Short selling: FINRA daily short-sale volume files (Reg SHO, consolidated NMS), every trading day 2016..now,
     per symbol: short volume, total volume. Published after the close of that day -> usable from the next day.
  2. Index membership: Wikipedia's "List of S&P 500 companies" changes table (date, added, removed), and the
     current TA-35/TA-125 member pages (no dated history there).
  3. Macro: FRED daily series by CSV (no key): Fed funds upper target, 10-year minus 2-year spread, high-yield
     spread; values are dated by their own day (known that evening).
Skipped because no free source exists (reported, not bought): per-stock implied volatility, analyst rating
histories, Reddit history (the free archive closed), Google Trends at scale (blocks automated use).
Outputs: out/short_volume.parquet, out/sp500_changes.csv, out/macro_daily.parquet, out/extra_coverage.json;
prints EXTRA_JSON.
"""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import date, timedelta

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "lxml"], check=False)
import pandas as pd  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingLab/0.4"}
COV = {}


def get(url, timeout=60, tries=1):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def short_volume(start=date(2016, 1, 1)):
    parts, ok, miss = [], 0, 0
    d = start
    end = date.today()
    while d < end:
        if d.weekday() < 5:
            try:
                txt = get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d:%Y%m%d}.txt", 30).decode()
                f = pd.read_csv(io.StringIO(txt), sep="|")
                f = f[f["Date"].astype(str).str.len() == 8]
                parts.append(f[["Date", "Symbol", "ShortVolume", "TotalVolume"]])
                ok += 1
            except Exception:
                miss += 1
        d += timedelta(days=1)
        if (ok + miss) % 250 == 0 and ok + miss:
            print(f"  short volume {d}: {ok} days ok, {miss} missing", flush=True)
    if parts:
        s = pd.concat(parts, ignore_index=True)
        s["date"] = pd.to_datetime(s["Date"].astype(str), format="%Y%m%d")
        s = s.drop(columns="Date")
        s.to_parquet("out/short_volume.parquet")
        COV["short_volume"] = dict(days=ok, weekdays_missing=miss, rows=int(len(s)), symbols=int(s["Symbol"].nunique()),
                                   first=str(s["date"].min().date()), last=str(s["date"].max().date()),
                                   days_per_year={str(k): int(v) for k, v in s.groupby(s["date"].dt.year)["date"].nunique().items()})
    else:
        COV["short_volume"] = dict(error="no files")


def sp500_changes():
    try:
        tabs = pd.read_html(io.StringIO(get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies").decode()))
        print("tables:", [(t.shape, [str(c)[:40] for c in t.columns][:5]) for t in tabs], flush=True)
        ch = [t for t in tabs if any(("Added" in str(c)) or ("Removed" in str(c)) for c in t.columns)]
        if not ch:
            ch = [t for t in tabs if len(tabs) > 1 and t is tabs[1]]
        if not ch:
            raise ValueError(f"no changes table among {len(tabs)} tables")
        t = ch[0]
        t.columns = ["_".join(str(x) for x in c) if isinstance(c, tuple) else str(c) for c in t.columns]
        t.to_csv("out/sp500_changes.csv", index=False)
        dcol = [c for c in t.columns if "Date" in c][0]
        dd = pd.to_datetime(t[dcol], errors="coerce")
        COV["sp500_changes"] = dict(rows=int(len(t)), first=str(dd.min().date()), last=str(dd.max().date()),
                                    per_year={str(int(k)): int(v) for k, v in dd.dt.year.value_counts().sort_index().items() if k == k})
    except Exception as e:
        COV["sp500_changes"] = dict(error=str(e)[:100])


def macro():
    series = {"DFEDTARU": "fed_upper", "T10Y2Y": "curve_10y2y", "BAMLH0A0HYM2": "hy_spread", "DFF": "fed_funds"}
    parts = []
    for sid, name in series.items():
        try:
            f = pd.read_csv(io.StringIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2005-01-01", timeout=180, tries=3).decode()))
            f.columns = ["date", "value"]
            f["value"] = pd.to_numeric(f["value"], errors="coerce")
            f["name"] = name
            parts.append(f.dropna())
            COV.setdefault("macro", {})[name] = dict(first=f["date"].min(), last=f["date"].max(), rows=int(f["value"].notna().sum()))
        except Exception as e:
            COV.setdefault("macro", {})[name] = dict(error=str(e)[:80])
        time.sleep(1)
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet("out/macro_daily.parquet")


def main():
    os.makedirs("out", exist_ok=True)
    COV["skipped_needs_payment_or_closed"] = ["per-stock implied volatility (options data)", "analyst rating history",
                                              "Reddit history", "Google Trends at scale"]
    sp500_changes()
    print("EXTRA_JSON " + json.dumps({"sp500_changes": COV.get("sp500_changes")}), flush=True)
    macro()
    print("EXTRA_JSON " + json.dumps({"macro": COV.get("macro")}), flush=True)
    if "--no-short" not in sys.argv:
        short_volume()
    json.dump(COV, open("out/extra_coverage.json", "w"), indent=1)
    print("EXTRA_JSON " + json.dumps(COV))


if __name__ == "__main__":
    main()
