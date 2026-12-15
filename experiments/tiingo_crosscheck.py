"""Item 30b (owner, 15.12): check Tiingo's daily bars against our Hugging Face minute archive on the overlap,
and write one merged daily file (survivors + delisted) with a flag on every day where the sources disagree.

Read-only research, run in experiment.yml. TIINGO_API_TOKEN is sent only in the request header, never printed.
Free-plan care: one Tiingo request every GAP seconds, stop at the first HTTP 429 and report how far it got.
Sample: SAMPLE_PER_GROUP symbols from each of the archive's lists (SP500, NAS100, MID_CAP, SMALL_CAP), every
k-th by name (no choice by result), plus the delisted sample of delisted_probe.py.
Per symbol, over the common days 2016-01-04..2026-10-23:
  - days in both / only in one
  - close agreement: share of days within 0.5%, median |diff|, days over 2%; against Tiingo's raw close and its
    split-adjusted close (to see which one the archive uses)
  - volume ratio archive / Tiingo (median)
  - split mismatch days: archive/Tiingo close ratio near an integer split factor
  - identity: the Tiingo listing's start date vs the archive's first day (a reused ticker shows a large gap)
Outputs: out/crosscheck_symbols.csv, out/merged_daily.csv.gz (date, symbol, o, h, l, c, v from Tiingo
split-adjusted, archive close, flag), and a printed summary. Nothing is stored in the repository.
"""
import csv
import gzip
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=False)
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delisted_probe import SAMPLE as DELISTED  # noqa: E402

HF = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
API = "https://api.tiingo.com/tiingo/daily/"
START, END = "2016-01-01", "2026-10-23"
GAP = int(os.environ.get("TIINGO_GAP", "80"))
SAMPLE_PER_GROUP = int(os.environ.get("PER_GROUP", "8"))
SPLITS = (2, 3, 4, 5, 8, 10, 15, 20)


def get(url, headers=None, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "trading-lab research", **(headers or {})})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 429) or k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
        time.sleep(5 * (k + 1))


def sample():
    syms = []
    for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{HF}groups/{g}.csv").decode())))
        h = [x.lower() for x in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        names = sorted({x[col].strip().upper() for x in r[1:] if x and x[col].strip()} - {"SPY", "QQQ"})
        step = max(1, len(names) // SAMPLE_PER_GROUP)
        syms += [s for s in names[::step][:SAMPLE_PER_GROUP] if s not in syms]
    return syms


def hf_daily(sym):
    """Regular-session (09:30-16:00 ET) daily bars from the archive's 1-minute file."""
    try:
        raw = get(f"{HF}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    except Exception:
        return None
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    t = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("America/New_York")
    m = t.dt.hour * 60 + t.dt.minute
    df = df[(m >= 570) & (m < 960)].assign(d=t[(m >= 570) & (m < 960)].dt.date)
    if df.empty:
        return None
    g = df.groupby("d")
    return pd.DataFrame(dict(o=g["open"].first(), h=g["high"].max(), l=g["low"].min(), c=g["close"].last(),
                             v=g["volume"].sum()))


def tiingo(sym, token):
    url = f"{API}{urllib.parse.quote(sym)}/prices?startDate={START}&endDate={END}"
    js = json.loads(get(url, {"Authorization": f"Token {token}"}))
    if not js:
        return None
    df = pd.DataFrame(js)
    df["d"] = pd.to_datetime(df["date"]).dt.date
    df = df.set_index("d").sort_index()
    # split-only adjustment: divide prices by the product of the split factors AFTER each day
    after = df["splitFactor"][::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    for k in ("open", "high", "low", "close"):
        df[k + "_s"] = df[k] / after
    df["volume_s"] = df["volume"] * after
    return df


def compare(sym, hf, ti):
    common = hf.index.intersection(ti.index)
    row = dict(symbol=sym, hf_days=len(hf) if hf is not None else 0, tiingo_days=len(ti), common=len(common),
               tiingo_first=str(ti.index[0]), hf_first=str(hf.index[0]) if hf is not None and len(hf) else "")
    if not len(common):
        return row, None
    a, t = hf.loc[common], ti.loc[common]
    best = None
    for name, col in (("raw", "close"), ("split_adj", "close_s")):
        d = (a["c"] / t[col] - 1).abs()
        cand = dict(basis=name, within_0_5pct=round(float((d <= 0.005).mean()), 4),
                    median_abs_pct=round(float(d.median() * 100), 4), days_over_2pct=int((d > 0.02).sum()))
        if best is None or cand["within_0_5pct"] > best["within_0_5pct"]:
            best, bcol = cand, col
    row.update(best)
    ratio = a["c"] / t[bcol]
    row["split_mismatch_days"] = int(sum(((ratio - s).abs() < 0.02 * s).sum() + ((1 / ratio - s).abs() < 0.02 * s).sum()
                                         for s in SPLITS))
    vb = "volume_s" if bcol == "close_s" else "volume"
    vr = (a["v"] / t[vb].where(t[vb] > 0)).dropna()
    row["volume_ratio_median"] = round(float(vr.median()), 3) if len(vr) else ""
    flag = ((a["c"] / t["close_s"] - 1).abs() <= 0.005).map({True: "agree", False: "disagree"})
    return row, flag


def main():
    if len(sys.argv) > 2:                    # minutes to wait first, so the free plan's hourly window clears
        time.sleep(60 * int(sys.argv[2]))
    token = os.environ.get("TIINGO_API_TOKEN", "").strip()
    if not token:
        print("no TIINGO_API_TOKEN")
        return
    os.makedirs("out", exist_ok=True)
    syms = sample()
    delisted = [s for s, _, _ in DELISTED]
    print(f"sample: {len(syms)} listed + {len(delisted)} delisted", flush=True)
    rows, stopped = [], ""
    start_at = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("START_AT", "")).strip().upper()
    todo = syms + delisted
    if start_at in todo:
        todo = todo[todo.index(start_at):]
        print(f"resuming at {start_at}: {len(todo)} left", flush=True)
    mf = gzip.open(f"out/merged_daily{'_from_' + start_at if start_at else ''}.csv.gz", "wt", newline="")
    w = csv.writer(mf)
    w.writerow(["date", "symbol", "o", "h", "l", "c", "v", "archive_c", "flag"])
    for i, sym in enumerate(todo):
        try:
            ti = tiingo(sym, token)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                stopped = f"stopped at {sym} ({i} done): Tiingo rate limit"
                print(stopped, flush=True)
                break
            rows.append(dict(symbol=sym, error=f"HTTP {e.code}"))
            time.sleep(GAP)
            continue
        time.sleep(GAP)
        if ti is None:
            rows.append(dict(symbol=sym, error="no tiingo data"))
            continue
        hf = hf_daily(sym)
        if hf is None:
            row, flag = dict(symbol=sym, tiingo_days=len(ti), tiingo_first=str(ti.index[0]), hf_days=0, common=0), None
        else:
            row, flag = compare(sym, hf, ti)
        row["delisted_sample"] = sym in delisted
        rows.append(row)
        for d, r in ti.iterrows():
            f = "tiingo_only"
            ac = ""
            if flag is not None and d in flag.index:
                f, ac = flag[d], round(float(hf.loc[d, "c"]), 4)
            w.writerow([d, sym, round(r["open_s"], 4), round(r["high_s"], 4), round(r["low_s"], 4),
                        round(r["close_s"], 4), int(r["volume_s"]), ac, f])
        print(json.dumps(row), flush=True)
    mf.close()
    keys = sorted({k for r in rows for k in r})
    with open("out/crosscheck_symbols.csv", "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=keys)
        cw.writeheader()
        cw.writerows(rows)
    ok = [r for r in rows if r.get("common")]
    if ok:
        tot = sum(r["common"] for r in ok)
        agree = sum(r["within_0_5pct"] * r["common"] for r in ok) / tot
        print(f"SUMMARY symbols compared {len(ok)}/{len(rows)}; common days {tot}; days within 0.5%: "
              f"{agree:.1%}; symbols with any day over 2%: {sum(1 for r in ok if r['days_over_2pct'])}; "
              f"symbols with split-mismatch days: {sum(1 for r in ok if r['split_mismatch_days'])}; "
              f"archive basis: {dict(pd.Series([r['basis'] for r in ok]).value_counts())}; "
              f"volume ratio median of medians: {pd.Series([r['volume_ratio_median'] for r in ok if r['volume_ratio_median'] != '']).median()}",
              flush=True)
    if stopped:
        print("SUMMARY", stopped, flush=True)


if __name__ == "__main__":
    main()
