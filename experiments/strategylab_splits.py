"""Item 31 of the 41-item list: are stock splits handled correctly in the research data?

The strategy lab's loader (tradinglab/strategylab/data.py: back_adjust) detects an n:1 split as a clean overnight
drop (previous close / next open within 6% of 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50) and divides earlier
prices by n. It has NO handling for REVERSE splits (1:n, price jumps n-fold overnight), common in small caps.

Checks (PRE-REGISTERED 15.12.2026 ~02:55 UTC):
1. Known forward splits (public record, listed below): is each detected on the right day with the right ratio?
2. Every detection in the universe: does volume confirm it (median volume over the 10 sessions after / before
   >= 0.4 x ratio)? A detection without a volume jump may be a real crash mistaken for a split.
3. Unhandled jumps: overnight close->open ratios within 6% of 1/2, 1/3, ..., 1/50 (reverse-split shaped), and
   overnight moves above +80% or below -45% that were not treated as splits. Listed per stock with dates.
4. Effect: for each unhandled reverse-split-shaped jump, would the 5-day swing tests have entered across it?
   (counted as a share of all stock-days, to size the possible distortion of earlier results).
Prints 'SP {json}'."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

if not os.environ.get("SP_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import data as sdata  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2015-01-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
KNOWN = {  # symbol: [(first day trading split-adjusted, ratio)]
    "AAPL": [("2020-08-31", 4)], "TSLA": [("2020-08-31", 5), ("2022-08-25", 3)],
    "NVDA": [("2021-07-20", 4), ("2024-06-10", 10)], "AMZN": [("2022-06-06", 20)],
    "GOOGL": [("2022-07-18", 20)], "GOOG": [("2022-07-18", 20)], "DXCM": [("2022-06-13", 4)],
    "WMT": [("2024-02-26", 3)], "CMG": [("2024-06-26", 50)], "AVGO": [("2024-07-15", 10)],
    "LRCX": [("2024-10-03", 10)], "SMCI": [("2024-10-01", 10)], "CTAS": [("2024-09-12", 4)],
}
REV = (2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50)
T0 = time.time()


def out(tag, obj):
    print("SP " + json.dumps({"tag": tag, "data": obj}, default=str), flush=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def load(sym, adjust=True):
    raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = sdata.research_timestamps(df["ts"])
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if len(df) < 5000:
        return None
    return sdata.from_dataframe(sym, df)


def worker(sym):
    try:
        sd = load(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if sd is None:
        return dict(sym=sym, err="no data")
    ok = sd.quality >= 0.3
    d = sd.dates[ok]
    o, c = sd.O[ok, 0], sd.C[ok, -1]
    v = np.nansum(sd.V[ok], 1)
    res = dict(sym=sym, days=int(len(d)), detected=[], unconfirmed=[], reverse_like=[], big_moves=[],
               rev_adjusted=list(getattr(sd, "reverse_splits", [])), rejected=list(getattr(sd, "split_rejected", [])))
    if sym in KNOWN:                                   # raw prices around each known split: is the source adjusted?
        res["known_raw"] = []
        for day, k in KNOWN[sym]:
            i = int(np.searchsorted(d, np.datetime64(day)))
            if 0 < i < len(d):
                f = 1.0
                for dd, kk in sd.splits:
                    if np.datetime64(dd) > d[i - 1]:
                        f *= kk
                res["known_raw"].append(dict(day=day, ratio=k, prev_close_adjusted=round(float(c[i - 1]), 2),
                                             open=round(float(o[i]), 2), vol_ratio=round(float(np.median(v[i:i + 10]) /
                                                                                       np.median(v[max(0, i - 10):i])), 2)))
    # 1-2: detections (back_adjust already applied: volume before the split was multiplied, so compare raw shares
    # via the adjustment: after adjustment, a real split leaves volume continuous; a false one makes it jump k-fold)
    for day, k in sd.splits:
        i = int(np.searchsorted(d, np.datetime64(day)))
        if i <= 0 or i >= len(d):
            continue
        before, after = np.median(v[max(0, i - 10):i]), np.median(v[i:i + 10])
        ratio_adj = float(after / before) if before > 0 else None
        res["detected"].append((day, int(k), round(ratio_adj, 2) if ratio_adj else None))
        if ratio_adj is not None and ratio_adj < 0.4:          # adjusted volume collapses -> the jump was not a split
            res["unconfirmed"].append((day, int(k), round(ratio_adj, 2)))
    # 3: overnight jumps left in the adjusted series
    for i in range(1, len(d)):
        if not (np.isfinite(c[i - 1]) and np.isfinite(o[i]) and c[i - 1] > 0 and o[i] > 0):
            continue
        r = o[i] / c[i - 1]
        for k in REV:
            if abs(r / k - 1) < 0.06:
                res["reverse_like"].append((str(d[i]), k))
                break
        else:
            if r > 1.8 or r < 0.55:
                res["big_moves"].append((str(d[i]), round(float(r), 3)))
    return res


def universe():
    import csv
    rows = []
    for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g}.csv").decode())))
        h = [x.lower() for x in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    return sorted(set(rows) | set(KNOWN))


def main():
    syms = universe()
    out("start", dict(universe=len(syms), known=KNOWN))
    allr = []
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(worker, syms, chunksize=4):
            allr.append(r)
    ok = [r for r in allr if not r.get("err")]
    # 1: known splits
    known = {}
    for s, lst in KNOWN.items():
        r = next((x for x in ok if x["sym"] == s), None)
        det = {(a, k) for a, k, _ in (r or {}).get("detected", [])}
        known[s] = [dict(day=day, ratio=k, found=(day, k) in det,
                         found_other=[x for x in det if x[1] == k and x != (day, k)]) for day, k in lst]
    out("known_raw_prices", {r["sym"]: r.get("known_raw") for r in ok if r.get("known_raw")})
    out("new_adjuster", dict(reverse_adjusted=sum(len(r["rev_adjusted"]) for r in ok),
                             rejected_fwd=sum(1 for r in ok for x in r["rejected"] if x[2] == "fwd"),
                             rejected_rev=sum(1 for r in ok for x in r["rejected"] if x[2] == "rev"),
                             stocks_touched=sum(1 for r in ok if r["rev_adjusted"] or r["rejected"]),
                             sample={r["sym"]: dict(rev=r["rev_adjusted"], rej=r["rejected"]) for r in ok
                                     if r["rev_adjusted"] or r["rejected"]}))
    out("known_splits", dict(results=known, all_found=all(x["found"] for v in known.values() for x in v)))
    n_det = sum(len(r["detected"]) for r in ok)
    unconf = {r["sym"]: r["unconfirmed"] for r in ok if r["unconfirmed"]}
    rev = {r["sym"]: r["reverse_like"] for r in ok if r["reverse_like"]}
    big = {r["sym"]: r["big_moves"] for r in ok if r["big_moves"]}
    days = sum(r["days"] for r in ok)
    out("summary", dict(stocks=len(ok), errors=len(allr) - len(ok), stock_days=days, detected_splits=n_det,
                        unconfirmed_by_volume=sum(map(len, unconf.values())),
                        reverse_split_shaped=sum(map(len, rev.values())), stocks_with_reverse_shape=len(rev),
                        other_big_overnight=sum(map(len, big.values())),
                        affected_share_of_stock_days_pct=round(100 * 6 * sum(map(len, rev.values())) / max(days, 1), 4),
                        minutes=round((time.time() - T0) / 60, 1)))
    out("unconfirmed", unconf)
    out("reverse_like", rev)
    out("big_moves_sample", dict(list(big.items())[:80]))
    out("done", {})


if __name__ == "__main__":
    main()
