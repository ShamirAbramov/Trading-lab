"""Item 30b: Tiingo vs Alpaca vs the Hugging Face minute archive, daily closes (owner added Alpaca keys 15.12).

Read-only research in experiment.yml. Keys and token only in request headers, never printed.
1. Alpaca keys work: daily bars for one symbol, one week (prints the bar count only).
2. Listed: the first LISTED_N symbols of the cross-check sample. Delisted: the delisted_probe sample
   (Tiingo also tries the Q ticker of a failed company). Pairwise share of common days whose closes are within
   0.5%: Tiingo raw vs Alpaca raw, Tiingo raw vs archive, Alpaca raw vs archive. Tiingo: one request every 80 s.
Writes out/three_source.csv and a printed summary.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tiingo_crosscheck as tc  # noqa: E402  (installs pandas/pyarrow in the job)
from delisted_probe import SAMPLE as DELISTED  # noqa: E402
from tradinglab.data.alpaca import AlpacaData, AlpacaError  # noqa: E402
import pandas as pd  # noqa: E402

LISTED_N = int(os.environ.get("LISTED_N", "10"))


def alpaca_daily(al, sym):
    """Raw (unadjusted) daily bars, SIP; None if none."""
    import urllib.parse
    out, token = [], None
    while True:
        p = dict(symbols=sym, timeframe="1Day", start="2016-01-01T00:00:00Z", end="2026-11-30T00:00:00Z",
                 limit=10000, adjustment="raw", feed="sip", sort="asc")
        if token:
            p["page_token"] = token
        js = al._call(p)
        out += (js.get("bars") or {}).get(sym) or []
        token = js.get("next_page_token")
        if not token:
            break
    if not out:
        return None
    df = pd.DataFrame(out)
    df["d"] = pd.to_datetime(df["t"]).dt.tz_convert("America/New_York").dt.date
    return df.set_index("d")["c"]


def agree(a, b):
    if a is None or b is None:
        return 0, ""
    common = a.index.intersection(b.index)
    if not len(common):
        return 0, ""
    d = (a.loc[common] / b.loc[common] - 1).abs()
    return len(common), round(float((d <= 0.005).mean()), 4)


def main():
    al = AlpacaData()
    if not al.available:
        print("Alpaca keys: missing")
        return
    try:
        js = al._call(dict(symbols="AAPL", timeframe="1Day", start="2026-11-02T00:00:00Z",
                           end="2026-11-09T00:00:00Z", limit=100, feed="sip"))
        print("Alpaca keys: work, AAPL bars that week:", len((js.get("bars") or {}).get("AAPL") or []), flush=True)
    except AlpacaError as e:
        print("Alpaca keys: refused,", e, flush=True)
        return
    token = os.environ.get("TIINGO_API_TOKEN", "").strip()
    tc.SAMPLE_PER_GROUP = 8
    listed = tc.sample()[:LISTED_N]
    rows = []
    names = [(s, False) for s in listed] + [(s, True) for s, _, _ in DELISTED]
    for sym, dl in names:
        r = dict(symbol=sym, delisted=dl)
        ti, used = None, ""
        for tk in [sym] + ([sym + "Q"] if dl else []):
            try:
                t = tc.tiingo(tk, token)
                if t is not None:
                    ti, used = t["close"], tk
                    break
            except Exception as e:
                r["tiingo_error"] = str(getattr(e, "code", type(e).__name__))
                if r["tiingo_error"] == "429":
                    print("Tiingo rate limit at", sym, flush=True)
                    names = []
            finally:
                time.sleep(tc.GAP)
        try:
            ap = alpaca_daily(al, sym)
        except AlpacaError as e:
            ap, r["alpaca_error"] = None, str(e)
        hf = tc.hf_daily(sym)
        hc = hf["c"] if hf is not None else None
        r.update(tiingo_ticker=used, tiingo_days=0 if ti is None else len(ti), alpaca_days=0 if ap is None else len(ap),
                 alpaca_first=str(ap.index[0]) if ap is not None else "", alpaca_last=str(ap.index[-1]) if ap is not None else "",
                 archive_days=0 if hc is None else len(hc))
        r["ti_al_days"], r["ti_al_agree"] = agree(ti, ap)
        r["ti_hf_days"], r["ti_hf_agree"] = agree(ti, hc)
        r["al_hf_days"], r["al_hf_agree"] = agree(ap, hc)
        rows.append(r)
        print(json.dumps(r), flush=True)
    os.makedirs("out", exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open("out/three_source.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for grp, sel in (("listed", False), ("delisted", True)):
        rs = [r for r in rows if r["delisted"] == sel]
        for pair in ("ti_al", "ti_hf", "al_hf"):
            n = sum(r[pair + "_days"] for r in rs)
            a = sum(r[pair + "_days"] * (r[pair + "_agree"] or 0) for r in rs) / n if n else 0
            print(f"SUMMARY {grp} {pair}: symbols {sum(1 for r in rs if r[pair + '_days'])}, days {n}, within 0.5% {a:.1%}")
        print(f"SUMMARY {grp}: alpaca has bars for {sum(1 for r in rs if r['alpaca_days'])}/{len(rs)}")


if __name__ == "__main__":
    main()
