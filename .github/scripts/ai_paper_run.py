"""Weekly run of the AI paper book (tradinglab/ai_paper.py). Paper only: reads market data, writes lab/ai_paper/.

1. If the last completed trading week is an anchor week (every 28 days from Friday 2026-12-18) and its signal is not
   in the book yet: build the point-in-time universe and features exactly as experiments/ai_daily_edge.py --top 500
   (US common stocks from Tiingo's public list, Alpaca SIP daily bars, raw close >= $5, 20-day median dollar volume
   >= $20M, the 500 most traded, cross-sectional percentiles), score them with the frozen model and log the top 20.
2. For every pick not closed yet: fetch its daily closes and SPY's, fill the entry (next day's close) and apply the
   frozen exits on each close. Running weekly gives the same result as running daily (decisions use closes only).
"""
import json
import os
import subprocess
import sys
from datetime import date, timedelta

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from tradinglab import ai_paper as AP  # noqa: E402
from tradinglab.data.alpaca import AlpacaData  # noqa: E402

BOOK = os.path.join(ROOT, AP.BOOK_DIR, "book.json")
REPORT = os.path.join(ROOT, AP.BOOK_DIR, "report.md")
LOSERS = os.path.join(ROOT, AP.BOOK_DIR, "losers.json")
LOSERS_REPORT = os.path.join(ROOT, AP.BOOK_DIR, "losers.md")
LIST_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
US = {"NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS", "NYSE AMERICAN"}


def _day(t: str):
    """The New York trading day of an Alpaca bar stamp (daily bars are stamped at New York midnight, e.g.
    2026-03-12T04:00:00Z), or None for a stamp that can't be placed (a time with no zone, unreadable): such a bar
    is skipped, never cut to its first ten characters (Codex 20.12)."""
    d = AP._ny_day(t)
    return d.isoformat() if d else None


def bars(al, syms, start, end, adjustment):
    """{symbol: [(day, close, volume)]} from Alpaca SIP daily bars; batches that Alpaca refuses are split in halves."""
    from datetime import datetime, timezone
    out = {}
    # the free SIP plan refuses the last 15 minutes: never ask past 30 minutes ago
    cap = (datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_ts = min(f"{end}T23:59:59Z", cap)

    def one(batch):
        token = None
        while True:
            p = dict(symbols=",".join(batch), timeframe="1Day", start=f"{start}T00:00:00Z", end=end_ts,
                     limit=10000, adjustment=adjustment, feed="sip", sort="asc")
            if token:
                p["page_token"] = token
            js = al._call(p)
            for s, bs in (js.get("bars") or {}).items():
                out.setdefault(s, []).extend((_day(b["t"]), float(b["c"]), float(b["v"])) for b in bs if _day(b["t"]))
            token = js.get("next_page_token")
            if not token:
                return

    def safe(batch):
        try:
            one(batch)
        except Exception as e:
            if "HTTP 4" not in str(e) or len(batch) == 1:
                if len(batch) > 1 or batch[0] == "SPY":
                    raise
                print(f"  skipped {batch[0]}: {str(e)[:80]}", flush=True)
                return
            h = len(batch) // 2
            safe(batch[:h])
            safe(batch[h:])

    for i in range(0, len(syms), 100):
        safe(syms[i:i + 100])
    return out


def universe(signal_day: str):
    import csv
    import io
    import urllib.request
    import zipfile
    req = urllib.request.Request(LIST_URL, headers={"User-Agent": "trading-lab research"})
    with urllib.request.urlopen(req, timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    with z.open(z.namelist()[0]) as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, "utf-8")))
    cut = (date.fromisoformat(signal_day) - timedelta(days=10)).isoformat()
    return sorted({r["ticker"].upper().replace("-", ".") for r in rows
                   if (r.get("assetType") or "").lower() == "stock" and r.get("exchange") in US
                   and (r.get("endDate") or "") >= cut and r.get("ticker")
                   and r["ticker"].replace(".", "").replace("-", "").isalnum()})


def pick(al, signal_day: str, model: AP.TreeModel):
    import ai_daily_edge as E                               # the tested feature code, so live = tested
    E.TOP = 500
    syms = universe(signal_day)
    start = (date.fromisoformat(signal_day) - timedelta(days=420)).isoformat()
    sp = bars(al, syms, start, signal_day, "split")
    rw = bars(al, syms, start, signal_day, "raw")
    rows = []
    for s, bs in sp.items():
        raw = {d: c for d, c, _ in rw.get(s, [])}
        rows += [dict(date=d, symbol=s, close_split=c, close_raw=raw.get(d), volume=v) for d, c, v in bs]
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d["date"])
    d = d.drop_duplicates(["date", "symbol"], keep="last")
    C = d.pivot(index="date", columns="symbol", values="close_split").sort_index()
    R = d.pivot(index="date", columns="symbol", values="close_raw").reindex_like(C)
    V = d.pivot(index="date", columns="symbol", values="volume").reindex_like(C)
    t = pd.Timestamp(signal_day)
    if C.index[-1] != t:
        raise SystemExit(f"no bars on the signal day {signal_day} (last {C.index[-1].date()})")
    f, elig = E.features(C, R, V)
    P = E.panel(f, elig, [t])
    X = P[model.features].values
    P["score"] = [model.proba(list(x)) for x in X]
    top = P.nlargest(AP.TOP_N, "score")
    print(f"universe {len(syms)} listed, {len(C.columns)} with bars, {len(P)} scored on {signal_day}", flush=True)
    return [(r.symbol, float(r.score)) for r in top.itertuples()], dict(listed=len(syms), with_bars=len(C.columns),
                                                                         scored=len(P))


def main():
    al = AlpacaData()
    if not al.available:
        raise SystemExit("Alpaca market-data keys missing")
    model = AP.TreeModel.load()
    book = AP.load_book(BOOK)
    today = date.today()
    spy = [(d, c) for d, c, _ in bars(al, ["SPY"], (today - timedelta(days=420)).isoformat(), today.isoformat(), "split")["SPY"]]
    last = spy[-1][0]
    wk = AP.anchor_week_of(date.fromisoformat(last))
    week_done = date.fromisoformat(last).weekday() == 4 or today > date.fromisoformat(last) + timedelta(days=2)
    if wk and week_done:
        sig = max(d for d, _ in spy if date.fromisoformat(d).isocalendar()[:2] == wk.isocalendar()[:2])
        if not any(c["signal_day"] == sig for c in book["cohorts"]):
            picks, info = pick(al, sig, model)
            AP.add_cohort(book, sig, picks, model.meta)
            book["cohorts"][-1]["universe"] = info
            print("NEW_COHORT " + json.dumps(dict(signal_day=sig, picks=[p[0] for p in picks])), flush=True)
    # second paper strategy (owner 19.12): every week the 20 worst 5-day returns, out after 5 closes
    lb = AP.load_book(LOSERS) if os.path.exists(LOSERS) else AP.empty_losers_book()
    last_week = date.fromisoformat(last).isocalendar()[:2]
    if week_done:
        sig = max(d for d, _ in spy if date.fromisoformat(d).isocalendar()[:2] == last_week)
        if not any(c["signal_day"] == sig for c in lb["cohorts"]):
            syms = universe(sig)
            start = (date.fromisoformat(sig) - timedelta(days=45)).isoformat()
            sp = bars(al, syms, start, sig, "split")
            rw = bars(al, syms, start, sig, "raw")
            closes = {}
            for s_, bs in sp.items():
                raw = {d: c for d, c, _ in rw.get(s_, [])}
                closes[s_] = [(d, c, raw[d], v) for d, c, v in bs if d in raw]
            picks = AP.pick_losers(closes, sig)
            AP.add_cohort(lb, sig, picks)
            print("NEW_LOSERS " + json.dumps(dict(signal_day=sig, picks=picks)), flush=True)
    lopen = sorted({t["symbol"] for c in lb["cohorts"] for t in c["trades"] if t["status"] != "closed"})
    if lopen:
        first = min(c["signal_day"] for c in lb["cohorts"] if any(t["status"] != "closed" for t in c["trades"]))
        b = bars(al, lopen, first, today.isoformat(), "split")
        AP.update_fixed(lb, {s_: [(d, c) for d, c, _ in v] for s_, v in b.items()}, [x for x in spy if x[0] >= first])
    lb["updated"] = today.isoformat()
    lb["summary"] = AP.summary(lb)
    AP.save_book(lb, LOSERS)
    open(LOSERS_REPORT, "w").write(AP.report_md(
        lb, "# ספר נייר: 20 המפסידות של השבוע (רק רישום, בלי כסף)",
        "כל שבוע: 20 המניות שירדו הכי הרבה ב-5 ימים (מחיר $5 ומעלה, מחזור $20M ומעלה ביום). כניסה בסגירה הבאה, "
        "יציאה אחרי 5 ימי מסחר. עמלה 0.10% לכל צד. מול S&P באותם ימים."))
    print("LOSERS_SUMMARY " + json.dumps(lb["summary"]))
    open_syms = sorted({t["symbol"] for c in book["cohorts"] for t in c["trades"] if t["status"] != "closed"})
    if open_syms:
        first = min(c["signal_day"] for c in book["cohorts"] if any(t["status"] != "closed" for t in c["trades"]))
        b = bars(al, open_syms, first, today.isoformat(), "split")
        AP.update(book, {s: [(d, c) for d, c, _ in v] for s, v in b.items()}, [x for x in spy if x[0] >= first])
    book["updated"] = today.isoformat()
    book["summary"] = AP.summary(book)
    AP.save_book(book, BOOK)
    open(REPORT, "w").write(AP.report_md(book))
    print("BOOK_SUMMARY " + json.dumps(book["summary"]))


if __name__ == "__main__":
    main()
