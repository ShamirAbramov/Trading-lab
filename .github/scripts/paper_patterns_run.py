"""Weekly run of the two extra paper books (tradinglab/paper_patterns.py): harmonic patterns and the opening-15-minute
breakout. Paper only: reads Alpaca market data, writes lab/ai_paper/harmonic.* and lab/ai_paper/opening15.*.
Each finished trading day since the last run is replayed in order with data up to that day only.
"""
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy"], check=False)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tradinglab import ai_paper as AP  # noqa: E402
from tradinglab import paper_patterns as PP  # noqa: E402
from tradinglab.data.alpaca import AlpacaData  # noqa: E402
import ai_paper_run as R  # noqa: E402

NY = ZoneInfo("America/New_York")
HB = os.path.join(ROOT, AP.BOOK_DIR, "harmonic.json")
OB = os.path.join(ROOT, AP.BOOK_DIR, "opening15.json")


def ohlc(al, syms, start, end):
    """{symbol: [(day, open, close, volume)]} split-adjusted daily bars."""
    cap = (datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_ts = min(f"{end}T23:59:59Z", cap)
    out = {}

    def one(batch):
        token = None
        while True:
            p = dict(symbols=",".join(batch), timeframe="1Day", start=f"{start}T00:00:00Z", end=end_ts, limit=10000,
                     adjustment="split", feed="sip", sort="asc")
            if token:
                p["page_token"] = token
            js = al._call(p)
            for s, bs in (js.get("bars") or {}).items():
                out.setdefault(s, []).extend((b["t"][:10], float(b["o"]), float(b["c"]), float(b["v"])) for b in bs)
            token = js.get("next_page_token")
            if not token:
                return

    def safe(batch):
        try:
            one(batch)
        except Exception as e:
            if "HTTP 4" not in str(e) or len(batch) == 1:
                if len(batch) > 1:
                    raise
                return
            h = len(batch) // 2
            safe(batch[:h])
            safe(batch[h:])

    for i in range(0, len(syms), 100):
        safe(syms[i:i + 100])
    return out


def harmonic_scan(al, book, window):
    syms = R.universe(window[-1])
    start = (date.fromisoformat(window[-1]) - timedelta(days=420)).isoformat()
    sp = R.bars(al, syms, start, window[-1], "split")
    rw = R.bars(al, syms, start, window[-1], "raw")
    found = 0
    for s, bs in sp.items():
        raw = {d: c for d, c, _ in rw.get(s, [])}
        rows = [(d, c, raw[d], v) for d, c, v in bs if d in raw]
        if len(rows) < 60:
            continue
        days = [r[0] for r in rows]
        closes = [r[1] for r in rows]
        liq = PP.liquid_flags([r[2] for r in rows], [r[3] for r in rows])
        for t, name, stop, tgt in PP.harmonic_signals(closes, liq):
            if days[t] in window:
                c = next((c for c in book["cohorts"] if c["signal_day"] == days[t]), None)
                if c is None:
                    c = {"signal_day": days[t], "trades": []}
                    book["cohorts"].append(c)
                    book["cohorts"].sort(key=lambda x: x["signal_day"])
                if not any(x["symbol"] == s and x["pattern"] == name for x in c["trades"]):
                    c["trades"].append(dict(symbol=s, pattern=name, status="pending", signal_px=closes[t],
                                            stop_ratio=round(stop / closes[t], 6), target_ratio=round(tgt / closes[t], 6)))
                    found += 1
    print(f"HARMONIC new signals {found} in {window[0]}..{window[-1]} ({len(sp)} symbols with bars)", flush=True)


def harmonic_update(al, book, spy_days, today):
    """Fill entries and exits of every harmonic trade not closed yet."""
    todo = [(c, t) for c in book["cohorts"] for t in c["trades"] if t["status"] != "closed"]
    if not todo:
        return
    first = min(c["signal_day"] for c, _ in todo)
    b = R.bars(al, sorted({t["symbol"] for _, t in todo}), first, today.isoformat(), "split")
    spy_px = dict(spy_days)
    days_all = [d for d, _ in spy_days]
    for c, t in todo:
        ser = [(d, p) for d, p, _ in b.get(t["symbol"], []) if d >= c["signal_day"]]
        after = [d for d in days_all if d > c["signal_day"]]
        if not ser or ser[0][0] != c["signal_day"] or not after:
            if len(after) > AP.STALE_DAYS:
                t.update(status="closed", reason="no_bars")
            continue
        sig_px = ser[0][1]
        stop, tgt = sig_px * t["stop_ratio"], sig_px * t["target_ratio"]
        nxt = [x for x in ser[1:]]
        if t["status"] == "pending":
            if not nxt or nxt[0][0] != after[0]:
                if nxt or len(after) > AP.STALE_DAYS:
                    t.update(status="closed", reason="no_entry_bar")
                continue
            e = nxt[0][1]
            if e <= stop or e >= tgt:
                t.update(status="closed", reason="past_level_at_entry", entry_day=nxt[0][0])
                continue
            t.update(status="open", entry_day=nxt[0][0], entry_px=e, spy_entry=spy_px.get(nxt[0][0]))
        e = t["entry_px"]
        later = [x for x in ser if x[0] > t["entry_day"]]
        ex_day, ex_px, why = PP.run_harmonic_trade(e, stop, tgt, later)
        if ex_day is None:
            if later:
                t.update(last_day=later[-1][0], last_px=later[-1][1], ret_open=round(later[-1][1] / e - 1 - 2 * PP.COST, 5))
            continue
        spy_exit = spy_px.get(ex_day)
        t.update(status="closed", exit_day=ex_day, exit_px=ex_px, reason=why, ret=round(ex_px / e - 1 - 2 * PP.COST, 5),
                 spy_ret=round(spy_exit / t["spy_entry"] - 1, 5) if spy_exit and t.get("spy_entry") else None)
        t.pop("ret_open", None)


def opening15(al, book, window):
    syms = R.universe(window[-1])
    start = (date.fromisoformat(window[0]) - timedelta(days=45)).isoformat()
    daily = ohlc(al, syms, start, window[-1])
    for day in window:
        cands = PP.gap_candidates(daily, day)
        trades = []
        if cands:
            y, m, d = map(int, day.split("-"))
            s0, e0 = datetime(y, m, d, 13, 0, tzinfo=timezone.utc), datetime(y, m, d, 21, 5, tzinfo=timezone.utc)
            got = al.bars([c[0] for c in cands], "5Min", s0, e0)
            dopen = {s: next((r[1] for r in daily[s] if r[0] == day), None) for s, _, _ in cands}
            for s, g, normal5 in cands:
                bl = []
                for b in got.get(s, []):
                    et = b.time.astimezone(NY)
                    mins = et.hour * 60 + et.minute - 570
                    if 0 <= mins <= 385:
                        bl.append((mins, b.open, b.high, b.low, b.close, b.volume))
                if not bl or not dopen.get(s) or abs(bl[0][1] / dopen[s] - 1) > 0.03:
                    continue
                tr = PP.opening15_trade(bl, normal5)
                if tr:
                    trades.append(dict(symbol=s, gap=round(g, 4), status="closed", entry_day=day, exit_day=day, **tr))
        book["cohorts"].append({"signal_day": day, "candidates": len(cands), "trades": trades})
        print(f"OPENING15 {day}: {len(cands)} gap-ups, {len(trades)} trades", flush=True)


def main():
    al = AlpacaData()
    if not al.available:
        raise SystemExit("Alpaca market-data keys missing")
    today = date.today()
    spy = [(d, c) for d, c, _ in R.bars(al, ["SPY"], (today - timedelta(days=60)).isoformat(), today.isoformat(), "split")["SPY"]]
    done = [d for d, _ in spy if PP.START.isoformat() <= d < today.isoformat()]
    for path, kind in ((HB, "harmonic"), (OB, "opening15")):
        book = AP.load_book(path) if os.path.exists(path) else PP.empty_book(kind)
        window = [d for d in done if book["scanned_through"] is None or d > book["scanned_through"]]
        try:
            if kind == "harmonic":
                if window:
                    harmonic_scan(al, book, window)
                harmonic_update(al, book, spy, today)
            elif window:
                opening15(al, book, window)
            if window:
                book["scanned_through"] = window[-1]
            book.pop("last_error", None)
        except Exception as e:                                   # keep the other books; show the failure
            book["last_error"] = f"{today}: {type(e).__name__}: {str(e)[:200]}"
            print(f"{kind.upper()}_FAILED {book['last_error']}", flush=True)
        book["updated"] = today.isoformat()
        book["summary"] = AP.summary(book)
        AP.save_book(book, path)
        title = {"harmonic": "# ספר נייר: תבניות הרמוניות (רק רישום, בלי כסף)",
                 "opening15": "# ספר נייר: פריצת 15 הדקות הראשונות (רק רישום, בלי כסף)"}[kind]
        rules = {"harmonic": "Bat, Gartley, Butterfly, Crab, Cypher על סגירות יומיות. כניסה בסגירה שאחרי האיתות, יציאה בעצירה, "
                             "ביעד או אחרי 40 ימי מסחר. עמלה 0.10% לכל צד. מעקב מ-21.12.2026 עד 21.03.2027.",
                 "opening15": "מניות שפתחו בפער של 4% ומעלה: קנייה בפריצת השיא של 15 הדקות הראשונות (9:45 עד 11:00), "
                              "עצירה בשפל של 15 הדקות, יציאה בסגירה. עמלה 0.10% לכל צד. מעקב מ-21.12.2026 עד 21.03.2027."}[kind]
        open(path.replace(".json", ".md"), "w").write(AP.report_md(book, title, rules))
        print(f"{kind.upper()}_SUMMARY " + json.dumps(book["summary"]), flush=True)


if __name__ == "__main__":
    main()
