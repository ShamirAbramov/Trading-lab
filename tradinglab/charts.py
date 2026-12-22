"""Chart data for the app (owner 22.12: "אני רוצה שהרובוט יציג גרפים במערכת ויסמן לי ממש נר איפה להכנס ואיפה היעד";
"גרפים עד שנה אחורה ... לכל מניה שתוצג"; "נרות של דקה", "של 5, 15, שעה, יום ושבוע"; "מקצועי ומדויק").

One file per symbol in lab/market/charts/<KEY>.json, published to data/charts/:
  m1  1-minute candles, last 5 sessions (Yahoo keeps 1-minute bars for 7 days only)
  m5  5-minute candles, last month             (the app builds 15 minutes from these)
  h1  1-hour candles, last year
  d1  daily candles, last year                 (the app builds weeks from these)
  marks   the robot's real entries and exits on the candle where they happened (time, price, text)
  levels  entry / target / stop lines of an open or planned trade
Each row is [unix seconds UTC, open, high, low, close, volume]; intraday rows are the bar's START time. Bars before
the regular open are dropped (Tel Aviv's 09:55 pre-open quote has no trades; New York pre-market is not shown), so a
candle in the app is a real traded candle of the exchange's own session.
Sources: Yahoo (New York, Tel Aviv: KEY like "ESLT.TA"), Coinbase public candles (crypto: KEY like "BTC-USD").
Read-only: no keys, no orders. The slow series (h1, d1) are re-read at most every 6 hours, m5 every 15 minutes."""
import json
import os
import time as _time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

UTC = timezone.utc
ET, IL = ZoneInfo("America/New_York"), ZoneInfo("Asia/Jerusalem")
REFRESH = dict(m1=0, m5=15 * 60, h1=6 * 3600, d1=6 * 3600)
MAX_SYMBOLS = 40


def _dir(home):
    d = os.path.join(home, "market", "charts")
    os.makedirs(d, exist_ok=True)
    return d


def _row(t: datetime, o, h, l, c, v) -> list:
    r = lambda x: round(float(x), 6 if float(x) < 1 else 4)
    return [int(t.timestamp()), r(o), r(h), r(l), r(c), int(v or 0)]


def regular_only(bars, market: str):
    """Drop bars that start before the exchange's regular open (and New York bars after its close)."""
    out = []
    for b in bars:
        if market == "ta":
            loc = b.time.astimezone(IL)
            if loc.weekday() > 4 or loc.hour < 10:
                continue
        elif market == "us":
            loc = b.time.astimezone(ET)
            if (loc.hour, loc.minute) < (9, 30) or loc.hour >= 16:
                continue
        out.append(b)
    return out


def yahoo(yp, sym: str, interval: str, rng: str, market: str) -> List[list]:
    js = yp._get(f"{yp.BASE}{sym.upper()}?range={rng}&interval={interval}&includePrePost=false", ttl=30)
    s = yp.parse(sym, js, "1d" if interval == "1d" else interval)
    bars = s.bars if interval == "1d" else regular_only(s.bars, market)
    meta = (((js or {}).get("chart") or {}).get("result") or [{}])[0].get("meta") or {}
    if meta.get("currency") == "ILA":                    # Tel Aviv quotes in agorot: the app shows shekels, like the robot
        from dataclasses import replace
        bars = [replace(b, open=b.open / 100, high=b.high / 100, low=b.low / 100, close=b.close / 100) for b in bars]
    if interval == "1d":                                  # daily stamps are dates: keep them as 00:00 UTC of that date
        return [[int(datetime(b.time.year, b.time.month, b.time.day, tzinfo=UTC).timestamp()),
                 *_row(b.time, b.open, b.high, b.low, b.close, b.volume)[1:]] for b in bars]
    return [_row(b.time, b.open, b.high, b.low, b.close, b.volume) for b in bars]


def coinbase(product: str, gran: int, start: datetime, end: datetime, get=None) -> List[list]:
    """Coinbase Exchange public candles, 300 a request, oldest first. Row: [start, low, high, open, close, volume]."""
    get = get or (lambda u: json.loads(urllib.request.urlopen(urllib.request.Request(
        u, headers={"User-Agent": "trading-lab-charts"}), timeout=20).read()))
    out, t = {}, start
    while t < end:
        t2 = min(end, t + timedelta(seconds=gran * 300))
        rows = get(f"https://api.exchange.coinbase.com/products/{product}/candles?granularity={gran}"
                   f"&start={t.isoformat()}&end={t2.isoformat()}")
        for r in rows or []:
            out[int(r[0])] = [int(r[0]), r[3], r[2], r[1], r[4], r[5]]
        t = t2
        _time.sleep(0.12)
    return [[k, *(round(float(x), 6 if float(x) < 1 else 4) for x in v[1:5]), int(float(v[5]))]
            for k, v in sorted(out.items())]


def build(key: str, market: str, prev: Optional[dict], now: datetime, yp=None, cb_get=None) -> dict:
    """Fetch what is due; keep the rest from the previous file (so a failed read never empties a chart)."""
    doc = dict(prev or {})
    doc.update(key=key, market=market, tz={"us": "America/New_York", "ta": "Asia/Jerusalem"}.get(market, "UTC"))
    got = doc.setdefault("got", {})
    for part in ("m1", "m5", "h1", "d1"):
        if doc.get(part) and now.timestamp() - got.get(part, 0) < REFRESH[part]:
            continue
        try:
            if market == "crypto":
                gran, span = dict(m1=(60, 1), m5=(300, 5), h1=(3600, 60), d1=(86400, 365))[part]
                rows = coinbase(key, gran, now - timedelta(days=span), now, cb_get)
            else:
                iv, rng = dict(m1=("1m", "5d"), m5=("5m", "1mo"), h1=("60m", "1y"), d1=("1d", "1y"))[part]
                rows = yahoo(yp, key, iv, rng, market)
        except Exception as e:                            # keep the old candles; say what failed
            doc.setdefault("errors", {})[part] = str(e)[:120]
            continue
        if rows:
            doc[part], got[part] = rows, int(now.timestamp())
            (doc.get("errors") or {}).pop(part, None)
    doc["updated"] = now.isoformat()
    return doc


def _iso(s):
    try:
        t = datetime.fromisoformat(str(s))
        return t if t.tzinfo else t.replace(tzinfo=UTC)
    except Exception:
        return None


def targets(home: str, now: datetime) -> Dict[str, dict]:
    """Which symbols get a chart, with the robot's marks and lines: open positions and recent trades of the robot
    (New York + Tel Aviv), today's Tel Aviv plan, the day/swing signals on show, and the crypto paper books."""
    rd = lambda *p: _read(os.path.join(home, *p))
    out: Dict[str, dict] = {}

    def add(key, market, **kw):
        d = out.setdefault(key, dict(market=market, marks=[], levels=[]))
        d["marks"] += kw.get("marks", [])
        d["levels"] += kw.get("levels", [])

    rb = rd("robot.json") or {}
    since = now - timedelta(days=7)
    for t in rb.get("trades") or []:
        ta = t.get("market") == "תל אביב"
        o, c = _iso(t.get("opened")), _iso(t.get("closed"))
        if not o or o < since:
            continue
        key = f"{t['symbol']}.TA" if ta else t["symbol"]
        if ta and t.get("day"):          # Tel Aviv trades are booked in the evening: the entry is the 10:00 open, and an
            d0 = datetime.fromisoformat(t["day"]).replace(tzinfo=IL)          # exit at the close is the last candle
            o = d0.replace(hour=10)
            if (not c or c.astimezone(IL).date() != d0.date() or (t.get("exit_reason") or "close") == "close"
                    or c > d0.replace(hour=17, minute=24)):   # booked after the close: the exit time is not known
                c = d0.replace(hour=17, minute=24)
        mk = [dict(t=int(o.timestamp()), p=t.get("entry"), k="entry", txt="כניסה")]
        if c and t.get("exit") is not None:
            mk.append(dict(t=int(c.timestamp()), p=t["exit"], k="exit",
                           txt={"target": "יעד", "stop": "סטופ", "time": "סוף היום", "ny_price": "יעד",
                                "vwap": "יציאה מוקדמת", "manager": "יציאה מוקדמת"}.get(t.get("outcome") or t.get("exit_reason"), "יציאה")))
        add(key, "ta" if ta else "us", marks=mk)
    for sym, p in (rb.get("positions") or {}).items():
        o = _iso(p.get("opened"))
        add(sym, "us", marks=[dict(t=int(o.timestamp()), p=p.get("entry"), k="entry", txt="כניסה")] if o else [],
            levels=[dict(v=p.get("entry"), k="entry"), dict(v=p.get("target"), k="target"), dict(v=p.get("stop"), k="stop")])
    tdoc = (rd("tase.json") or {}).get("days") or {}
    today = now.astimezone(IL).date().isoformat()
    if today in tdoc:
        dd = tdoc[today]
        for r in dd.get("plan") or []:
            key = r.get("ta") or f"{r['symbol']}.TA"
            unit = r.get("unit") or 1.0
            lv = [dict(v=round((r.get("implied_raw") or r["implied"] * unit) / unit, 4), k="target", txt="מחיר ניו יורק")]
            add(key, "ta", levels=lv)
        for sym, x in (dd.get("live") or {}).items():
            key = x.get("ta") or f"{sym}.TA"
            o = _iso(x.get("opened"))
            mk = [dict(t=int(o.timestamp()), p=x.get("open"), k="entry", txt="כניסה")] if o else []
            e = _iso(x.get("exited_at"))
            if e:
                mk.append(dict(t=int(e.timestamp()), p=x.get("last"), k="exit", txt="יציאה"))
            stop = x["open"] * (1 - (1 if x.get("side") == "קנייה" else -1) * x["stop_pct"] / 100) if x.get("stop_pct") and x.get("open") else None
            add(key, "ta", marks=mk, levels=[dict(v=x.get("open"), k="entry"), dict(v=stop, k="stop")])
    for mode in ("day", "swing"):
        sc = rd("scans", f"latest_{mode}.json") or {}
        for o in (sc.get("opportunities") or [])[:12]:
            if o.get("grade") == "negative":
                continue
            add(o["symbol"], "us", levels=[dict(v=o.get("ref_price"), k="entry"), dict(v=o.get("target"), k="target"),
                                           dict(v=o.get("stop"), k="stop")])
    for book in ("book.json", "limit.json"):
        b = rd("crypto_paper", book) or {}
        for t in (b.get("open") or []) + [x for x in (b.get("closed") or []) if (_iso(x.get("closed_at")) or now) > since]:
            key = f"{t['coin']}-USD"
            o, c = _iso(t.get("entered_at")), _iso(t.get("closed_at"))
            if t.get("limit") and _iso(t.get("signal_bar")):    # a resting limit fills inside its bar: mark that candle
                o = _iso(t["signal_bar"])
            mk = [dict(t=int(o.timestamp()), p=t.get("entry"), k="entry", txt="כניסה")] if o else []
            if c:
                mk.append(dict(t=int(c.timestamp()), p=t.get("exit"), k="exit", txt="יציאה"))
            lv = [] if c else [dict(v=t["entry"], k="entry"), dict(v=round(t["entry"] * (1 + t.get("target", 0.05)), 6), k="target"),
                               dict(v=round(t["entry"] * (1 - t.get("stop", 0.04)), 6), k="stop")]
            add(key, "crypto", marks=mk, levels=lv)
    for d in out.values():
        d["levels"] = [x for x in d["levels"] if x.get("v")]
        seen, mk = set(), []
        for m in sorted(d["marks"], key=lambda m: m["t"]):
            sig = (m["k"], m["t"] // 300, round(float(m.get("p") or 0), 2))
            if m.get("p") is not None and sig not in seen:
                seen.add(sig)
                mk.append(m)
        d["marks"] = mk
    return dict(list(out.items())[:MAX_SYMBOLS])


def _read(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def run(home: str, yp, now: Optional[datetime] = None, budget_sec: float = 120, cb_get=None) -> dict:
    """Refresh every target's chart file (oldest first) within the time budget; write an index for the app."""
    now = now or datetime.now(UTC)
    d, t0 = _dir(home), _time.time()
    tg = targets(home, now)
    done, failed = 0, []
    order = sorted(tg, key=lambda k: (_read(os.path.join(d, _fn(k))) or {}).get("updated") or "")
    for key in order:
        if _time.time() - t0 > budget_sec:
            break
        info = tg[key]
        path = os.path.join(d, _fn(key))
        doc = build(key, info["market"], _read(path), now, yp=yp, cb_get=cb_get)
        doc["marks"], doc["levels"] = info["marks"], info["levels"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        done += 1
        if doc.get("errors"):
            failed.append(key)
    idx = {k: dict(market=v["market"], file=_fn(k)) for k, v in tg.items() if os.path.exists(os.path.join(d, _fn(k)))}
    with open(os.path.join(d, "index.json"), "w", encoding="utf-8") as f:
        json.dump(dict(updated=now.isoformat(), charts=idx), f, ensure_ascii=False)
    return dict(charts=len(idx), refreshed=done, errors=failed[:5])


def _fn(key: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-." else "_" for ch in key) + ".json"
