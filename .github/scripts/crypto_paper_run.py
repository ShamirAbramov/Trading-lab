"""Crypto paper book loop (tradinglab/crypto_paper.py). Runs ~5h50m per job, checks every closed 5-minute bar of
the day's 40 most-traded coins on Coinbase's free public candles, records paper entries at the first price after the signal bar closed.
PAPER ONLY: no keys, no exchange account, no orders."""
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tradinglab import crypto_paper as CP  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402

PATH = os.environ.get("CRYPTO_PAPER_BOOK", os.path.join("lab", "crypto_paper", "book.json"))
RUN_MIN = float(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CRYPTO_PAPER_MINUTES", "350"))
H = {"User-Agent": "trading-lab paper research", "Accept": "application/json"}
http = HttpClient()


def candles(coin, start, end):
    url = (f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity=300"
           f"&start={start.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={end.strftime('%Y-%m-%dT%H:%M:%SZ')}")
    rows = json.loads(http.get(url, headers=H).decode())
    out = [dict(time=datetime.fromtimestamp(r[0], timezone.utc).isoformat(), low=float(r[1]), high=float(r[2]),
                open=float(r[3]), close=float(r[4]), volume=float(r[5])) for r in rows]
    return sorted(out, key=lambda b: b["time"])


def btc_daily_closes(end_day):
    """Completed UTC daily BTC-USD closes up to and including the day before `end_day` (Coinbase, 300 max)."""
    url = (f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400"
           f"&start={(end_day - timedelta(days=80)).strftime('%Y-%m-%dT%H:%M:%SZ')}"
           f"&end={(end_day - timedelta(days=1)).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    rows = sorted(json.loads(http.get(url, headers=H).decode()), key=lambda r: r[0])
    return [float(r[4]) for r in rows if datetime.fromtimestamp(r[0], timezone.utc) < end_day]


NYZ = __import__("zoneinfo").ZoneInfo("America/New_York")


def btc_daily_bars(now):
    """UTC daily BTC-USD bars {day, open, close}, the last 160 days, finished days plus today's (its open is final)."""
    url = (f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400"
           f"&start={(now - timedelta(days=160)).strftime('%Y-%m-%dT%H:%M:%SZ')}&end={now.strftime('%Y-%m-%dT%H:%M:%SZ')}")
    rows = sorted(json.loads(http.get(url, headers=H).decode()), key=lambda r: r[0])
    return [dict(day=datetime.fromtimestamp(r[0], timezone.utc).date().isoformat(), open=float(r[3]), close=float(r[4]))
            for r in rows]


UNIVERSE_PATH = os.environ.get("CRYPTO_UNIVERSE", os.path.join("lab", "crypto_paper", "universe.json"))


def fetch_universe():
    prods = json.loads(http.get("https://api.exchange.coinbase.com/products", headers=H).decode())
    stats = {}
    for p in prods:
        if p.get("quote_currency") != "USD" or p.get("status") != "online" or p.get("trading_disabled"):
            continue
        try:
            stats[p["id"]] = json.loads(http.get(f"https://api.exchange.coinbase.com/products/{p['id']}/stats",
                                                 headers=H).decode())
        except Exception:
            pass
        time.sleep(0.12)
    return CP.pick_coins(prods, stats)


def coins_today(day0):
    """Today's coins (picked once per UTC day and saved), plus any coin with an open trade in either book."""
    try:
        cache = json.load(open(UNIVERSE_PATH))
    except Exception:
        cache = None
    new = CP.universe_for_day(cache, day0.date().isoformat(), fetch_universe)
    if new is not cache:
        os.makedirs(os.path.dirname(UNIVERSE_PATH), exist_ok=True)
        with open(UNIVERSE_PATH, "w") as f:
            json.dump(new, f, indent=1)
        print("UNIVERSE", new["day"], len(new["coins"]), new["coins"][:10], new.get("error", ""), flush=True)
    return list(new["coins"])


def ticker(coin):
    return float(json.loads(http.get(f"https://api.exchange.coinbase.com/products/{coin}-USD/ticker",
                                     headers=H).decode())["price"])


LIMIT_PATH = os.path.join(os.path.dirname(PATH), "limit.json")
MIX_PATH = os.path.join(os.path.dirname(os.path.dirname(PATH)), "mix_paper", "book.json")


def update_mix(lbook):
    """Combined crypto + New York paper book (tradinglab/mix_paper.py): new closed limit trades, finished SOXL nights."""
    from datetime import date
    from tradinglab import mix_paper as MX
    from tradinglab.data.providers import YahooProvider
    mx = MX.load(MIX_PATH)
    MX.add_crypto(mx, lbook)
    try:
        bars = YahooProvider(http).daily(MX.ETF, date.fromisoformat(MX.START) - timedelta(days=5),
                                         CP.now_utc().date())
        MX.add_nights(mx, getattr(bars, "bars", bars))   # 23.12: daily() returns a Series; it failed on every run
    except Exception as e:
        print("MIX yahoo failed", repr(e)[:120], flush=True)
    MX.deposit_due(mx, CP.now_utc().astimezone(MX.IL).date())
    MX.start_btc(mx, CP.now_utc().date().isoformat())
    if mx.get("btc_started"):
        try:                                               # owner 27.12: BTC trend sleeve (UTC days, Coinbase daily)
            MX.add_btc(mx, btc_daily_bars(CP.now_utc()))
        except Exception as e:
            print("MIX btc failed", repr(e)[:120], flush=True)
    MX.start_lowvol(mx, CP.now_utc().date().isoformat())
    if mx.get("lowvol") is not None:
        try:                                               # owner 27.12: S&P 500 low-volatility sleeve (30%)
            print("MIX lowvol", json.dumps(lowvol_step(mx, MX, YahooProvider(http))), flush=True)
        except Exception as e:
            print("MIX lowvol failed", repr(e)[:160], flush=True)
    MX.mark_curve(mx, CP.now_utc().astimezone(MX.IL).date().isoformat())   # site chart, owner 30.12
    MX.save(MIX_PATH, mx)
    print("MIX", json.dumps(MX.summary(mx)), flush=True)


def _completed(series, now_ny):
    """{day: close} of completed New York sessions: before today, or today once it is 16:30 New York time."""
    out = {}
    for b in getattr(series, "bars", series):
        d = b.time.astimezone(NYZ).date()
        if (d < now_ny.date() or now_ny.hour * 60 + now_ny.minute >= 16 * 60 + 30) and b.close and b.close > 0:
            out[d.isoformat()] = float(b.close)
    return out


def lowvol_step(mx, MX, yp):
    from datetime import date
    from tradinglab.data.sp500 import SP500
    sl = mx["lowvol"]
    now_ny = CP.now_utc().astimezone(NYZ)
    spy = _completed(yp.daily("SPY", now_ny.date() - timedelta(days=10), now_ny.date()), now_ny)
    if not spy:
        return dict(skipped="no completed session")
    session = max(spy)
    if session < mx["lowvol_started"]:
        return dict(skipped=f"waiting for the first session from {mx['lowvol_started']}")
    need_signal = MX.LV.signal_due(sl, session)
    names = sorted(SP500) if need_signal else sorted(set(sl["units"]) | set((sl.get("pending") or {}).get("picks") or []))
    closes, last = {}, {}
    for sym in names:
        try:
            c = _completed(yp.daily(sym, now_ny.date() - timedelta(days=110), now_ny.date()), now_ny)
        except Exception:
            continue
        if session in c:
            last[sym] = c[session]
            closes[sym] = [c[k] for k in sorted(c) if k <= session]
    if need_signal and len(closes) < 0.8 * len(names):    # a pick from a partial list would not be the rule
        return dict(session=session, skipped=f"only {len(closes)}/{len(names)} members priced; retry next run")
    out = MX.update_lowvol(mx, session, closes if need_signal else {}, last)
    rb = MX.rebalance_invvol(mx, session)                 # owner 29.12: once, at the close of INVVOL_SESSION
    ix = MX.index_step(mx, session, spy[session])         # owner 01.01.2027: S&P 500 index as the fifth part
    return dict(session=session, priced=len(last), asked=len(names), result=out, invvol=rb, index=ix)


def kick_smallcap(now, state):
    """23.12: GitHub ran none of the small-cap book's scheduled slots (its cron, like the others here, mostly does not
    fire). This loop is chained and always on, so it starts that job itself: every 30 minutes from 15:00 to 21:59 UTC
    on weekdays and once at 21:45, the same slots the cron asked for. The book stays its own job."""
    tok, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not tok or not repo or now.weekday() > 4 or not (15 <= now.hour <= 21):
        return
    slot = now.replace(minute=(0 if now.minute < 30 else 30), second=0, microsecond=0)
    if state.get("smallcap") == slot:
        return
    state["smallcap"] = slot
    import urllib.request
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/workflows/smallcap-paper.yml/dispatches",
                                 data=b'{"ref":"main"}', method="POST",
                                 headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"})
    try:
        urllib.request.urlopen(req, timeout=20)
        print("SMALLCAP dispatched", slot.isoformat(), flush=True)
    except Exception as e:
        print("SMALLCAP dispatch failed", repr(e)[:120], flush=True)


def main():
    book = CP.load(PATH)
    lbook = CP.load(LIMIT_PATH) if os.path.exists(LIMIT_PATH) else CP.empty_book("crypto_limit")
    t_end = time.time() + RUN_MIN * 60
    try:
        update_mix(lbook)
    except Exception as e:
        print("MIX failed", repr(e)[:200], flush=True)
    prev, bad, last_bar = {}, set(), None
    universe = {}                                    # UTC day -> picked coins (owner 23.12 'כן, להעביר')
    trend = {}                                       # UTC day -> True / False / None (owner 23.12 BTC filter)
    kicks = {}
    while time.time() < t_end:
        now = CP.now_utc()
        kick_smallcap(now, kicks)
        bar_end = now.replace(second=0, microsecond=0) - timedelta(minutes=now.minute % 5)
        if bar_end == last_bar or (now - bar_end).total_seconds() < 15:
            time.sleep(10)
            continue
        last_bar = bar_end
        day0 = bar_end.replace(hour=0, minute=0)
        if day0 not in trend or trend[day0] is None:
            try:
                trend[day0] = CP.btc_trend_on(btc_daily_closes(day0))
            except Exception as e:
                print("BTC daily failed", repr(e)[:160], flush=True)
                trend[day0] = None
            lbook["btc_trend"] = dict(day=day0.date().isoformat(), on=trend[day0])
            print("BTC trend", day0.date(), trend[day0], flush=True)
        if day0 not in universe:
            universe[day0] = coins_today(day0)
        held = sorted({t["coin"] for b_ in (book, lbook) for t in b_["open"]} - set(universe[day0]))
        today = universe[day0] + held                  # a coin that dropped out is still managed while a trade is open
        ok, moves = 0, []
        for coin in today:
            if coin in bad:
                continue
            try:
                if prev.get(coin, (None,))[0] != day0:
                    pd_ = candles(coin, day0 - timedelta(days=1), day0 - timedelta(minutes=5))
                    prev[coin] = (day0, pd_)
                recent = candles(coin, bar_end - timedelta(minutes=120), bar_end - timedelta(minutes=5))
                # 23.12: an open trade is managed on every bar since its entry, not only the last 2 hours: after a
                # gap between runs a stop or target inside the gap was never seen (WLD 22.12: 11:40-17:40 window,
                # runs at 12:05 and 18:59). Coinbase gives at most 300 bars (25 hours) per request.
                opened = [datetime.fromisoformat(t["entered_at"]) for b_ in (book, lbook) for t in b_["open"]
                          if t["coin"] == coin]
                if opened and min(opened) < bar_end - timedelta(minutes=120):
                    since = max(min(opened) - timedelta(minutes=5), bar_end - timedelta(minutes=1490))
                    recent = candles(coin, since, bar_end - timedelta(minutes=5))
            except Exception as e:
                if "404" in str(e) or "NotFound" in str(e):
                    bad.add(coin)
                continue
            closed = [b for b in recent if datetime.fromisoformat(b["time"]) <= bar_end - timedelta(minutes=5)]
            if closed and closed[-1]["open"] > 0:
                ok += 1
                moves.append((round(100 * (closed[-1]["close"] / closed[-1]["open"] - 1), 2), coin))
            CP.manage(book, coin, closed, CP.now_utc())
            CP.manage(lbook, coin, closed, CP.now_utc())
            if coin in held:                           # out of today's list: manage only, no new entry
                continue
            fill = CP.limit_fill(closed)
            if fill and datetime.fromisoformat(fill["bar_time"]) == bar_end - timedelta(minutes=5):
                lt = CP.open_limit(lbook, coin, fill, bar_end, trend_on=trend.get(day0))
                if lt:
                    print("LIMIT", json.dumps(lt), flush=True)
            sig = CP.signal(closed, prev[coin][1])
            if sig and datetime.fromisoformat(sig["bar_time"]) == bar_end - timedelta(minutes=5):
                try:
                    px = ticker(coin)
                except Exception:
                    continue
                t = CP.open_trade(book, coin, sig, px, CP.now_utc())
                if t:
                    print("ENTRY", json.dumps(t), flush=True)
            time.sleep(0.15)
        print(f"bar {bar_end:%H:%M} coins {ok}/{len(today)} (held {len(held)}) no-market {sorted(bad)} "
              f"biggest drop {min(moves) if moves else None} open {len(book['open'])}+{len(lbook['open'])}", flush=True)
        CP.save(PATH, book)
        CP.save(LIMIT_PATH, lbook)
    CP.save(PATH, book)
    CP.save(LIMIT_PATH, lbook)
    try:
        update_mix(lbook)
    except Exception as e:
        print("MIX failed", repr(e)[:200], flush=True)
    print("BOOK", json.dumps(CP.summary(book)), "LIMIT", json.dumps(CP.summary(lbook)), flush=True)


if __name__ == "__main__":
    main()
