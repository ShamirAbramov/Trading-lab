"""Crypto paper book (owner 21.12 "אני רוצה שתוסיף למערכת כל מה שצריך על קריפטו"; "לא נסחר כל יום, מנצל הזדמנויות").

PAPER ONLY: no exchange account, no keys, no orders. Prices come from Coinbase's free public candles.

The one rule that came closest in the overnight research (experiments/daytrade_search.py, C6, 50 coins, 2017-2026):
a 5-minute bar that falls >= 5% on >= 10x the coin's normal 5-minute volume (median of the previous UTC day) is
bought, with a 5% target, a 4% stop, and an exit after 30 minutes. Hold-out 2023-2026: +0.48% a trade at 0.10% fees,
but only +0.07% with 0.20% fees and a one-bar-late entry, and not statistically significant (p_bonf 0.66). That is why
it is tracked on paper, forward, from the moment each signal happens: to see whether real-time entries keep the edge.
Entries are recorded at the first price seen AFTER the signal bar closed (no entry back in time).
The book is ₪20,000 of paper money, a third per trade, at most 3 open. A trading "day" is the Israel calendar day.
"""
import json
import os
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

IL = ZoneInfo("Asia/Jerusalem")
START = "2026-12-21"
ACCOUNT_ILS = 20000.0
PER_TRADE = ACCOUNT_ILS / 3
MAX_OPEN = 3
FEE = 0.001                 # per side (exchange taker fee)
# Owner 22.12 ("תוסיף את כולם", the exchange is ours to pick): OKX, the cheapest exchange a robot can use from Israel
# (experiments/crypto_fee_sens.py): small-account maker 0.08% for resting limits (the limit rule's entry and its
# target), taker 0.10% for market orders (stops, time exits, the flush rule's entries).
FEE_MAKER, FEE_TAKER = 0.0008, 0.0010
# Review 30.12 (proposal, off until the owner says yes): market exits (stop, time) pay 0.1% slippage on top of the
# taker fee, like the fill-bar stop already does. Set EXIT_SLIP_SINCE to a date to switch it on for trades entered then.
EXIT_SLIP, EXIT_SLIP_SINCE = 0.001, None
DROP, VOL_MULT = 0.05, 10.0
TARGET, STOP, HOLD_MIN = 0.05, 0.04, 30
# Owner 23.12 ("כן, להעביר"; rule of the same day: no fixed symbol list in any test or robot): the coins are picked
# again every UTC day, the 40 Coinbase USD markets with the largest 30-day dollar turnover (volume_30day x last price,
# read at the day's first run, so only the past is used). Stablecoins and wrapped/fiat-like units are left out. A coin
# that drops out keeps being managed while a trade of it is open. No list for the day (Coinbase down 3 days running)
# means no new entries, never a hard-coded fallback.
UNIVERSE_N, UNIVERSE_MAX_AGE_DAYS = 40, 3
NOT_COINS = frozenset("USDT USDC DAI PYUSD EURC GUSD PAX USDP TUSD BUSD FDUSD USDS RLUSD UST USD1 EUR GBP WBTC CBBTC "
                      "CBETH WETH".split())


def pick_coins(products, stats, n=UNIVERSE_N):
    """products: Coinbase /products rows; stats: product id -> /products/<id>/stats row. Top n bases by 30-day USD
    turnover among online, tradable USD markets. Returns (coins, ranked [(base, usd_30d)])."""
    rows = []
    for p in products or []:
        if p.get("quote_currency") != "USD" or p.get("status") != "online" or p.get("trading_disabled"):
            continue
        if p.get("cancel_only") or p.get("post_only") or p.get("limit_only"):
            continue
        base = str(p.get("base_currency") or "").upper()
        if not base or base in NOT_COINS:
            continue
        st = stats.get(p.get("id")) or {}
        try:
            usd = float(st["volume_30day"]) * float(st["last"])
        except (KeyError, TypeError, ValueError):
            continue
        if usd > 0:
            rows.append((base, usd))
    rows.sort(key=lambda r: (-r[1], r[0]))
    rows = rows[:n]
    return [b for b, _ in rows], [(b, round(u)) for b, u in rows]


def universe_for_day(cache, day, fetch):
    """cache: the saved {"day", "coins", ...} or None; day: 'YYYY-MM-DD' (UTC); fetch(): -> (coins, ranked), may raise.
    Returns the new cache. A failed fetch keeps the last list only while it is at most UNIVERSE_MAX_AGE_DAYS old."""
    from datetime import date
    if cache and cache.get("day") == day and cache.get("coins"):
        return cache
    try:
        coins, ranked = fetch()
        if len(coins) >= 10:
            return dict(day=day, picked_for=day, coins=coins, ranked=ranked, source="coinbase 30-day USD turnover",
                        rule=f"top {UNIVERSE_N} by 30-day dollar turnover, re-picked every UTC day")
        err = f"only {len(coins)} coins"
    except Exception as e:
        err = repr(e)[:160]
    if cache and cache.get("coins"):
        age = (date.fromisoformat(day) - date.fromisoformat(cache.get("picked_for") or cache["day"])).days
        if age <= UNIVERSE_MAX_AGE_DAYS:
            return dict(cache, day=day, stale_days=age, error=err)
    return dict(day=day, coins=[], ranked=[], error=err, rule="no fresh list: manage open trades only")


# Rule 2 (owner 21.12 "להוסיף", experiments/monthly_paths.py T1, strict fills): a buy order rests 3% under the last
# closed 5-minute bar; it fills when the next bar's low goes 0.3% through it, at the limit (or the bar's open if it
# opened below); +4% target, -8% stop (the fill bar itself can stop it), out after 6 hours. Hold-out 2023-2026
# +3.7% a month on average, but +8.1% (2023), +7.2% (2024), +0.1% (2025), -1.1% (2026): tracked forward to see.
# The order is placed before the bar (from the previous close), so a fill read from that bar is not an entry back
# in time; its time is recorded as the end of the bar that filled it.
LIMIT_DIST, LIMIT_PEN = 0.03, 0.003
LIMIT_TARGET, LIMIT_STOP, LIMIT_HOLD_MIN = 0.04, 0.08, 360
# Audit 22.12 (experiments/audit_missed.py on audit/missed-checks): the research's +3.7%/month added up 3 trades a
# UTC day picked AT RANDOM from all of that day's fills. Taking the first fills with no daily limit (this book until
# now) was -2.3%/month 2023-26 (crash days fill many coins one after another). The first 3 fills of each UTC day and
# then nothing until the next day: +2.6%/month (worst month -12%, drawdown -35%; 2025 +1.9%, 2026 -2.5%).
LIMIT_DAY_CAP_SINCE = "2026-12-23"
LIMIT_DAY_CAP = 3
# Owner 23.12 ("כן, להוסיף"): limit entries only while Bitcoin's previous daily close is above the average of its last
# 50 daily closes (experiments/crypto_regime.py: picked on 2018-2022 among 8 market filters; on 2023-2026 the same
# +2.8% a month as without it, worst month -9.2% instead of -14.7%, 2025-26 +0.3% instead of 0%). Without the BTC
# daily data the book does not open new limit trades (fail closed). Open trades are managed as before.
LIMIT_TREND_SINCE = "2026-12-23T08:15:00+00:00"
TREND_DAYS = 50


def btc_trend_on(daily_closes: List[float]) -> Optional[bool]:
    """Closes of completed UTC days, oldest first, ending with yesterday. True when yesterday's close is above the
    mean of the last TREND_DAYS closes (yesterday included), None when there are not enough days."""
    xs = [x for x in daily_closes if x and x > 0]
    if len(xs) < TREND_DAYS:
        return None
    return xs[-1] > sum(xs[-TREND_DAYS:]) / TREND_DAYS


def empty_book(kind: str = "crypto_flush") -> dict:
    return dict(kind=kind, start=START, account_ils=ACCOUNT_ILS, open=[], closed=[], seen={})


def limit_fill(bars: List[dict]) -> Optional[dict]:
    """The last bar is the one just closed; the order rested at the bar before's close x (1 - 3%)."""
    if len(bars) < 2 or not bars[-2]["close"] > 0:
        return None
    lim = bars[-2]["close"] * (1 - LIMIT_DIST)
    b = bars[-1]
    if b["low"] <= lim * (1 - LIMIT_PEN):
        return dict(bar_time=b["time"], limit=lim, price=min(lim, b["open"]), bar_low=b["low"])
    return None


def _utc_day(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(timezone.utc).date().isoformat()


def limit_day_full(book: dict, bar_time: str) -> bool:
    """True when the book already took LIMIT_DAY_CAP limit trades on this fill bar's UTC day (from LIMIT_DAY_CAP_SINCE)."""
    day = _utc_day(bar_time)
    if day < LIMIT_DAY_CAP_SINCE:
        return False
    n = sum(1 for t in book["open"] + book["closed"] if t.get("signal_bar") and _utc_day(t["signal_bar"]) == day)
    return n >= LIMIT_DAY_CAP


def open_limit(book: dict, coin: str, fill: dict, now_bar_end: datetime, trend_on: Optional[bool] = True) -> Optional[dict]:
    key = f"{coin}@{fill['bar_time']}"
    if fill["bar_time"] >= LIMIT_TREND_SINCE and trend_on is not True:
        book["seen"].setdefault(key, "skipped_btc_trend" if trend_on is False else "skipped_no_btc_daily")
        return None
    busy = any(t["coin"] == coin for t in book["open"])
    if key in book["seen"] or busy or len(book["open"]) >= MAX_OPEN or limit_day_full(book, fill["bar_time"]):
        book["seen"].setdefault(key, "skipped")
        return None
    t = dict(coin=coin, signal_bar=fill["bar_time"], entry=round(fill["price"], 10), limit=round(fill["limit"], 10),
             entered_at=now_bar_end.isoformat(), size_ils=round(PER_TRADE, 2), target=LIMIT_TARGET, stop=LIMIT_STOP,
             hold_min=LIMIT_HOLD_MIN, day=now_bar_end.astimezone(IL).date().isoformat())
    book["seen"][key] = "opened"
    if fill["bar_low"] <= t["entry"] * (1 - LIMIT_STOP):             # the fill bar went on down to the stop
        ret = -LIMIT_STOP - 0.001 - FEE_MAKER - FEE_TAKER
        t.update(exit=round(t["entry"] * (1 - LIMIT_STOP), 10), exit_reason="stop", closed_at=now_bar_end.isoformat(),
                 ret_pct=round(100 * ret, 3), pnl_ils=round(t["size_ils"] * ret, 2))
        book["closed"].append(t)
        return t
    book["open"].append(t)
    return t


def signal(bars: List[dict], prev_day: List[dict]) -> Optional[dict]:
    """bars: the coin's 5-minute bars, oldest first, the last one CLOSED. prev_day: the previous UTC day's bars.
    Returns the signal on the last bar, or None."""
    if not bars or len(prev_day) < 200:
        return None
    b = bars[-1]
    nv = median(x["volume"] for x in prev_day)
    if not nv > 0 or not b["open"] > 0:
        return None
    if b["close"] / b["open"] - 1 <= -DROP and b["volume"] >= VOL_MULT * nv:
        return dict(bar_time=b["time"], drop=round(b["close"] / b["open"] - 1, 4), vol_x=round(b["volume"] / nv, 1))
    return None


def open_trade(book: dict, coin: str, sig: dict, price: float, now: datetime) -> Optional[dict]:
    key = f"{coin}@{sig['bar_time']}"
    if key in book["seen"] or len(book["open"]) >= MAX_OPEN or not price > 0:
        book["seen"].setdefault(key, "skipped" if len(book["open"]) >= MAX_OPEN else "seen")
        return None
    t = dict(coin=coin, signal_bar=sig["bar_time"], drop=sig["drop"], vol_x=sig["vol_x"], entry=price,
             entered_at=now.isoformat(), size_ils=round(PER_TRADE, 2), day=now.astimezone(IL).date().isoformat())
    book["seen"][key] = "opened"
    book["open"].append(t)
    return t


def manage(book: dict, coin: str, bars_after: List[dict], now: datetime) -> List[dict]:
    """Close this coin's open trades. Only bars that START at or after the entry and before entry + HOLD_MIN count
    (a bar that starts inside the window and ends after it is the last one); the stop counts first if a bar hits
    both. When the window is over, the trade exits at the close of the last bar inside it."""
    done = []
    for t in [t for t in book["open"] if t["coin"] == coin]:
        ent = datetime.fromisoformat(t["entered_at"])
        end = ent + timedelta(minutes=t.get("hold_min", HOLD_MIN))
        stop, tgt = t["entry"] * (1 - t.get("stop", STOP)), t["entry"] * (1 + t.get("target", TARGET))
        px, why = None, None
        for b in sorted(bars_after, key=lambda b: b["time"]):
            bt = datetime.fromisoformat(b["time"])
            if bt < ent or bt >= end:
                continue
            if b["low"] <= stop:
                px, why = min(stop, b["open"]), "stop"
                break
            if b["high"] >= tgt:
                px, why = tgt, "target"
                break
            px = b["close"]
        if why is None and now >= end + timedelta(minutes=5) and px is not None:
            why = "time"
        if why:
            limit_entry = t.get("limit") is not None
            fee_in = FEE_MAKER if limit_entry else FEE_TAKER
            fee_out = FEE_MAKER if (why == "target" and limit_entry) else FEE_TAKER
            ret = px / t["entry"] - 1 - fee_in - fee_out
            if EXIT_SLIP_SINCE and why in ("stop", "time") and t["entered_at"][:10] >= EXIT_SLIP_SINCE:
                ret -= EXIT_SLIP
            t.update(exit=round(px, 8), exit_reason=why, closed_at=now.isoformat(), ret_pct=round(100 * ret, 3),
                     pnl_ils=round(t["size_ils"] * ret, 2))
            book["open"].remove(t)
            book["closed"].append(t)
            done.append(t)
    return done


def day_pnl(book: dict, day: str) -> float:
    return round(sum(t["pnl_ils"] for t in book["closed"] if t["day"] == day), 2)


def summary(book: dict) -> dict:
    c = book["closed"]
    return dict(trades=len(c), open=len(book["open"]), pnl_ils=round(sum(t["pnl_ils"] for t in c), 2),
                wins=sum(1 for t in c if t["pnl_ils"] > 0),
                avg_ret_pct=round(sum(t["ret_pct"] for t in c) / len(c), 3) if c else None)


def load(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return empty_book()


def save(path: str, book: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if len(book["seen"]) > 5000:
        book["seen"] = dict(list(book["seen"].items())[-3000:])
    with open(path + ".tmp", "w") as f:
        json.dump(book, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
