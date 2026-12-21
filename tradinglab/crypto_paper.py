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
DROP, VOL_MULT = 0.05, 10.0
TARGET, STOP, HOLD_MIN = 0.05, 0.04, 30
COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "SHIB", "DOT", "LINK", "LTC", "AVAX", "FIL", "NEAR", "ETC", "BCH",
         "ZEC", "SAND", "GALA", "UNI", "CHZ", "XLM", "ATOM", "MANA", "AAVE", "CRV", "APE", "OP", "APT", "ARB", "SUI",
         "HBAR", "ICP", "FET", "WIF", "PEPE", "AXS", "RUNE", "TRUMP", "WLD", "ENA"]


def empty_book() -> dict:
    return dict(kind="crypto_flush", start=START, account_ils=ACCOUNT_ILS, open=[], closed=[], seen={})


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
        end = ent + timedelta(minutes=HOLD_MIN)
        stop, tgt = t["entry"] * (1 - STOP), t["entry"] * (1 + TARGET)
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
            ret = px / t["entry"] - 1 - 2 * FEE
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
