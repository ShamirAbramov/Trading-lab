"""Small-cap breakout paper book (owner 23.12 "ספר נפרד"). PAPER ONLY, separate from the robot: the robot is not
changed and this book never places, sizes or blocks any robot trade.

Why: the honest replay of the robot's own New York "breakout A" rule, 2016-2026 with measured costs
(experiments/radar_honest.py, frozen release data-2026-12-22): 584 trades, +0.13R net per trade overall, but
-0.07R in the large names the robot trades (top 250 by dollar volume) and +0.32R in small names on gap days
(still +0.10R with costs x3 and stop fills 0.3R worse). The small-name sample is partial, so this book is the
forward test, not a proven method.

Rule: every grade-A breakout the live radar recorded (strategy "radar_a": first 2 hours, new high, up >=2%, above
VWAP, relative volume, "breakout day" on) in a stock whose 20-day average dollar volume before that day is under
$100M and whose price is at least $2. The radar's own record gives entry, stop, 2R target, exit and the net return
after its cost model, so this book only selects and sizes: first two a day by signal time, one position per symbol,
risk 2.5% of the book's equity, at most a third of the equity in one position, ILS 20,000 start on 2026-12-23.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

START = "2026-12-23"
START_ILS = 20000.0
MAX_ADV_USD = 100e6
MIN_PRICE = 2.0
DAILY_CAP = 2
RISK_FRACTION = 0.025
MAX_POSITION_FRACTION = 1 / 3
PATH = ("smallcap_book.json",)


def select(records: List[dict], adv_usd: Callable[[str, str], Optional[float]], start: str = START) -> List[dict]:
    """Grade-A radar breakouts in small names, first DAILY_CAP a day by signal time, one per symbol at a time."""
    rows = [r for r in records if r.get("strategy") == "radar_a" and (r.get("signal_time") or "")[:10] >= start
            and r.get("entry") and r.get("stop") and r["entry"] > r["stop"]]
    rows.sort(key=lambda r: r["signal_time"])
    out, per_day, busy_until = [], {}, {}
    for r in rows:
        day = r["signal_time"][:10]
        if per_day.get(day, 0) >= DAILY_CAP or r["entry"] < MIN_PRICE:
            continue
        sym = r["symbol"]
        if busy_until.get(sym) and (busy_until[sym] is True or busy_until[sym] > r["signal_time"]):
            continue
        adv = adv_usd(sym, day)
        if adv is None or adv >= MAX_ADV_USD:
            continue
        out.append(dict(r, adv_usd=round(adv)))
        per_day[day] = per_day.get(day, 0) + 1
        busy_until[sym] = r.get("exit_time") if r.get("status") == "closed" and r.get("exit_time") else True
    return out


def _tier(minutes: float) -> float:
    """Measured New York spread per side by minutes from the open (the same tiers as the robot's cost model)."""
    return 0.0015 if minutes < 5 else 0.0010 if minutes < 15 else 0.0006 if minutes < 60 else 0.0004


def _minutes(iso: Optional[str]) -> float:
    from .core import calendar as cal
    if not iso:
        return 60.0
    t = datetime.fromisoformat(iso)
    s = cal.session(cal.to_et(t).date())
    return (cal.to_et(t) - s[0]).total_seconds() / 60 if s else 60.0


def limit_exit_ret(r: dict) -> Optional[float]:
    """Second view (owner 23.12, experiments/third_method_exitcost.py): the same trade if the 2R target rests as a
    limit order (commission only, no spread), a time exit goes to the closing auction (0.02% + commission) and only
    a stop pays the spread. Entry still pays the spread of its minute. Shown beside the radar's own cost model; it
    changes no decision."""
    if r.get("ret_final") is None or r.get("cost_pct") is None:
        return None
    gross = r["ret_final"] + r["cost_pct"]
    out = r.get("outcome")
    exit_cost = 0.0001 if out == "target" else 0.0003 if out in ("time", "close") else _tier(_minutes(r.get("exit_time"))) + 0.0001
    return round(gross - 100 * (_tier(_minutes(r.get("entry_time") or r.get("signal_time"))) + 0.0001 + exit_cost), 3)


def book(picks: List[dict], fx: float, start_ils: float = START_ILS, prev: Optional[dict] = None) -> dict:
    """Size each pick on the equity known AT ITS ENTRY: only trades whose exit came at or before the entry count
    (Dot QA 23.12 P0: a trade that was still open when the next one entered had its later P&L used for the next
    size). A size, once taken, is kept as it was (shares and fx from the previous run), so a later run never resizes
    a past entry with a newer equity or exchange rate."""
    kept = {(t["symbol"], t["signal_time"]): t for t in ((prev or {}).get("trades") or []) + ((prev or {}).get("open") or [])}
    rows = []
    for r in sorted(picks, key=lambda r: (r["signal_time"], r["symbol"])):
        def known(eq_key):
            return start_ils + sum(x[eq_key] for x in rows if x.get("exit_time") and x["exit_time"] <= r["signal_time"]
                                   and x.get(eq_key) is not None)
        old = kept.get((r["symbol"], r["signal_time"]))
        fx_in = (old or {}).get("fx_entry") or fx
        if old and old.get("shares"):
            shares = int(old["shares"])
        else:
            eq = known("pnl_ils")
            per_share = (r["entry"] - r["stop"]) * fx_in
            shares = int(min(eq * RISK_FRACTION / per_share, eq * MAX_POSITION_FRACTION / (r["entry"] * fx_in))) if per_share > 0 else 0
        if shares < 1:
            continue
        row = dict(symbol=r["symbol"], day=r["signal_time"][:10], signal_time=r["signal_time"], entry=r["entry"],
                   stop=r["stop"], target=r.get("target"), shares=shares, fx_entry=fx_in, adv_usd=r["adv_usd"])
        if r.get("status") == "closed" and r.get("ret_final") is not None:
            pnl = shares * r["entry"] * fx_in * r["ret_final"] / 100
            row.update(exit=r.get("exit"), exit_time=r.get("exit_time"), outcome=r.get("outcome"),
                       ret_pct=r["ret_final"], pnl_ils=round(pnl, 2))
            alt = limit_exit_ret(r)
            row.update(ret_pct_limit_exit=alt if alt is not None else r["ret_final"],
                       pnl_ils_limit_exit=round(shares * r["entry"] * fx_in * (alt if alt is not None else r["ret_final"]) / 100, 2))
        else:
            row.update(last=r.get("last"))
        rows.append(row)
    trades = [x for x in rows if x.get("pnl_ils") is not None]
    open_ = [x for x in rows if x.get("pnl_ils") is None]
    eq = start_ils + sum(t["pnl_ils"] for t in trades)
    eq2 = start_ils + sum(t["pnl_ils_limit_exit"] for t in trades)
    wins = [t for t in trades if t["pnl_ils"] > 0]
    days: Dict[str, float] = {}
    for t in trades:
        days[t["day"]] = round(days.get(t["day"], 0.0) + t["pnl_ils"], 2)
    return dict(kind="smallcap_breakouts", start=START, start_ils=start_ils, fx=fx, equity_ils=round(eq, 2),
                pnl_ils=round(eq - start_ils, 2), ret_pct=round(100 * (eq / start_ils - 1), 2), trades=trades,
                equity_ils_limit_exit=round(eq2, 2), ret_pct_limit_exit=round(100 * (eq2 / start_ils - 1), 2),
                open=open_, n_trades=len(trades), wins=len(wins), by_day=days,
                rule=dict(max_adv_usd=MAX_ADV_USD, min_price=MIN_PRICE, daily_cap=DAILY_CAP,
                          risk_fraction=RISK_FRACTION, max_position_fraction=MAX_POSITION_FRACTION,
                          sizing="equity known at entry; size and fx kept from entry"))


def run(home: str, provider=None, now: Optional[datetime] = None) -> dict:
    from . import tracking
    from .core import calendar as cal
    from .core.io import read_json, write_json
    now = now or datetime.now(timezone.utc)
    if provider is None:
        from .data.http import HttpClient
        from .data.providers import YahooProvider
        provider = YahooProvider(HttpClient())
    path = os.path.join(home, *PATH)
    prev = read_json(path, {}) or {}
    cache: Dict[str, Optional[float]] = dict(prev.get("adv_cache") or {})

    def adv_usd(sym, day):
        key = f"{sym}|{day}"
        if key not in cache:
            d = date.fromisoformat(day)
            try:
                bars = [b for b in provider.daily(sym, d - timedelta(days=45), d).bars if cal.to_et(b.time).date() < d]
                dv = [b.close * b.volume for b in bars[-20:]]
                cache[key] = sum(dv) / len(dv) if len(dv) >= 10 else None
            except Exception:
                return None                                  # not cached: tried again next run
        return cache[key]

    fx = prev.get("fx")
    try:
        fx = provider.daily("ILS=X", now.date() - timedelta(days=10), now.date()).bars[-1].close or fx
    except Exception:
        pass
    fx = fx or 3.3
    picks = select(tracking.load(home, "radar"), adv_usd)
    doc = book(picks, fx, prev=prev)
    doc.update(updated=now.isoformat(), adv_cache=cache)
    write_json(path, doc, indent=1)
    return doc


if __name__ == "__main__":
    import json
    d = run(os.environ.get("TRADINGLAB_HOME", "lab"))
    print(json.dumps({k: d[k] for k in ("equity_ils", "n_trades", "wins", "ret_pct")}, ensure_ascii=False))
