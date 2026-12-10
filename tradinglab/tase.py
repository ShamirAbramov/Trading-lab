"""Tel Aviv catch-up strategy for Israeli dual-listed stocks (paper). Our own research, not a known indicator.

Idea: the same company trades in New York every evening while Tel Aviv is closed. Next morning Tel Aviv opens.
'Implied' Tel Aviv price = last New York close x ratio x USD/ILS (ratio = median relation of the two listings).
If Tel Aviv OPENS at least 1% BELOW the implied price -> buy at the open, sell at the close (it tends to catch up);
1% ABOVE -> the opposite (short; many retail brokers can't short in Tel Aviv, so the long side is shown first).
experiments/tase_daily.py, 5 years, 13 stocks, 4,150 trades with |gap| >= 1%: +0.31% per trade after a 0.2% cost,
56% winners, both halves positive (+0.37% / +0.26%). Long side only: +0.26% (2nd half +0.12%).

Morning (~09:30 Israel time): plan with the implied price and the 'buy below' / 'short above' prices per stock.
Evening (after the Tel Aviv close): evaluates each stock from the day's real open/close and books the paper result.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from statistics import median
from typing import Dict, List, Optional

from .core.io import read_json, write_json

PAIRS = {"TEVA": "TEVA.TA", "NICE": "NICE.TA", "ESLT": "ESLT.TA", "ICL": "ICL.TA", "TSEM": "TSEM.TA",
         "NVMI": "NVMI.TA", "CAMT": "CAMT.TA", "PERI": "PERI.TA", "ORA": "ORA.TA", "AUDC": "AUDC.TA",
         "ENLT": "ENLT.TA", "ALLT": "ALLT.TA", "GILT": "GILT.TA"}
NAMES_HE = {"TEVA": "טבע", "NICE": "נייס", "ESLT": "אלביט מערכות", "ICL": "כיל", "TSEM": "טאואר", "NVMI": "נובה",
            "CAMT": "קמטק", "PERI": "פריון", "ORA": "אורמת", "AUDC": "אודיוקודס", "ENLT": "אנלייט", "ALLT": "אלוט",
            "GILT": "גילת"}
THRESHOLD = 1.0          # % gap between the implied price and the open
COST = 0.2               # % round trip
POSITION_ILS = 10000.0   # starting paper position per trade
MIN_TURNOVER_ILS = 5e6   # skip thin stocks: their Yahoo "open" is not a price we could really trade at.
                         # experiments/tase_stale.py (9.12): Perion ~₪9k/day, Allot ~₪5k/day, AudioCodes ~₪8k/day on
                         # the Tel Aviv board — their big paper wins are not tradeable; the liquid names alone ≈ 0.
START_ILS = 20000.0      # the Tel Aviv book; each trade uses half of its CURRENT value (grows with profits)


def _path(home):
    return os.path.join(home, "tase.json")


def ratio(us_bars, ta_bars, fx_bars, n: int = 250) -> Optional[float]:
    U = {b.time.date(): b.close for b in us_bars}
    F = {b.time.date(): b.close for b in fx_bars}
    ks = [b.close / F[b.time.date()] / U[b.time.date()] for b in ta_bars[-n:]
          if b.time.date() in U and b.time.date() in F and U[b.time.date()] and F[b.time.date()]]
    return median(ks) if len(ks) >= 30 else None


def plan(provider, now: datetime, fx_now: float) -> List[dict]:
    """Morning plan: implied Tel Aviv price per stock from the last New York close."""
    end = now.date() + timedelta(days=1)
    fxd = provider.daily("ILS=X", end - timedelta(days=400), end).bars
    out = []
    for us, ta in PAIRS.items():
        try:
            u = provider.daily(us, end - timedelta(days=400), end).bars
            t = provider.daily(ta, end - timedelta(days=400), end).bars
        except Exception:
            continue
        k = ratio(u, t, fxd)
        if not k or not u or not t:
            continue
        implied = u[-1].close * k * fx_now                 # in Tel Aviv quote units (Yahoo: agorot for most)
        unit = 100.0 if k > 20 else 1.0                    # agorot -> shekels for display
        turnover = median([b.close * b.volume / unit for b in t[-20:]]) if len(t) >= 5 else 0.0
        if turnover < MIN_TURNOVER_ILS:
            continue
        out.append(dict(symbol=us, ta=ta, name=NAMES_HE.get(us, us), us_close=round(u[-1].close, 2),
                        us_day=u[-1].time.date().isoformat(), unit=unit, implied_raw=implied,
                        ta_prev_close=round(t[-1].close / unit, 2), implied=round(implied / unit, 2),
                        buy_below=round(implied / unit / (1 + THRESHOLD / 100), 2),
                        short_above=round(implied / unit / (1 - THRESHOLD / 100), 2),
                        expected_gap_pct=round(100 * (implied / t[-1].close - 1), 2)))
    out.sort(key=lambda r: -abs(r["expected_gap_pct"]))
    return out


def position_ils(home: str) -> float:
    """Half of the Tel Aviv book's current value: 10,000 at the start, then it compounds with the results."""
    doc = read_json(_path(home)) or {}
    return max(0.0, (START_ILS + ((doc.get("summary") or {}).get("pnl_ils") or 0.0)) / 2)


def evaluate(provider, day: str, p: List[dict], mult: float = 1.0, position: float = POSITION_ILS,
             budget: Optional[float] = None, cap: Optional[float] = None) -> List[dict]:
    """After the close: which plans triggered at the real open, and what the paper trade made.
    mult = the manager's size multiplier (0 = paused: trades are recorded at size 0 so the record keeps growing)."""
    trades = []
    d = date.fromisoformat(day)
    for r in p:
        try:
            bars = provider.daily(r["ta"], d - timedelta(days=5), d + timedelta(days=1)).bars
        except Exception:
            continue
        b = next((x for x in bars if x.time.date() == d), None)
        if not b or not b.open:
            continue
        diff = 100 * (r["implied_raw"] / b.open - 1)
        unit = r.get("unit", 1.0)
        if abs(diff) < THRESHOLD:
            continue
        side = "קנייה" if diff > 0 else "שורט"
        ret = (100 * (b.close / b.open - 1) if diff > 0 else -100 * (b.close / b.open - 1)) - COST
        trades.append(dict(symbol=r["symbol"], name=r["name"], side=side, open=round(b.open / unit, 2), close=round(b.close / unit, 2),
                           implied=r["implied"], gap_diff=round(diff, 2), ret_pct=round(ret, 3)))
    if budget is not None and trades:
        # one account: the morning's Tel Aviv money is split between the trades that triggered, at most `cap` each
        position = min(budget / len(trades), cap if cap else budget)
    for t in trades:
        t["size_ils"] = round(position * mult)
        t["pnl_ils"] = round(position * mult * t["ret_pct"] / 100, 2)
    return trades


def save_plan(home, day, rows, now):
    doc = read_json(_path(home)) or dict(days={})
    doc["days"].setdefault(day, {})["plan"] = rows
    doc["days"][day]["planned_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


def save_live(home, day, live, now):
    """During the Tel Aviv session: the trades the robot opened at the open, with their latest price."""
    doc = read_json(_path(home)) or dict(days={})
    dd = doc["days"].setdefault(day, {})
    dd["live"] = live
    dd["live_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


def live_rows(provider, il_day, plan_rows, budget, cap, mult=1.0):
    """Which planned stocks really opened 1%+ away from the New York price, from today's intraday bars
    (Yahoo .TA; prices in agorot for most). Returns {symbol: row} with open/last/return and the robot's size."""
    from zoneinfo import ZoneInfo
    il = ZoneInfo("Asia/Jerusalem")
    trig = {}
    for r in plan_rows:
        try:
            bars = provider.intraday(r["ta"], "5m", 2).bars
        except Exception:
            continue
        today = [b for b in bars if b.time.astimezone(il).date().isoformat() == il_day]
        if not today:
            continue
        unit = r.get("unit") or 1.0
        o, last = today[0].open, today[-1].close
        if not o:
            continue
        diff = 100 * ((r.get("implied_raw") or r["implied"] * unit) / o - 1)
        if not (THRESHOLD <= abs(diff) < 15):
            continue
        long = diff > 0
        ret = 100 * (last / o - 1) * (1 if long else -1)
        trig[r["symbol"]] = dict(symbol=r["symbol"], ta=r["ta"], name=r["name"], side="קנייה" if long else "שורט",
                                 open=round(o / unit, 2), last=round(last / unit, 2), implied=r["implied"],
                                 gap_diff=round(diff, 2), ret_pct=round(ret, 3),
                                 opened=today[0].time.isoformat(), last_time=today[-1].time.isoformat())
    if trig:
        pos = min(budget / len(trig), cap) * mult
        for t in trig.values():
            t["size_ils"] = round(pos)
            t["pnl_ils"] = round(pos * t["ret_pct"] / 100, 2)
    return trig


def save_trades(home, day, trades, now):
    doc = read_json(_path(home)) or dict(days={})
    dd = doc["days"].setdefault(day, {})
    dd["trades"] = trades
    dd["pnl_ils"] = round(sum(t["pnl_ils"] for t in trades), 2)
    dd["evaluated_at"] = now.isoformat()
    doc["updated"] = now.isoformat()
    _finish(home, doc)


def _finish(home, doc):
    days = dict(sorted(doc["days"].items())[-120:])
    doc["days"] = days
    allt = [t for d in days.values() for t in d.get("trades", [])]
    longs = [t for t in allt if t["side"] == "קנייה"]
    doc["summary"] = dict(trades=len(allt), pnl_ils=round(sum(t["pnl_ils"] for t in allt), 2),
                          equity_ils=round(START_ILS + sum(t["pnl_ils"] for t in allt), 2),
                          win_rate_pct=round(100 * sum(t["ret_pct"] > 0 for t in allt) / len(allt), 1) if allt else None,
                          long_trades=len(longs), long_pnl_ils=round(sum(t["pnl_ils"] for t in longs), 2))
    write_json(_path(home), doc, indent=None)


def morning_alert(rows: List[dict]) -> Optional[tuple]:
    big = [r for r in rows if abs(r["expected_gap_pct"]) >= THRESHOLD][:6]
    lines = [f"{r['name']}: אם נפתחת מתחת ₪{r['buy_below']:,.2f} → קונים בפתיחה" for r in rows[:6]]
    body = "\n".join(lines) + "\nמוכרים בסגירה (17:25). מחיר צפוי לפי ניו יורק אתמול בערב."
    title = "🇮🇱 תל אביב — תוכנית לפתיחה" + (f" · {len(big)} עם פער צפוי" if big else "")
    return title, body
