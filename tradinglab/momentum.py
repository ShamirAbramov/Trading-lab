"""Monthly cross-sectional momentum book — the one approach that beat the S&P 500 in BOTH halves of a
10-year test (experiments/xs_momentum.py: top 20, volatility-adjusted, whole liquid market: ~35%/yr vs 13%,
max drawdown -33%; survivorship bias makes that an upper bound).

Rule (identical to the test): at the first scan of each new month, rank liquid stocks by the 12-month return
excluding the last month, divided by 6-month daily volatility; hold the top 20 equally weighted for a month.
Paper only: fills at the latest close, 0.2% cost per unit of turnover. Tracked daily against SPY.
"""
from __future__ import annotations

import math
import os
from statistics import pstdev
from typing import Dict, List

from .core import calendar as cal
from .core.io import read_json, write_json

TOP_N = 20
COST = 0.002
START_ILS = 20000.0
MIN_PRICE = 5.0
MIN_DOLLAR_VOL = 5e6
MIN_VOL_ANN = 0.15       # below this a stock is not trending, it is frozen (e.g. a pending takeover at a fixed price)
MIN_VOL_1M_ANN = 0.08    # same check on the last month alone: a deal announced recently freezes the price
RULE = 2                 # bump when the ranking rule changes: the book restarts cleanly under the new rule


def rank(daily: Dict[str, object], n: int = TOP_N) -> List[dict]:
    rows = []
    for sym, s in daily.items():
        b = getattr(s, "bars", None) or []
        if len(b) < 253 or sym in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        c = [x.close for x in b]
        if c[-1] < MIN_PRICE or sum(x.close * x.volume for x in b[-20:]) / 20 < MIN_DOLLAR_VOL:
            continue
        r121 = c[-22] / c[-253] - 1 if c[-253] > 0 else None
        rets = [c[i] / c[i - 1] - 1 for i in range(len(c) - 126, len(c)) if c[i - 1] > 0]
        vol = pstdev(rets) if len(rets) > 60 else None
        if r121 is None or not vol:
            continue
        rets1m = rets[-20:]
        vol1m = pstdev(rets1m) if len(rets1m) >= 15 else 0.0
        if vol * math.sqrt(252) < MIN_VOL_ANN or vol1m * math.sqrt(252) < MIN_VOL_1M_ANN:
            continue   # a frozen price would get a huge return/volatility score without any real momentum
        rows.append(dict(symbol=sym, ret12_1=round(100 * r121, 1), vol_ann=round(100 * vol * math.sqrt(252), 1),
                         score=round(r121 / vol, 2), price=round(c[-1], 2), ret1m=round(100 * (c[-1] / c[-22] - 1), 1)))
    rows.sort(key=lambda r: -r["score"])
    return rows[:n]


def _path(home):
    return os.path.join(home, "momentum_book.json")


def update(home: str, daily: Dict[str, object], now) -> dict:
    """Mark to market every scan; rebalance at the first scan of a new month (or at start)."""
    doc = read_json(_path(home)) or {}
    month = now.astimezone(cal.ET).strftime("%Y-%m")
    today = now.astimezone(cal.ET).date().isoformat()
    last = {s: getattr(daily.get(s), "bars", [None])[-1].close for s in daily if getattr(daily.get(s), "bars", None)}
    spy = last.get("SPY")
    if doc and doc.get("rule") != RULE:
        doc = {}   # ranking rule changed: restart the paper book instead of mixing two rules in one record
    if not doc:
        doc = dict(rule=RULE, start=today, start_ils=START_ILS, cash=START_ILS, holdings={}, month=None, spy_start=spy,
                   history=[], rebalances=[])
    equity = doc["cash"] + sum(h["shares"] * last.get(s, h["last"]) for s, h in doc["holdings"].items())
    for s, h in doc["holdings"].items():
        h["last"] = last.get(s, h["last"])
    leaders = rank(daily)
    if doc.get("month") != month and len(leaders) >= TOP_N // 2:
        new = {r["symbol"] for r in leaders}
        old = set(doc["holdings"])
        turnover = len(new ^ old) / TOP_N
        equity_after = equity * (1 - COST * turnover)
        per = equity_after / len(leaders)
        doc["holdings"] = {r["symbol"]: dict(shares=per / r["price"], entry=r["price"], last=r["price"],
                                             since=today if r["symbol"] not in old else doc["holdings"][r["symbol"]].get("since", today))
                           for r in leaders}
        doc["cash"] = 0.0
        doc["month"] = month
        doc["rebalances"].append(dict(day=today, bought=sorted(new - old), sold=sorted(old - new), turnover=round(turnover, 2)))
        doc["rebalances"] = doc["rebalances"][-24:]
        equity = equity_after
    spy_chg = 100 * (spy / doc["spy_start"] - 1) if spy and doc.get("spy_start") else None
    hist = [h for h in doc["history"] if h["day"] != today] + [dict(day=today, equity=round(equity, 2),
                                                                     spy_pct=None if spy_chg is None else round(spy_chg, 2))]
    doc["history"] = hist[-400:]
    peak, mdd = 0.0, 0.0
    for h in doc["history"]:
        peak = max(peak, h["equity"])
        mdd = min(mdd, h["equity"] / peak - 1)
    doc.update(updated=now.isoformat(), equity=round(equity, 2), ret_pct=round(100 * (equity / doc["start_ils"] - 1), 2),
               spy_pct=None if spy_chg is None else round(spy_chg, 2), max_dd_pct=round(100 * mdd, 2), leaders=leaders)
    write_json(_path(home), doc, indent=None)
    return doc
