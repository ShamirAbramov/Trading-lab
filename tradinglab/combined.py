"""The combined long-term book: half momentum, half calm (low-volatility) stocks, rebalanced monthly. Paper money.

Why a blend (experiments/combo.py, 10 years, real data, net of costs; survivorship bias applies to all lines):
    momentum alone        +21.9%/yr   max drawdown -40%   worst 12 months -26%
    calm stocks alone     +10.4%/yr   max drawdown -21%   worst 12 months -10%
    S&P 500               +14.6%/yr   max drawdown -24%   worst 12 months -18%
    50/50 blend           +17.4%/yr   max drawdown -20%   worst 12 months -10%   <- this book
The two sleeves zig-zag differently (monthly correlation +0.39), so the blend keeps most of momentum's return
with about half of its worst drop. One multi-factor score and a trend switch were tested too and did worse.
"""
from __future__ import annotations

import os
from statistics import pstdev
from typing import Dict, Iterable, List

from . import momentum
from .core import calendar as cal
from .core.io import read_json, write_json

START_ILS = 20000.0
COST = 0.002
W_MOM, W_LOW = 0.5, 0.5
N_MOM, N_LOW = 20, 30
RULE = 1


def _path(home):
    return os.path.join(home, "combined_book.json")


def calm(daily: Dict[str, object], members: Iterable[str], n: int = N_LOW) -> List[dict]:
    """The n S&P 500 stocks with the lowest 1-year daily volatility (liquid, >= $5)."""
    rows = []
    for sym in members:
        b = getattr(daily.get(sym), "bars", None) or []
        if len(b) < 253 or sym in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        c = [x.close for x in b[-253:]]
        if c[-1] < 5 or sum(x.close * x.volume for x in b[-20:]) / 20 < 5e6:
            continue
        r = [c[i] / c[i - 1] - 1 for i in range(1, len(c)) if c[i - 1] > 0]
        v = pstdev(r) * 252 ** 0.5 if len(r) > 200 else None
        if v:
            rows.append(dict(symbol=sym, price=round(c[-1], 4), vol_ann=round(100 * v, 1),
                             ret12=round(100 * (c[-1] / c[0] - 1), 1)))
    rows.sort(key=lambda r: r["vol_ann"])
    return rows[:n]


def targets(daily, members) -> Dict[str, dict]:
    """{symbol: {weight, sleeve, price}} — a stock in both sleeves gets both weights."""
    mom = momentum.rank(daily, N_MOM)
    low = calm(daily, members)
    out: Dict[str, dict] = {}
    for r in mom:
        out[r["symbol"]] = dict(weight=W_MOM / len(mom), sleeve="מומנטום", price=r["price"])
    for r in low:
        if r["symbol"] in out:
            out[r["symbol"]]["weight"] += W_LOW / len(low)
            out[r["symbol"]]["sleeve"] = "מומנטום + רגועה"
        else:
            out[r["symbol"]] = dict(weight=W_LOW / len(low), sleeve="רגועה", price=r["price"])
    return out if len(mom) >= N_MOM // 2 and len(low) >= N_LOW // 2 else {}


def update(home: str, daily: Dict[str, object], members: Iterable[str], now) -> dict:
    """Mark to market every scan; rebalance on the first scan of a new month (or at the start)."""
    members = list(members)
    doc = read_json(_path(home)) or {}
    month = now.astimezone(cal.ET).strftime("%Y-%m")
    today = now.astimezone(cal.ET).date().isoformat()
    last = {s: getattr(daily.get(s), "bars", [None])[-1].close for s in daily if getattr(daily.get(s), "bars", None)}
    spy = last.get("SPY")
    if doc and doc.get("rule") != RULE:
        doc = {}
    if not doc:
        doc = dict(rule=RULE, start=today, start_ils=START_ILS, cash=START_ILS, holdings={}, month=None, spy_start=spy,
                   history=[], rebalances=[])
    for s, h in doc["holdings"].items():
        h["last"] = last.get(s, h["last"])
    equity = doc["cash"] + sum(h["shares"] * h["last"] for h in doc["holdings"].values())
    if doc.get("month") != month:
        tg = targets(daily, members)
        if tg:
            old = doc["holdings"]
            cur_w = {s: h["shares"] * h["last"] / equity for s, h in old.items()} if equity else {}
            turnover = sum(abs(tg.get(s, {}).get("weight", 0) - cur_w.get(s, 0)) for s in set(tg) | set(cur_w)) / 2
            if not old:
                turnover = 1.0
            equity *= 1 - COST * turnover
            doc["holdings"] = {s: dict(shares=equity * t["weight"] / t["price"], entry=old.get(s, {}).get("entry", t["price"]),
                                       last=t["price"], sleeve=t["sleeve"], weight=round(t["weight"], 4),
                                       since=old.get(s, {}).get("since", today)) for s, t in tg.items()}
            doc["cash"] = 0.0
            doc["month"] = month
            doc["rebalances"] = (doc["rebalances"] + [dict(day=today, bought=sorted(set(tg) - set(old)),
                                                           sold=sorted(set(old) - set(tg)), turnover=round(turnover, 2))])[-24:]
    spy_chg = 100 * (spy / doc["spy_start"] - 1) if spy and doc.get("spy_start") else None
    doc["history"] = ([h for h in doc["history"] if h["day"] != today] +
                      [dict(day=today, equity=round(equity, 2), spy_pct=None if spy_chg is None else round(spy_chg, 2))])[-400:]
    peak, mdd = 0.0, 0.0
    for h in doc["history"]:
        peak = max(peak, h["equity"])
        mdd = min(mdd, h["equity"] / peak - 1)
    sleeves: Dict[str, float] = {}
    for h in doc["holdings"].values():
        for part in h["sleeve"].split(" + "):
            sleeves[part] = sleeves.get(part, 0.0) + h["shares"] * h["last"] / (len(h["sleeve"].split(" + ")) or 1)
    doc.update(updated=now.isoformat(), equity=round(equity, 2), ret_pct=round(100 * (equity / doc["start_ils"] - 1), 2),
               spy_pct=None if spy_chg is None else round(spy_chg, 2), max_dd_pct=round(100 * mdd, 2),
               sleeves={k: round(v, 2) for k, v in sleeves.items()})
    write_json(_path(home), doc, indent=None)
    return doc
