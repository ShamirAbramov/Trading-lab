"""Forward (virtual) record of the daily-bar rules, once per New York session after the close. Record-only.

Swings (tradinglab/strategylab/swing.py, research: experiments/strategylab_swing2.py): every entry signal on
today's close is written down with its planned fill (tomorrow's open); on later days each open record is resolved
with each exit (5%, 7.5%, 10% target or the trailing stop) from the daily bars that followed, exactly as in the
research. Monthly 12-1 momentum (research: experiments/strategylab_lowturn.py, the only family that beat SPY in both
research periods, not yet significant): on each month's last session the 20 stocks of the day's list with the best
return from 252 to 21 sessions ago are recorded as held from the next open; at the next month end the record's
return (next open -> this close, 0.25% round trip) is written. The live list is ~250 liquid names, not the research
universe of ~1,900, so the record is the same rule on a smaller list. Indices (research: experiments/strategylab_index.py): the position of every rule on TA-125, TA-35, TA-90,
S&P 500, SPY and QQQ after today's close, and whether it changed.

Files: lab/strategy_track_daily/DAY.json (today's signals, trades resolved today, index states),
lab/strategy_track_daily/open.json (records still open) and lab/strategy_track_daily.json (running totals).
Nothing here trades or changes a paper account."""
from __future__ import annotations

import os
import time
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np

from ..core.io import read_json, write_json
from . import swing

INDICES = ("^TA125.TA", "TA35.TA", "TA90.TA", "^GSPC", "SPY", "QQQ")
COST = 0.0025                     # round trip, as in the research


def arrays(bars, day: date) -> Optional[dict]:
    """Daily bars up to `day`. A daily bar's date is its own (exchange-local) date: converting a Tel Aviv midnight
    to New York time would move it to the day before."""
    rows = [b for b in (bars or []) if b.time.date() <= day] if bars else []
    if len(rows) < 60:
        return None
    return dict(d=np.array([np.datetime64(b.time.date()) for b in rows]),
                o=np.array([b.open for b in rows], float), h=np.array([b.high for b in rows], float),
                l=np.array([b.low for b in rows], float), c=np.array([b.close for b in rows], float),
                v=np.array([b.volume or 0 for b in rows], float))


def run(home: str, provider, day: date, symbols: List[str], now_iso: str, budget_sec: float = 240.0,
        max_attempts: int = 6, roster_digest: Optional[str] = None) -> dict:
    t0 = time.time()
    d_dir = os.path.join(home, "strategy_track_daily")
    os.makedirs(d_dir, exist_ok=True)
    out_p = os.path.join(d_dir, f"{day.isoformat()}.json")
    if os.path.exists(out_p):
        return dict(skipped="done today")
    part_p = os.path.join(d_dir, f"{day.isoformat()}.partial.json")
    old = read_json(part_p)
    if old is not None and old.get("roster_digest") != roster_digest:
        return dict(skipped="partial roster mismatch")
    part = old or dict(done=[], signals=[], closed=[], missing=0, attempts=0, indices={}, roster_digest=roster_digest)
    part["attempts"] += 1
    open_p = os.path.join(d_dir, "open.json")
    opened = read_json(open_p) or dict(trades=[])
    summ_p = os.path.join(home, "strategy_track_daily.json")
    summ0 = read_json(summ_p) or {}
    mom_open = (summ0.get("momentum") or {}).get("open")          # holdings decided at the last month end
    nxt = np.busday_offset(np.datetime64(day, "D"), 1, roll="forward")
    month_end = nxt.astype("datetime64[M]") != np.datetime64(day, "M")
    part.setdefault("mom_scores", {})
    part.setdefault("mom_rets", {})
    todo = list(dict.fromkeys(list(symbols) + [t["symbol"] for t in opened["trades"]] +
                              (list(mom_open["symbols"]) if mom_open and month_end else [])))

    def get(sym, days=500):
        try:
            return arrays(provider.daily(sym, day - timedelta(days=days), day + timedelta(days=1)).bars, day)
        except Exception:
            return None

    for sym in INDICES:
        if sym in part["indices"]:
            continue
        b = get(sym, 900)
        if b is None or len(b["c"]) < 260:
            part["indices"][sym] = dict(missing=True)
            continue
        st = {}
        for rule in swing.INDEX_RULES:
            p = swing.index_position(b["d"], b["c"], rule)
            st[rule] = dict(position=int(p[-1]), changed=bool(p[-1] != p[-2]))
        part["indices"][sym] = dict(day=str(b["d"][-1]), close=round(float(b["c"][-1]), 2), rules=st)
    still_open = []
    for sym in todo:
        if sym in part["done"]:
            continue
        if part["done"] and time.time() - t0 > budget_sec and part["attempts"] < max_attempts:
            write_json(part_p, part)
            return dict(partial=len(part["done"]), of=len(todo), attempts=part["attempts"])
        part["done"].append(sym)
        b = get(sym)
        if b is None:
            part["missing"] += 1
            continue
        if month_end and str(b["d"][-1]) == day.isoformat():
            if sym in symbols and len(b["c"]) > 252 and b["c"][-1] >= 5 and np.mean((b["c"] * b["v"])[-20:]) >= 20e6:
                part["mom_scores"][sym] = float(b["c"][-22] / b["c"][-253] - 1)
            if mom_open and sym in mom_open["symbols"]:
                f = int(np.searchsorted(b["d"], np.datetime64(mom_open["decided"]), side="right"))
                if f < len(b["c"]):
                    part["mom_rets"][sym] = float(b["c"][-1] / b["o"][f] - 1)
        mine = [t for t in opened["trades"] if t["symbol"] == sym]
        for t in mine:                                    # resolve records from earlier days
            f = int(np.searchsorted(b["d"], np.datetime64(t["signal_day"]), side="right"))
            if f >= len(b["c"]):
                continue
            r = swing.resolve(b["o"], b["h"], b["l"], b["c"], f, t["atr"], t["exit"])
            if r is None:
                continue
            part["closed"].append(dict(t, fill_day=str(b["d"][f]), fill=round(float(b["o"][f]), 4),
                                       exit_day=str(b["d"][r["exit"]]), why=r["why"], ret=round(float(r["ret"]), 5)))
        if sym not in symbols or str(b["d"][-1]) != day.isoformat():
            continue                                      # no bar for today: no new signal from stale data
        sig, atr, dv = swing.signals(b["o"], b["h"], b["l"], b["c"], b["v"])
        for e in swing.ENTRIES:
            if sig[e][-1]:
                part["signals"].append(dict(symbol=sym, entry=e, entry_he=swing.ENTRY_HE[e], signal_day=day.isoformat(),
                                            close=round(float(b["c"][-1]), 4), atr=round(float(atr[-1]), 4),
                                            stop_pct=round(100 * swing.stop_distance(atr[-1], b["c"][-1]), 2)))
    closed_keys = {(t["symbol"], t["entry"], t["exit"], t["signal_day"]) for t in part["closed"]}
    for t in opened["trades"]:
        if (t["symbol"], t["entry"], t["exit"], t["signal_day"]) not in closed_keys:
            still_open.append(t)
    for s in part["signals"]:
        for xn in swing.EXITS:
            still_open.append(dict(symbol=s["symbol"], entry=s["entry"], exit=xn, signal_day=s["signal_day"], atr=s["atr"]))
    doc = dict(day=day.isoformat(), created=now_iso, symbols=len(todo), done=len(part["done"]), missing=part["missing"],
               roster_digest=roster_digest, universe_status="FROZEN_PREOPEN" if roster_digest else "UNVERIFIED_UNIVERSE",
               signals=part["signals"], closed=part["closed"], indices=part["indices"],
               note="רישום בלבד: סווינג של כמה ימים וכללי מדדים, אותם כללים כמו במחקר, אחרי הסגירה")
    write_json(out_p, doc)
    write_json(open_p, dict(trades=still_open, updated=now_iso))
    if os.path.exists(part_p):
        os.remove(part_p)
    summ = summ0 or dict(days=[], by_rule={}, indices={})
    if month_end:
        mom = summ.setdefault("momentum", dict(months=[], open=None))
        if mom_open and mom_open.get("decided") != day.isoformat():
            rets = [part["mom_rets"][x] for x in mom_open["symbols"] if x in part["mom_rets"]]
            if rets:
                mom["months"].append(dict(decided=mom_open["decided"], closed=day.isoformat(), n=len(rets),
                                          ret_pct=round(100 * (float(np.mean(rets)) - COST), 2)))
        top = sorted(part["mom_scores"], key=lambda k: -part["mom_scores"][k])[:20]
        if top:
            mom["open"] = dict(decided=day.isoformat(), symbols=top,
                               scores={k: round(100 * part["mom_scores"][k], 1) for k in top})
    if day.isoformat() not in summ["days"]:
        summ["days"].append(day.isoformat())
        for t in part["closed"]:
            c = summ["by_rule"].setdefault(f"{t['entry']}:{t['exit']}", dict(n=0, sum_net=0.0, wins=0, targets=0))
            net = t["ret"] - COST
            c["n"] += 1
            c["sum_net"] = round(c["sum_net"] + net, 5)
            c["wins"] += int(net > 0)
            c["targets"] += int(t["why"] == "target")
        for sym, x in part["indices"].items():
            if x.get("rules"):
                h = summ["indices"].setdefault(sym, [])
                if not h or h[-1]["day"] != x["day"]:
                    h.append(dict(day=x["day"], close=x["close"], **{r: v["position"] for r, v in x["rules"].items()}))
                    del h[:-260]
    summ["open"] = len(still_open)
    summ["updated"] = now_iso
    write_json(summ_p, summ)
    return dict(new_signals=len(part["signals"]), closed=len(part["closed"]), open=len(still_open),
                missing=part["missing"], indices=sum(1 for x in part["indices"].values() if x.get("rules")))
