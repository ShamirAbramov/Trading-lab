"""Forward (virtual) record of every strategy, run once per New York session after the close.

Why after the close: the strategies need today's 1-minute bars plus 5-minute bars of the previous days, and the
execution simulator is causal (a signal at minute t is filled at minute t+1 and only later bars decide the exit), so
running it on the finished day gives the same trades as a real-time paper run on the same bars, without adding
load to the 30-second live loop. Differences vs real time are data latency and bar revisions, stated in the app.

Data: Yahoo 5-minute bars (59 days, previous days) and 1-minute bars (today). Previous days are expanded to the
1-minute grid so that every 5-minute feature is identical to the research run; 1-minute features exist only today.
Pre-market data is not requested -> Gap-and-Go and the pre-market-high breakout give no signal (missing data never
counts as a passed condition). Results go to lab/strategy_track/DAY.json and are summed per strategy in
lab/strategy_track.json; the lifecycle registry reads them for the virtual stage. Nothing here trades real money."""
from __future__ import annotations

import os
from datetime import date
from typing import Dict, List, Optional

import numpy as np

from ..core import calendar as cal
from ..core.io import read_json, write_json
from . import execution as ex
from . import features as feat
from . import phase as ph
from . import strategies as st
from .data import N_MIN, OPEN_MIN, StockDays

SIDS = [s["id"] for s in st.SPECS]


def from_bars(sym: str, bars5, bars1, day: date) -> Optional[StockDays]:
    """Previous days from 5-minute bars (each bar's OHLC on its first minute, the close carried over the other four
    with zero volume: aggregating back to 5 minutes gives the same bar), today from 1-minute bars."""
    rows: Dict[date, dict] = {}
    target_session = cal.session(day)
    if not target_session or int((target_session[1]-target_session[0]).total_seconds()/60) != N_MIN:
        return None  # fixed-length execution simulator does not support a shortened target session
    for kind, bars in ((5, bars5 or []), (1, bars1 or [])):
        for b in bars:
            if getattr(b.time, "utcoffset", lambda: None)() is None:
                continue
            t = cal.to_et(b.time)
            d = t.date()
            if (kind == 5 and d >= day) or (kind == 1 and d != day):
                continue
            session = cal.session(d)
            if not session or not session[0] <= t < session[1]:
                continue
            m = t.hour * 60 + t.minute - OPEN_MIN
            if t.second or t.microsecond or not 0 <= m < N_MIN or m % kind:
                continue
            vals = (b.open,b.high,b.low,b.close,b.volume)
            if not all(np.isfinite(x) for x in vals) or not (0 < b.low <= min(b.open,b.close) <= max(b.open,b.close) <= b.high and b.volume >= 0):
                continue
            r = rows.setdefault(d, dict(bars={}, step=kind, conflicts=set()))
            if m in r["bars"] and r["bars"][m] != vals:
                r["conflicts"].add(m)
            r["bars"][m] = vals
    current = rows.get(day)
    if not current or current["conflicts"] or set(current["bars"]) != set(range(N_MIN)):
        return None  # no missing or invented executable minute
    days = sorted(rows)
    D = len(days)
    A = {k: np.full((D,N_MIN),np.nan) for k in "OHLC"}
    V = np.zeros((D,N_MIN))
    observed = np.zeros((D,N_MIN),dtype=bool)
    for i,d in enumerate(days):
        r=rows[d]
        last=np.nan
        for m in range(N_MIN):
            vals=r["bars"].get(m)
            if vals is not None and m not in r["conflicts"]:
                for k,v in zip("OHLC",vals[:4]):
                    A[k][i,m]=v
                V[i,m]=vals[4]
                last=vals[3]
                # Complete *5-minute aggregate* history is known, not five observed historic minute trades.
                # Only the target has exact one-minute observations and is eligible for replay.
                observed[i,m:min(m+r["step"],N_MIN)]=True
            else:
                for k in "OHLC":
                    A[k][i,m]=last  # no borrowing the first future print
    dates=np.array([np.datetime64(d.isoformat()) for d in days],dtype="datetime64[D]")
    nan=np.full(D,np.nan)
    return StockDays(sym,dates,A["O"],A["H"],A["L"],A["C"],V,nan.copy(),np.zeros(D),nan.copy(),
                     observed.mean(axis=1),source="yahoo:5m-history/1m-target",
                     opening_complete=observed[:,:5].all(axis=1),observed=observed)


def day_signals(sd: StockDays, spy: StockDays, qqq: StockDays, fee_rt: float = ex.FEE_RT) -> List[dict]:
    """Every strategy's signal today (the last row) and its outcome under every entry/exit method."""
    f = feat.build(sd, spy, qqq)
    d = sd.n - 1
    if sd.observed is None or not sd.observed[d].all():
        return []
    if not (np.nan_to_num(f["pc"][d]) >= 5 and np.nan_to_num(f["adv20"][d]) >= 20e6 and np.isfinite(f["atr5"][d])
            and d >= 1 and sd.quality[d - 1] >= 0.9):
        return []
    m1 = st.minute_arrays(sd, f)
    P = ph.classify(f)
    out = []
    sigs = st.run_all(f, m1)
    for sid in SIDS:
        s = sigs[sid]
        if s["sig"][d] < 0 or not np.isfinite(s["stop"][d]):
            continue
        side = st.BY_ID[sid]["side"]
        sig = np.array([s["sig"][d]])
        lv = np.array([side * (s["level"][d] if np.ndim(s["level"]) else s["level"])])
        sp = np.array([side * s["stop"][d]])
        g = ex.gather(m1, f, np.array([d]), np.array([side]))
        fill = ex.entry_fill(g, sig, lv, sp, "break")
        row = dict(strategy=sid, side=side, signal_min=int(sig[0]), stop=float(s["stop"][d]),
                   level=float(s["level"][d]) if np.ndim(s["level"]) else float(s["level"]),
                   phase=int(P[d, max(0, (int(sig[0]) + 1) // 5 - 1)]), results={})
        for xn in ex.EXITS:
            r = ex.simulate(g, fill, sp, lv, xn)
            if r["valid"][0]:
                row["results"]["b:" + xn] = dict(R=round(float(ex.r_multiple(r["ret"], r["risk"], fee_rt)[0]), 4),
                                                 ret_pct=round(100 * float(r["ret"][0]), 3), exit=str(r["reason"][0]),
                                                 fill_min=int(r["fill_min"][0]), exit_min=int(r["exit_min"][0]),
                                                 risk_pct=round(100 * float(r["risk"][0]), 3))
        for en in ex.ENTRIES:
            if en == "break":
                continue
            fl = ex.entry_fill(g, sig, lv, sp, en)
            r = ex.simulate(g, fl, sp, lv, "fixed2r")
            if r["valid"][0]:
                row["results"]["e:" + en] = dict(R=round(float(ex.r_multiple(r["ret"], r["risk"], fee_rt)[0]), 4),
                                                 exit=str(r["reason"][0]), fill_min=int(r["fill_min"][0]))
        if row["results"]:
            out.append(row)
    return out


def run(home: str, yp, day: date, symbols: List[str], now_iso: str, budget_sec: float = 480.0,
        max_attempts: int = 6, roster_digest: Optional[str] = None) -> dict:
    """Process symbols until the time budget is used, keep the progress in DAY.partial.json and finish on a later
    pass (the live loop calls again every 2 minutes), so the loop is never blocked for long. After max_attempts
    passes the day is closed with what was done, so a broken data source does not retry all night."""
    import time
    t0 = time.time()
    d_dir = os.path.join(home, "strategy_track")
    os.makedirs(d_dir, exist_ok=True)
    part_p = os.path.join(d_dir, f"{day.isoformat()}.partial.json")
    out_p = os.path.join(d_dir, f"{day.isoformat()}.json")
    if os.path.exists(out_p):
        return dict(skipped="done today")
    old = read_json(part_p)
    if old is not None and old.get("roster_digest") != roster_digest:
        return dict(skipped="partial roster mismatch")
    part = old or dict(done=[], rows=[], missing=0, attempts=0, roster_digest=roster_digest)
    expected_count = len(symbols)
    from . import forward_universe
    engine = forward_universe.engine_digest()
    versions = forward_universe.strategy_versions(home)
    if old is not None and roster_digest and (old.get("engine_digest") != engine or old.get("strategy_versions") != versions):
        return dict(skipped="partial engine/version mismatch")
    part.update(engine_digest=engine,strategy_versions=versions)
    part["attempts"] += 1

    def get(sym):
        try:
            s5 = yp.intraday(sym, "5m", 59)
            s1 = yp.intraday(sym, "1m", 2)
            if getattr(s5,"synthetic",False) or getattr(s1,"synthetic",False):
                return None
            return from_bars(sym, s5.bars, s1.bars, day)
        except Exception:
            return None
    spy, qqq = get("SPY"), get("QQQ")
    if spy is None or qqq is None:
        write_json(part_p, part)
        if part["attempts"] < max_attempts:
            return dict(skipped="no SPY/QQQ bars", attempts=part["attempts"])
        part["missing"] = expected_count
        symbols = []
    did = 0
    for sym in symbols:
        if sym in part["done"]:
            continue
        if did and time.time() - t0 > budget_sec and part["attempts"] < max_attempts:
            write_json(part_p, part)
            return dict(partial=len(part["done"]), of=len(symbols), attempts=part["attempts"])
        sd = get(sym)
        did += 1
        part["done"].append(sym)
        if sd is None:
            part["missing"] += 1
            continue
        try:
            for r in day_signals(sd, spy, qqq):
                r["symbol"] = sym
                part["rows"].append(r)
        except Exception:
            part["missing"] += 1
    rows, missing = part["rows"], part["missing"]
    doc = dict(day=day.isoformat(), created=now_iso, symbols=expected_count, done=len(part["done"]), missing=missing,
               roster_digest=roster_digest, universe_status="FROZEN_PREOPEN" if roster_digest else "UNVERIFIED_UNIVERSE",
               engine_digest=engine,strategy_versions=versions,
               coverage_complete=(len(part["done"])==expected_count and missing==0 and spy is not None and qqq is not None),
               signals=rows, note="רישום בלבד: אותם כללים כמו במחקר, מחושב אחרי הסגירה על נרות הדקה של היום")
    write_json(out_p, doc)
    if os.path.exists(part_p):
        os.remove(part_p)
    summ = read_json(os.path.join(home, "strategy_track.json")) or dict(days=[], by_strategy={})
    if day.isoformat() not in summ["days"]:
        summ["days"].append(day.isoformat())
        for r in rows:
            b = summ["by_strategy"].setdefault(r["strategy"], {})
            for cfg, x in r["results"].items():
                c = b.setdefault(cfg, dict(n=0, sum_r=0.0, wins=0, rs=[]))
                c["n"] += 1
                c["sum_r"] = round(c["sum_r"] + x["R"], 4)
                c["wins"] += int(x["R"] > 0)
                c["rs"] = (c["rs"] + [x["R"]])[-200:]
    summ["updated"] = now_iso
    write_json(os.path.join(home, "strategy_track.json"), summ)
    return dict(day=day.isoformat(), signals=len(rows), missing=missing)
