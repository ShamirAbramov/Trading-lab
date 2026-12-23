"""Strategy registry: one written formula per strategy, implemented on point-in-time features.

Every strategy returns, per day, at most one signal: (sig_min, level, stop)
  sig_min  index of the LAST 1-minute bar of the signal bar (the signal is known when that minute closes);
           the earliest fill is the open of minute sig_min + 1. -1 = no signal that day.
  level    the price level the setup is about (broken high, reclaimed VWAP ...), used by entry/exit methods
  stop     the structural stop (where the idea is wrong). Execution never moves it further away.
Notation (5-minute bars j = 0..77, bar j closes at 09:30 + 5(j+1)): O0 open of the day, PC previous close,
C/H/L/V bar close/high/low/volume, VWAP session VWAP at the bar's close, HOD_prev high of the day before bar j,
ATR5 average 5-minute true range of the previous 10 days, ATRd 14-day daily ATR (previous days),
RVOLcum cumulative volume vs the same time on the previous 10 days, RVOLbar this bar's volume vs the same bar on the
previous 10 days, RS = (C/O0-1) - (QQQ C/O0-1). Missing values never pass a condition.

Existing strategies are mapped here, not duplicated (column `existing`). Parameters are the literature/guide
starting points; research decides whether any survives costs."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np

from .features import NB

S = Dict[str, np.ndarray]


def _first(cond: np.ndarray, jmin: int = 0, jmax: int = NB - 1) -> np.ndarray:
    c = np.zeros_like(cond, dtype=bool)
    c[:, jmin:jmax + 1] = np.nan_to_num(cond[:, jmin:jmax + 1], nan=0).astype(bool)
    has = c.any(axis=1)
    return np.where(has, c.argmax(axis=1), -1)


def _take(a: np.ndarray, j: np.ndarray) -> np.ndarray:
    out = np.full(len(j), np.nan)
    ok = j >= 0
    if a.ndim == 1:
        out[ok] = a[ok]
    else:
        out[ok] = a[np.where(ok)[0], j[ok]]
    return out


def _out5(j: np.ndarray, level: np.ndarray, stop: np.ndarray) -> S:
    return dict(sig=np.where(j >= 0, 5 * j + 4, -1), level=level, stop=stop)


def _gt(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a > b, nan=0).astype(bool)


def _ge(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a >= b, nan=0).astype(bool)


def _lt(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a < b, nan=0).astype(bool)


def _le(a, b):
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(a <= b, nan=0).astype(bool)


def col(a):
    return a[:, None]


# ---------------------------------------------------------------- opening momentum
def orb(k: int):
    def fn(f: S, m1: S) -> S:
        H1, L1, C1 = m1["H"], m1["L"], m1["C"]
        D = H1.shape[0]
        orh, orl = H1[:, :k].max(1), L1[:, :k].min(1)
        width = orh - orl
        ok_w = _ge(width, 0.05 * f["atr_d"]) & _le(width, 1.0 * f["atr_d"])
        t = np.arange(390)[None, :]
        cond = _gt(C1, col(orh)) & _gt(C1, m1["vwap1"]) & (t >= k) & (t < 120) & col(ok_w)
        has = cond.any(1)
        sig = np.where(has, cond.argmax(1), -1)
        return dict(sig=sig, level=orh, stop=orl)
    return fn


def gap_go(f: S, m1: S) -> S:
    H1, L1, C1 = m1["H"], m1["L"], m1["C"]
    level = np.fmax(f["pm_high"], H1[:, 0])
    level = np.where(np.isfinite(f["pm_high"]), level, np.nan)         # no pre-market data -> no signal
    t = np.arange(390)[None, :]
    cond = _gt(C1, col(level)) & (t >= 1) & (t < 15) & col(_ge(f["gap"], 0.04))
    sig = np.where(cond.any(1), cond.argmax(1), -1)
    lowc = np.minimum.accumulate(L1, axis=1)
    stop = np.where(sig >= 0, lowc[np.arange(len(sig)), np.maximum(sig, 0)], np.nan)
    return dict(sig=sig, level=level, stop=stop)


def pm_high_break(f: S, m1: S) -> S:
    g = f["gap"]
    cond = (_gt(f["C5"], col(f["pm_high"])) & _gt(f["C5"], f["vwap5"]) & _ge(f["rvol_cum"], 1.5)
            & col(_ge(g, 0.01) & _lt(g, 0.04)))
    j = _first(cond, 0, 23)
    return _out5(j, f["pm_high"], _take(f["lo6"], j))


def first_pullback(f: S, m1: S) -> S:
    """Push >= 2% above the open in the first 30 min, a dip retracing 20-60% of the push that keeps closing above
    VWAP, then a 5m close above the previous bar's high, by 60 min. Stop: the dip low."""
    O0, H5, L5, C5, vw = f["open"], f["H5"], f["L5"], f["C5"], f["vwap5"]
    D = len(O0)
    sig = np.full(D, -1)
    stop = np.full(D, np.nan)
    level = np.full(D, np.nan)
    cand = np.where(np.isfinite(O0))[0]                 # no look-ahead prefilter (works on partial days too)
    for d in cand:
        push_hi, dip, armed = None, None, False
        for j in range(0, 12):
            h, l, c = H5[d, j], L5[d, j], C5[d, j]
            if push_hi is None:
                if j < 6 and h >= O0[d] * 1.02:
                    push_hi = h
                continue
            if not armed:
                if h > push_hi:
                    push_hi = h
                    continue
                rt = (push_hi - l) / (push_hi - O0[d])
                if c <= vw[d, j]:
                    break
                if 0.2 <= rt <= 0.6:
                    armed, dip = True, l
                continue
            dip = min(dip, l)
            if (push_hi - dip) / (push_hi - O0[d]) > 0.6 or c <= vw[d, j]:
                break
            if c > H5[d, j - 1]:
                sig[d], stop[d], level[d] = 5 * j + 4, dip, H5[d, j - 1]
                break
    return dict(sig=sig, level=level, stop=stop)


def vwap_reclaim(f: S, m1: S) -> S:
    """Gap >= 2% day; after >= 2 consecutive closes below VWAP (first 90 min) a close back above VWAP on
    RVOLbar >= 1.2. Stop: the lowest low since the first close below."""
    C5, vw, L5 = f["C5"], f["vwap5"], f["L5"]
    below = _lt(C5, vw)
    run = np.zeros_like(C5)
    for j in range(1, NB):
        run[:, j] = np.where(below[:, j - 1], run[:, j - 1] + 1, 0)
    cond = (~below) & (run >= 2) & _ge(f["rvol_bar"], 1.2) & col(_ge(f["gap"], 0.02))
    j = _first(cond, 2, 17)
    stop = np.full(len(j), np.nan)
    for d in np.where(j >= 0)[0]:
        stop[d] = L5[d, j[d] - int(run[d, j[d]]):j[d] + 1].min()
    return _out5(j, _take(vw, j), stop)


def red_to_green(f: S, m1: S) -> S:
    g = f["gap"]
    cond = _gt(f["C5"], col(f["pc"])) & _ge(f["rvol_cum"], 1.2) & col(_le(g, -0.01) & _ge(g, -0.08))
    j = _first(cond, 0, 11)
    return _out5(j, f["pc"], _take(f["lod"], j))


def gap_continuation(f: S, m1: S) -> S:
    """Gap >= 3%; at 10:00 (bar 5) the stock is above VWAP and the open, closes in the top 30% of the first-30-min
    range, and the first 30 min never filled the gap (low > PC). Stop: the first-30-min low."""
    C5 = f["C5"][:, 5]
    hi, lo = f["H5"][:, :6].max(1), f["L5"][:, :6].min(1)
    ok = (_ge(f["gap"], 0.03) & _gt(C5, f["vwap5"][:, 5]) & _gt(C5, f["open"]) & _gt(lo, f["pc"])
          & _ge((C5 - lo) / np.where(hi > lo, hi - lo, np.nan), 0.7))
    j = np.where(ok, 5, -1)
    return _out5(j, hi, lo)


# ---------------------------------------------------------------- intraday momentum
def hod_break(f: S, m1: S) -> S:
    """After 60 min: close above the previous high of day, +2% on the day, above VWAP, RVOLcum >= 1.5.
    Stop 1.5 ATR5 under the broken high (the radar's tested geometry). Existing: radar A, engine hod_breakout."""
    up = f["C5"] / col(f["pc"]) - 1
    cond = _gt(f["C5"], f["hod_prev"]) & _ge(up, 0.02) & _gt(f["C5"], f["vwap5"]) & _ge(f["rvol_cum"], 1.5)
    j = _first(cond, 11, 70)
    lvl = _take(f["hod_prev"], j)
    return _out5(j, lvl, lvl - 1.5 * f["atr5"])


def bull_flag(f: S, m1: S) -> S:
    """Pole: a rise of >= max(2%, 3 ATR5) from the lowest low of the previous 6 bars to a high, with pole volume
    above the flag's. Flag: 3-8 bars that stay under the pole high and retrace <= 50% of the pole.
    Trigger: close above the flag high, above VWAP. Stop: flag low."""
    H5, L5, C5, V5, vw, atr = f["H5"], f["L5"], f["C5"], f["V5"], f["vwap5"], f["atr5"]
    D = H5.shape[0]
    sig, lvl, stop = np.full(D, -1), np.full(D, np.nan), np.full(D, np.nan)
    rise = H5 / f["lo6"] - 1
    need = np.fmax(0.02, 3 * atr / f["C5"][:, 0])
    cand = np.where((np.nan_to_num(rise) >= col(need)).any(1) & np.isfinite(atr))[0]
    for d in cand:
        best = None                                   # earliest trigger over ALL poles (what a live robot sees first)
        for j in range(6, 70):
            if best is not None and j >= best[0]:
                break
            if not rise[d, j] >= need[d]:
                continue
            ph, pl = H5[d, j], f["lo6"][d, j]
            pv = V5[d, max(0, j - 5):j + 1].mean()
            for k in range(j + 1, min(j + 10, 71)):
                if best is not None and k >= best[0]:
                    break
                n = k - j - 1                               # flag bars before k
                if H5[d, k] > ph and n < 3:
                    break                                   # pole still extending: a later j covers it
                if n >= 3:
                    fh, fl = H5[d, j + 1:k].max(), L5[d, j + 1:k].min()
                    if fh > ph or (ph - fl) > 0.5 * (ph - pl) or V5[d, j + 1:k].mean() >= pv:
                        break
                    if C5[d, k] > fh and C5[d, k] > vw[d, k]:
                        best = (k, fh, fl)
                        break
                    if n >= 8:
                        break
        if best:
            sig[d], lvl[d], stop[d] = 5 * best[0] + 4, best[1], best[2]
    return dict(sig=sig, level=lvl, stop=stop)


def mom_continuation(f: S, m1: S) -> S:
    up = f["C5"] / col(f["pc"]) - 1
    touch = _le(np.concatenate([np.full((len(up), 1), np.nan), f["L5"][:, :-1]], 1), f["ema9"])
    prev_h = np.concatenate([np.full((len(up), 1), np.nan), f["H5"][:, :-1]], 1)
    cond = (_ge(up, 0.03) & _gt(f["C5"], f["vwap5"]) & _gt(f["ema9"], f["ema20"]) & touch & _gt(f["C5"], prev_h))
    j = _first(cond, 9, 70)
    lo2 = np.fmin(f["L5"], np.concatenate([np.full((len(up), 1), np.nan), f["L5"][:, :-1]], 1))
    return _out5(j, _take(prev_h, j), _take(lo2, j))


def vol_breakout(f: S, m1: S) -> S:
    from .features import shift_bars
    hi12p = shift_bars(f["rng12_hi"], 1)
    rngb = f["H5"] - f["L5"]
    top = _ge((f["C5"] - f["L5"]) / np.where(rngb > 0, rngb, np.nan), 0.75)
    cond = _ge(f["rvol_bar"], 3) & _gt(f["C5"], hi12p) & top
    j = _first(cond, 12, 70)
    return _out5(j, _take(hi12p, j), _take(f["L5"], j))


def vol_expansion(f: S, m1: S) -> S:
    from .features import shift_bars
    hi, lo = shift_bars(f["rng12_hi"], 1), shift_bars(f["rng12_lo"], 1)
    tight = _le(hi - lo, 2.0 * col(f["atr5"]))
    cond = tight & _ge(f["tr5"], 2 * col(f["atr5"])) & _gt(f["C5"], hi)
    j = _first(cond, 12, 70)
    return _out5(j, _take(hi, j), _take(lo, j))


def rs_breakout(f: S, m1: S) -> S:
    from .features import shift_bars
    rs = f["rs"]
    rsmax = np.fmax.accumulate(np.where(np.isfinite(rs), rs, -np.inf), axis=1)
    rs_prev_max = shift_bars(rsmax, 1)
    cond = (_ge(rs, 0.015) & _ge(rs, rs_prev_max) & _gt(f["C5"], shift_bars(f["hi6"], 1))
            & _ge(f["qqq_above"], 1))
    j = _first(cond, 6, 70)
    return _out5(j, _take(shift_bars(f["hi6"], 1), j), _take(f["lo6"], j))


def consol_breakout(f: S, m1: S) -> S:
    from .features import shift_bars
    hi, lo = shift_bars(f["rng12_hi"], 1), shift_bars(f["rng12_lo"], 1)
    up = f["C5"] / col(f["pc"]) - 1
    cond = (_le(hi - lo, 1.5 * col(f["atr5"])) & _ge(hi, f["hod_prev"] - 0.5 * col(f["atr5"])) & _gt(f["C5"], hi)
            & _ge(up, 0.01) & _gt(f["C5"], f["vwap5"]))
    j = _first(cond, 12, 70)
    return _out5(j, _take(hi, j), _take(lo, j))


def second_wave(f: S, m1: S) -> S:
    """Morning wave: HOD >= +4% over the open by 60 min. Pullback of 30-70% of the wave that keeps closing above
    VWAP. Trigger: after 60 min, a close above the morning high. Stop: the pullback low."""
    O0, H5, L5, C5, vw = f["open"], f["H5"], f["L5"], f["C5"], f["vwap5"]
    D = len(O0)
    sig, lvl, stop = np.full(D, -1), np.full(D, np.nan), np.full(D, np.nan)
    cand = np.where(_ge(H5[:, :12].max(1), O0 * 1.04))[0]
    for d in cand:
        wh = H5[d, :12].max()
        jw = int(H5[d, :12].argmax())
        low, ok = np.inf, False
        for j in range(jw + 1, 71):
            if C5[d, j] <= vw[d, j]:
                break
            low = min(low, L5[d, j])
            rt = (wh - low) / (wh - O0[d])
            if rt > 0.7:
                break
            if rt >= 0.3:
                ok = True
            if ok and j >= 12 and C5[d, j] > wh:
                sig[d], lvl[d], stop[d] = 5 * j + 4, wh, low
                break
            if H5[d, j] > wh and not ok:
                break                                   # new high without a real pullback: not a second wave
    return dict(sig=sig, level=lvl, stop=stop)


# ---------------------------------------------------------------- reversals
def _run(cond: np.ndarray) -> np.ndarray:
    run = np.zeros(cond.shape)
    for j in range(1, cond.shape[1]):
        run[:, j] = np.where(cond[:, j - 1], run[:, j - 1] + 1, 0)
    return run


def vwap_reversal_long(f: S, m1: S) -> S:
    from .features import shift_bars
    below = _lt(f["C5"], f["vwap5"])
    down = _le(shift_bars(f["ret_open"], 1), -0.02)
    cond = (~below) & (_run(below) >= 6) & down & _ge(f["rvol_bar"], 1.5)
    j = _first(cond, 8, 66)
    return _out5(j, _take(f["vwap5"], j), _take(f["lod"], j))


def vwap_reversal_short(f: S, m1: S) -> S:
    from .features import shift_bars
    above = _gt(f["C5"], f["vwap5"])
    up = _ge(shift_bars(f["ret_open"], 1), 0.02)
    cond = (~above) & (_run(above) >= 6) & up & _ge(f["rvol_bar"], 1.5)
    j = _first(cond, 8, 66)
    return _out5(j, _take(f["vwap5"], j), _take(f["hod"], j))


def failed_breakout_short(f: S, m1: S) -> S:
    from .features import shift_bars
    old = shift_bars(f["hod_prev"], 1)                 # high of day before bar j-1
    newhi = _gt(shift_bars(f["H5"], 1), old)           # bar j-1 made a new high
    up = f["C5"] / col(f["pc"]) - 1
    cond = newhi & _lt(f["C5"], old - 0.25 * col(f["atr5"])) & _ge(up, 0.02)
    j = _first(cond, 6, 66)
    return _out5(j, _take(old, j), _take(f["hod"], j))


def failed_breakdown_long(f: S, m1: S) -> S:
    from .features import shift_bars
    old = shift_bars(f["lod_prev"], 1)
    newlo = _lt(shift_bars(f["L5"], 1), old)
    dn = f["C5"] / col(f["pc"]) - 1
    cond = newlo & _gt(f["C5"], old + 0.25 * col(f["atr5"])) & _le(dn, -0.02)
    j = _first(cond, 6, 66)
    return _out5(j, _take(old, j), _take(f["lod"], j))


def gap_fade_short(f: S, m1: S) -> S:
    cond = _lt(f["C5"], col(f["L5"][:, 0])) & _lt(f["C5"], f["vwap5"]) & col(_ge(f["gap"], 0.04))
    j = _first(cond, 1, 5)
    return _out5(j, f["L5"][:, 0], _take(f["hod"], j))


def mean_reversion(f: S, m1: S) -> S:
    dev = (f["C5"] - f["vwap5"]) / col(f["atr5"])
    cond = _le(dev, -3.0) & _le(f["rsi"], 25)
    j = _first(cond, 6, 66)
    c = _take(f["C5"], j)
    return _out5(j, _take(f["vwap5"], j), c - 2 * f["atr5"])


def exhaustion_short(f: S, m1: S) -> S:
    from .features import shift_bars
    H, L, C, O = f["H5"], f["L5"], f["C5"], f["O5"]
    rng = H - L
    wick = (H - np.fmax(O, C)) / np.where(rng > 0, rng, np.nan)
    pv, pw, pl = shift_bars(f["rvol_bar"], 1), shift_bars(wick, 1), shift_bars(L, 1)
    cond = _ge(shift_bars(f["ret_open"], 1), 0.06) & _ge(pv, 3) & _ge(pw, 0.5) & _lt(C, pl)
    j = _first(cond, 3, 70)
    return _out5(j, _take(pl, j), _take(f["hod"], j))


# ---------------------------------------------------------------- registry
SPECS: List[dict] = [
    # id, family, side, fn, Hebrew title, formula (short), existing
    dict(id="orb1", family="opening", side=1, fn=orb(1), he="פריצת טווח הדקה הראשונה",
         rule="1m close > high of first 1 min, within 2h, above VWAP; range 0.05-1.0 ATRd; stop range low", existing=""),
    dict(id="orb3", family="opening", side=1, fn=orb(3), he="פריצת טווח 3 הדקות", rule="as orb1 with 3 min", existing=""),
    dict(id="orb5", family="opening", side=1, fn=orb(5), he="פריצת טווח 5 הדקות", rule="as orb1 with 5 min",
         existing="opening.orb5 (5m close)"),
    dict(id="orb10", family="opening", side=1, fn=orb(10), he="פריצת טווח 10 הדקות", rule="as orb1 with 10 min", existing=""),
    dict(id="orb15", family="opening", side=1, fn=orb(15), he="פריצת טווח 15 הדקות", rule="as orb1 with 15 min",
         existing="engine orb"),
    # owner 14.12: "פריצה בחצי שעה הראשונה ולא דק 5" (record-only, like every strategy here)
    dict(id="orb30", family="opening", side=1, fn=orb(30), he="פריצת טווח 30 הדקות הראשונות", rule="as orb1 with 30 min",
         existing=""),
    dict(id="gap_go", family="opening", side=1, fn=gap_go, he="Gap and Go",
         rule="gap>=4%; 1m close > max(PM high, first 1m high) in first 15 min; stop low so far; no PM data = no signal",
         existing="opening.gapgo, engine gap_go"),
    dict(id="pm_high", family="opening", side=1, fn=pm_high_break, he="פריצת שיא טרום המסחר",
         rule="gap 1-4%; 5m close > PM high in first 2h, above VWAP, RVOLcum>=1.5; stop low of last 6 bars", existing=""),
    dict(id="first_pullback", family="opening", side=1, fn=first_pullback, he="תיקון ראשון",
         rule="push>=2% over open in 30 min, dip 20-60% above VWAP, close > prior bar high by 60 min; stop dip low",
         existing="opening.pullback, engine first_pullback_gap"),
    dict(id="vwap_reclaim", family="opening", side=1, fn=vwap_reclaim, he="חזרה מעל VWAP",
         rule="gap>=2%; >=2 closes under VWAP then close above, RVOLbar>=1.2, first 90 min; stop dip low",
         existing="opening.vwap, engine vwap_reclaim"),
    dict(id="red_green", family="opening", side=1, fn=red_to_green, he="מאדום לירוק",
         rule="gap -8%..-1%; 5m close > PC in first 60 min, RVOLcum>=1.2; stop LOD", existing="engine red_to_green"),
    dict(id="gap_cont", family="opening", side=1, fn=gap_continuation, he="המשך פער",
         rule="gap>=3%; at 10:00 above VWAP and open, top 30% of 30-min range, gap unfilled; stop 30-min low", existing=""),
    dict(id="hod_break", family="intraday", side=1, fn=hod_break, he="פריצת שיא יומי",
         rule="after 60 min close > HOD_prev, +2% on day, above VWAP, RVOLcum>=1.5; stop level-1.5 ATR5",
         existing="radar A, engine hod_breakout"),
    dict(id="bull_flag", family="intraday", side=1, fn=bull_flag, he="דגל שורי",
         rule="pole>=max(2%,3ATR5) in <=6 bars; flag 3-8 bars, retrace<=50%, lower volume; close > flag high; stop flag low",
         existing=""),
    dict(id="mom_cont", family="intraday", side=1, fn=mom_continuation, he="המשך מומנטום",
         rule="+3% day, above VWAP, EMA9>EMA20, prior bar touched EMA9, close > prior high; stop 2-bar low",
         existing="engine ema_pullback (similar)"),
    dict(id="vol_break", family="intraday", side=1, fn=vol_breakout, he="פריצה במחזור",
         rule="RVOLbar>=3, close > 1h high, close in top 25% of bar; stop bar low", existing=""),
    dict(id="vol_expand", family="intraday", side=1, fn=vol_expansion, he="התרחבות תנודתיות",
         rule="12-bar range <= 2 ATR5, then bar TR>=2 ATR5 closing above it; stop range low",
         existing="engine bb_squeeze (similar idea)"),
    dict(id="rs_break", family="intraday", side=1, fn=rs_breakout, he="פריצת עוצמה יחסית",
         rule="RS vs QQQ>=1.5% at day max, close > 30-min high, QQQ above VWAP; stop 30-min low", existing=""),
    dict(id="consol_break", family="intraday", side=1, fn=consol_breakout, he="פריצת דשדוש",
         rule="12-bar range <=1.5 ATR5 near HOD, +1% day, above VWAP, close above range; stop range low", existing=""),
    dict(id="second_wave", family="intraday", side=1, fn=second_wave, he="גל מומנטום שני",
         rule="HOD>=+4% over open by 60 min, 30-70% pullback above VWAP, close > morning high after 60 min; stop pullback low",
         existing=""),
    dict(id="vwap_rev_long", family="reversal", side=1, fn=vwap_reversal_long, he="היפוך VWAP לעלייה",
         rule="-2% from open, >=6 closes under VWAP, close back above on RVOLbar>=1.5; stop LOD", existing="engine vwap_bounce (similar)"),
    dict(id="vwap_rev_short", family="reversal", side=-1, fn=vwap_reversal_short, he="היפוך VWAP לירידה (שורט)",
         rule="+2% from open, >=6 closes over VWAP, close back under on RVOLbar>=1.5; stop HOD", existing=""),
    dict(id="failed_bo_short", family="reversal", side=-1, fn=failed_breakout_short, he="פריצה כושלת (שורט)",
         rule="new HOD on bar j-1, bar j closes 0.25 ATR5 under the old high, +2% day; stop HOD", existing=""),
    dict(id="failed_bd_long", family="reversal", side=1, fn=failed_breakdown_long, he="שבירה כושלת (לונג)",
         rule="new LOD on bar j-1, bar j closes 0.25 ATR5 over the old low, -2% day; stop LOD", existing=""),
    dict(id="gap_fade", family="reversal", side=-1, fn=gap_fade_short, he="סגירת פער (שורט)",
         rule="gap>=4%; in first 30 min close < first 5m low and < VWAP; stop HOD", existing="engine gap_reversal (long side), experiments/gap_fade"),
    dict(id="mean_rev", family="reversal", side=1, fn=mean_reversion, he="חזרה לממוצע",
         rule="close <= VWAP - 3 ATR5 and RSI(14,5m)<=25; stop close - 2 ATR5", existing="engine vwap_revert"),
    dict(id="exhaustion", family="reversal", side=-1, fn=exhaustion_short, he="מיצוי תנועה (שורט)",
         rule="+6% from open, bar with RVOLbar>=3 and upper wick>=50%, next close < its low; stop HOD", existing=""),
]
BY_ID: Dict[str, dict] = {s["id"]: s for s in SPECS}


def run_all(f: S, m1: S, ids: Optional[List[str]] = None) -> Dict[str, S]:
    out = {}
    for s in SPECS:
        if ids and s["id"] not in ids:
            continue
        out[s["id"]] = s["fn"](f, m1)
    return out


def minute_arrays(sd, f: S) -> S:
    sd = sd.raw or sd
    arrays = dict(O=sd.O, H=sd.H, L=sd.L, C=sd.C, V=sd.V, vwap1=f["vwap1"])
    if sd.observed is not None:
        arrays["observed"] = sd.observed
    return arrays
