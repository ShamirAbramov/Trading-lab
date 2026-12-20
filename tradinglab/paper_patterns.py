"""Two more paper strategies (owner 20.12 "להוסיף לתיק נייר"), tracked for 3 months. Paper only: no orders, no broker
calls, no change to any risk setting or to the live robot. Stdlib only.

1. HARMONIC (experiments/patterns_study.py, frozen 20.12): the five harmonic patterns BAT, GARTLEY, BUTTERFLY, CRAB,
   CYPHER on US daily closes. Point-in-time zigzag (a turn counts only on the day the close has moved th away from it,
   th = max(5%, min(25%, 4 x 20-day daily volatility))); signal = the first close of the C->D fall at or below D x 1.01
   and above the stop, on a liquid day (raw close >= $5, 20-day median dollar volume >= $20M); entry at the NEXT
   trading day's close; exits on closes: stop, target, or 40 trading days. Cost 0.10% per side.
2. OPENING15 (experiments/intraday_study.py S2, frozen 20.12): each day, the up to 60 biggest gap-ups of 4%-100% among
   liquid names (prior close >= $5, 20-day median dollar volume >= $20M); first 15 minutes' volume >= 9 x normal
   5-minute volume (20-day average daily volume / 78); buy the first 5-minute bar from 9:45 to 11:00 whose high breaks
   the 15-minute high, at max(that high, the bar's open); stop = the 15-minute low (fill at the stop, or the bar's
   open if lower, minus 0.10% slippage); otherwise out at the last close of the day. Cost 0.10% per side.
Both books only take signals from START on (the rules were frozen before). The weekly run replays each finished
trading day in order with data up to that day only, so it gives the same trades as a daily run.
"""
import math
from datetime import date
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

START = date(2026, 12, 21)          # first trading day after the rules were frozen
COST = 0.001
SLIP = 0.001
HARM_HOLD = 40
HARM = {  # name: (AB/XA lo, hi, D ratio of XA below A, stop ratio below A or None = X - 2% XA)
    "BAT": (0.382, 0.50, 0.886, None), "GARTLEY": (0.55, 0.68, 0.786, None),
    "BUTTERFLY": (0.74, 0.83, 1.27, 1.414), "CRAB": (0.382, 0.618, 1.618, 1.75)}


# ---------------------------------------------------------------- harmonic
def _vol20(closes: Sequence[float]) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(closes)
    rets: List[Optional[float]] = [None]
    for i in range(1, len(closes)):
        a, b = closes[i - 1], closes[i]
        rets.append(b / a - 1 if a is not None and b is not None and a > 0 else None)
        w = [x for x in rets[-20:] if x is not None]
        if len(w) >= 15:
            m = sum(w) / len(w)
            out[i] = math.sqrt(sum((x - m) ** 2 for x in w) / (len(w) - 1))
    return out


def _setups(piv: List[Tuple[int, float, str]]) -> List[dict]:
    """Harmonic setups after a newly confirmed high C (the last turn): X low, A high, B low, C high."""
    if len(piv) < 4 or piv[-1][2] != "H":
        return []
    (_, X, xk), (_, A, ak), (_, B, bk), (_, C, _) = piv[-4:]
    if not (xk == "L" and ak == "H" and bk == "L"):
        return []
    XA = A - X
    if XA <= 0 or A <= B:
        return []
    ab, bc = (A - B) / XA, (C - B) / (A - B)
    out = []
    for name, (lo, hi, dr, sr) in HARM.items():
        if lo <= ab <= hi and 0.382 <= bc <= 0.886:
            D = A - dr * XA
            stop = X - 0.02 * XA if sr is None else A - sr * XA
            tgt = A if sr is None else D + 0.618 * (A - D)
            if D > 0 and 0 < stop < D:
                out.append(dict(name=name, level=D * 1.01, stop=stop, target=tgt))
    xc = (C - X) / XA
    if 0.382 <= ab <= 0.618 and 1.272 <= xc <= 1.414:
        D = C - 0.786 * (C - X)
        out.append(dict(name="CYPHER", level=D * 1.01, stop=X - 0.02 * (C - X), target=D + 0.618 * (C - D)))
    return out


def harmonic_signals(closes: Sequence[float], liquid: Sequence[bool]) -> List[Tuple[int, str, float, float]]:
    """Replays the series day by day. Returns (index of the signal day, pattern, stop price, target price)."""
    vol = _vol20(closes)
    piv: List[Tuple[int, float, str]] = []
    setups: List[dict] = []
    d, ext, ext_i = 0, None, None
    lo = hi = None
    lo_i = hi_i = 0
    out = []
    for t, p in enumerate(closes):
        if p is None or not (p > 0):
            continue
        v = vol[t]
        th = 0.05 if v is None else max(0.05, min(0.25, 4 * v))
        newp = None
        if d == 0:
            if lo is None or p < lo:
                lo, lo_i = p, t
            if hi is None or p > hi:
                hi, hi_i = p, t
            if p >= lo * (1 + th) and lo_i < t:
                newp, d, ext, ext_i = (lo_i, lo, "L"), 1, p, t
            elif p <= hi * (1 - th) and hi_i < t:
                newp, d, ext, ext_i = (hi_i, hi, "H"), -1, p, t
        elif d == 1:
            if p > ext:
                ext, ext_i = p, t
            elif p <= ext * (1 - th):
                newp, d, ext, ext_i = (ext_i, ext, "H"), -1, p, t
        else:
            if p < ext:
                ext, ext_i = p, t
            elif p >= ext * (1 + th):
                newp, d, ext, ext_i = (ext_i, ext, "L"), 1, p, t
        if newp is not None:
            piv.append(newp)
            setups = [dict(s, born=t, done=False) for s in _setups(piv)]
        for s in setups:
            if s["done"]:
                continue
            if t - s["born"] > 40 or p <= s["stop"]:
                s["done"] = True
                continue
            if p <= s["level"]:
                s["done"] = True
                if liquid[t]:
                    out.append((t, s["name"], s["stop"], s["target"]))
    return out


def liquid_flags(raw: Sequence[float], volume: Sequence[float]) -> List[bool]:
    out = []
    for i in range(len(raw)):
        w = [raw[k] * volume[k] for k in range(max(0, i - 19), i + 1)]
        out.append(i >= 14 and raw[i] >= 5 and median(w) >= 20e6)
    return out


def run_harmonic_trade(entry: float, stop: float, target: float, later: Sequence[Tuple[str, float]],
                       hold: int = HARM_HOLD) -> Tuple[Optional[str], Optional[float], str]:
    """later: (day, close) after the entry day. Exit on the first close at/under the stop or at/over the target,
    or at the `hold`-th close."""
    for k, (d, p) in enumerate(later[:hold], start=1):
        if p <= stop:
            return d, p, "stop"
        if p >= target:
            return d, p, "target"
        if k == hold:
            return d, p, "time"
    return None, None, "open"


# ---------------------------------------------------------------- opening 15 minutes
def opening15_trade(bars5: Sequence[Tuple[int, float, float, float, float, float]], normal5: float) -> Optional[dict]:
    """bars5: (minutes after 9:30, open, high, low, close, volume) of one regular session, ascending.
    Returns the trade dict or None (no setup / no break)."""
    if not bars5 or bars5[0][0] != 0 or normal5 <= 0:
        return None
    first = [b for b in bars5 if b[0] < 15]
    if len(first) < 3 or sum(b[5] for b in first) < 9 * normal5:
        return None
    lvl, stp = max(b[2] for b in first), min(b[3] for b in first)
    rest = [b for b in bars5 if b[0] >= 15]
    for k, b in enumerate(rest):
        if b[0] > 90:
            return None
        if b[2] > lvl:
            e = max(lvl, b[1])
            if b[3] <= stp:
                return dict(entry_min=b[0], entry_px=e, exit_px=min(stp, b[1]) * (1 - SLIP), reason="stop",
                            ret=round(min(stp, b[1]) * (1 - SLIP) / e - 1 - 2 * COST, 5))
            for b2 in rest[k + 1:]:
                if b2[3] <= stp:
                    x = min(stp, b2[1]) * (1 - SLIP)
                    return dict(entry_min=b[0], entry_px=e, exit_px=x, reason="stop", ret=round(x / e - 1 - 2 * COST, 5))
            x = bars5[-1][4]
            return dict(entry_min=b[0], entry_px=e, exit_px=x, reason="close", ret=round(x / e - 1 - 2 * COST, 5))
    return None


def gap_candidates(daily: Dict[str, List[Tuple[str, float, float, float]]], day: str, top: int = 60
                   ) -> List[Tuple[str, float, float]]:
    """daily: symbol -> [(day, open, close, volume)] split-adjusted, ascending. Returns up to `top` (symbol, gap,
    normal 5-minute volume) on `day`, biggest gap first, using only the open of `day` and earlier data."""
    out = []
    for s, rows in daily.items():
        idx = next((i for i, r in enumerate(rows) if r[0] == day), None)
        if idx is None or idx < 21:
            continue
        prev = rows[idx - 20:idx]
        pc = prev[-1][2]
        if pc < 5 or median(r[2] * r[3] for r in prev) < 20e6:
            continue
        g = rows[idx][1] / pc - 1
        if 0.04 <= g <= 1.0:
            out.append((s, g, sum(r[3] for r in prev) / 20 / 78))
    out.sort(key=lambda x: -x[1])
    return out[:top]


# ---------------------------------------------------------------- books
def empty_book(kind: str) -> dict:
    rules = {"harmonic": "BAT/GARTLEY/BUTTERFLY/CRAB/CYPHER on daily closes, entry next close, stop/target/40 days, 0.10%/side",
             "opening15": "gap-ups >=4%, break of the 15-minute high 9:45-11:00, stop 15-minute low, out at the close, 0.10%/side"}
    return {"rules": rules[kind], "start": START.isoformat(), "scanned_through": None, "cohorts": [], "tracked_until": "2027-03-21"}
