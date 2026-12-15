"""Daily-bar rules of the strategy lab, shared by the research scripts and the after-close forward record:
multi-day swings for 5 / 7.5 / 10% (experiments/strategylab_swing2.py) and index trend rules
(experiments/strategylab_index.py). numpy only, so the live loop can import it. Record-only: nothing here trades.

Point in time: a signal on day i uses bars up to and including day i's close; the trade fills at day i+1's open."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

ENTRIES = ("pullback", "base_bo", "event", "oversold")
EXITS = dict(t5=(0.05, 10), t75=(0.075, 15), t10=(0.10, 15), trail=(None, 30))
INDEX_RULES = ("bh", "sma200", "sma50_200", "donchian", "monthly10", "dip")
ENTRY_HE = dict(pullback="תיקון במגמה עולה", base_bo="פריצה מבסיס", event="סחיפה אחרי אירוע", oversold="קפיצה אחרי ירידה חדה")
INDEX_RULE_HE = dict(bh="החזקה", sma200="מעל ממוצע 200", sma50_200="ממוצע 50 מעל 200", donchian="פריצת 50 יום / שבירת 20",
                     monthly10="ממוצע 10 חודשים (בסוף חודש)", dip="קנייה בירידה במגמה עולה")


def sma(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.insert(x, 0, 0.0))
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def rsi(c: np.ndarray, n: int) -> np.ndarray:
    """Wilder-style RSI (exponential average with alpha 1/n), as pandas ewm(adjust=False) in the research scripts."""
    c = np.asarray(c, dtype=float)
    out = np.full(len(c), np.nan)
    if len(c) < 2:
        return out
    a = 1.0 / n
    up = dn = 0.0
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        up = (1 - a) * up + a * max(d, 0.0)
        dn = (1 - a) * dn + a * max(-d, 0.0)
        out[i] = 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)
    return out


def _prev(x: np.ndarray, n: int = 1) -> np.ndarray:
    return np.concatenate([np.full(n, np.nan), x[:-n]]) if len(x) > n else np.full(len(x), np.nan)


def _roll(x: np.ndarray, n: int, fn) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        out[i] = fn(x[i - n + 1:i + 1])
    return out


def signals(o, h, l, c, v) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Entry signals per day (bool arrays), ATR14 and 20-day dollar volume. Same rules as strategylab_swing2.py."""
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    pc = _prev(c)
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    atr = sma(tr, 14)
    dv20 = sma(c * v, 20)
    v50p = _prev(sma(v, 50))
    s50, s200 = sma(c, 50), sma(c, 200)
    r2 = rsi(c, 2)
    hh40 = _prev(_roll(h, 40, np.max))
    ll40 = _prev(_roll(l, 40, np.min))
    ll20 = _prev(_roll(l, 20, np.min))
    with np.errstate(invalid="ignore", divide="ignore"):
        atrp = atr / c
        uni = (c >= 5) & (dv20 >= 20e6) & (atrp >= 0.02) & (atrp <= 0.10) & np.isfinite(atr)
        sig = dict(
            pullback=uni & (c > s200) & (s50 > s200) & (r2 < 10) & (c > ll20),
            base_bo=uni & (c > hh40) & (hh40 / ll40 - 1 <= 0.25) & (v >= 1.5 * v50p) & (c > s50),
            event=uni & (o / pc - 1 >= 0.05) & (v >= 3 * v50p) & (c >= (h + l) / 2) & (c > o),
            oversold=uni & (c / _prev(c, 5) - 1 <= -0.15) & (r2 < 5),
        )
    return sig, atr, dv20


def stop_distance(atr_i: float, entry: float) -> float:
    return min(max(2 * atr_i / entry, 0.04), 0.12)


def resolve(o, h, l, c, f: int, atr_i: float, exit_name: str) -> Optional[dict]:
    """Outcome of a trade filled at bar f's open, using bars from f on. None while still open (no exit yet and the
    time stop not reached). Stop first when a bar touches both; a gap through stop or target fills at the open."""
    n = len(c)
    if f >= n or not np.isfinite(o[f]):
        return None
    e = o[f]
    stop = e * (1 - stop_distance(atr_i, e))
    tgt_p, maxd = EXITS[exit_name]
    tgt = e * (1 + tgt_p) if tgt_p else np.inf
    hi_c = e
    for j in range(f, min(n, f + maxd)):
        if j > f and o[j] <= stop:
            return dict(ret=o[j] / e - 1, exit=j, why="stop")
        if l[j] <= stop:
            return dict(ret=stop / e - 1, exit=j, why="stop")
        if j > f and o[j] >= tgt:
            return dict(ret=o[j] / e - 1, exit=j, why="target")
        if h[j] >= tgt:
            return dict(ret=tgt / e - 1, exit=j, why="target")
        if exit_name == "trail":
            hi_c = max(hi_c, c[j])
            if hi_c >= e * 1.05:
                stop = max(stop, e, hi_c - 3 * atr_i)
    if f + maxd <= n:
        j = f + maxd - 1
        return dict(ret=c[j] / e - 1, exit=j, why="time")
    return None


def index_position(d: np.ndarray, c: np.ndarray, rule: str) -> np.ndarray:
    """Desired position (0/1) decided at each day's close. Same rules as strategylab_index.py."""
    c = np.asarray(c, dtype=float)
    n = len(c)
    if rule == "bh":
        return np.ones(n)
    s200 = sma(c, 200)
    if rule == "sma200":
        return np.where(np.isfinite(s200), (c > s200).astype(float), 0.0)
    if rule == "sma50_200":
        return np.where(np.isfinite(s200), (sma(c, 50) > s200).astype(float), 0.0)
    p = np.zeros(n)
    if rule == "donchian":
        hold = 0
        for i in range(50, n):
            if not hold and c[i] > c[i - 50:i].max():
                hold = 1
            elif hold and c[i] < c[i - 20:i].min():
                hold = 0
            p[i] = hold
        return p
    if rule == "monthly10":
        s210 = sma(c, 210)
        m = np.asarray(d).astype("datetime64[M]")
        last = np.append(m[1:] != m[:-1], False)
        if n:                                           # the newest day: month end if the next weekday is in a new month
            nxt = np.busday_offset(np.datetime64(d[-1], "D"), 1, roll="forward")
            last[-1] = nxt.astype("datetime64[M]") != m[-1]
        hold = 0.0
        for i in range(n):
            if last[i] and np.isfinite(s210[i]):
                hold = float(c[i] > s210[i])
            p[i] = hold
        return p
    if rule == "dip":
        r2, s5 = rsi(c, 2), sma(c, 5)
        hold, age = 0, 0
        for i in range(200, n):
            if hold:
                age += 1
                if c[i] > s5[i] or age >= 10:
                    hold = 0
            elif c[i] > s200[i] and r2[i] < 10:
                hold, age = 1, 0
            p[i] = hold
        return p
    raise ValueError(rule)
