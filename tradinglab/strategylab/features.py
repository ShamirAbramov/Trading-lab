"""Point-in-time features on 5-minute bars (D days x 78 bars) built from StockDays.

Rule: a value at (day d, bar j) uses only bars 0..j of day d and days before d. Values based on "prior days"
exclude day d itself. A value that cannot be computed is NaN, and every rule that reads it treats NaN as
"condition not met" (numpy comparisons with NaN are False). Tested by truncation (tests/test_strategylab.py).

Bar j covers minutes 5j..5j+4 after 09:30 and closes at 09:30 + 5(j+1). A signal on bar j can be filled at the
open of 1-minute bar 5(j+1) at the earliest."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..core import calendar as cal
from .data import N_MIN, StockDays, candidates, consecutive, to5
from dataclasses import replace

NB = 78


def prior_mean(x: np.ndarray, n: int, minp: int) -> np.ndarray:
    """Mean of rows d-n..d-1 (excluding d), along axis 0, NaN-aware."""
    x = np.asarray(x, dtype=np.float64)
    v = np.where(np.isfinite(x), x, 0.0)
    c = np.isfinite(x).astype(np.float64)
    z = np.zeros((1,) + x.shape[1:])
    cs, cc = np.concatenate([z, np.cumsum(v, axis=0)]), np.concatenate([z, np.cumsum(c, axis=0)])
    D = x.shape[0]
    hi = np.arange(D)
    lo = np.maximum(0, hi - n)
    s, k = cs[hi] - cs[lo], cc[hi] - cc[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / k
    return np.where(k >= minp, out, np.nan)


def prior_std(x: np.ndarray, n: int, minp: int) -> np.ndarray:
    m = prior_mean(x, n, minp)
    m2 = prior_mean(np.asarray(x, dtype=np.float64) ** 2, n, minp)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def prior_max(x: np.ndarray, n: int, minp: int) -> np.ndarray:
    """Max of x[d-n..d-1] for a 1-D array."""
    D = len(x)
    out = np.full(D, np.nan)
    for d in range(D):
        w = x[max(0, d - n):d]
        w = w[np.isfinite(w)]
        if len(w) >= minp:
            out[d] = w.max()
    return out


def shift_bars(a: np.ndarray, k: int) -> np.ndarray:
    """a[:, j-k] within the day (NaN where j-k < 0)."""
    out = np.full_like(a, np.nan, dtype=np.float64)
    if k < a.shape[1]:
        out[:, k:] = a[:, :a.shape[1] - k]
    return out


def ema_day(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1)
    out = np.empty_like(x, dtype=np.float64)
    out[:, 0] = x[:, 0]
    for j in range(1, x.shape[1]):
        out[:, j] = a * x[:, j] + (1 - a) * out[:, j - 1]
    return out


def rsi_flat(c: np.ndarray, n: int = 14) -> np.ndarray:
    """Wilder RSI over the flattened bar sequence (continues across days; uses only past bars)."""
    f = c.reshape(-1)
    d = np.diff(f, prepend=f[0])
    missing = ~np.isfinite(d)
    d[missing] = 0
    up, dn = np.maximum(d, 0), np.maximum(-d, 0)
    au = np.empty_like(f)
    ad = np.empty_like(f)
    au[0], ad[0] = up[0], dn[0]
    a = 1.0 / n
    for i in range(1, len(f)):
        au[i] = au[i - 1] + a * (up[i] - au[i - 1])
        ad[i] = ad[i - 1] + a * (dn[i] - ad[i - 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = 100 - 100 / (1 + au / ad)
    r = np.where(ad == 0, 100.0, r)
    r[missing] = np.nan
    r[:n] = np.nan
    return r.reshape(c.shape)


def rolling_day(a: np.ndarray, w: int, how: str) -> np.ndarray:
    """max/min over bars j-w+1..j within the day (NaN for j < w-1)."""
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(a.shape, np.nan)
    v = sliding_window_view(a, w, axis=1)
    out[:, w - 1:] = v.max(axis=2) if how == "max" else v.min(axis=2)
    return out


def index_frame(ix: Optional[StockDays], dates: np.ndarray) -> Dict[str, np.ndarray]:
    """Index (SPY/QQQ) values aligned to a stock's dates: return since open and above-VWAP flag per 5m bar."""
    D = len(dates)
    ret = np.full((D, NB), np.nan)
    above = np.full((D, NB), np.nan)
    trend = np.full(D, np.nan)
    rv20 = np.full(D, np.nan)
    if ix is None:
        return dict(ret=ret, above=above, trend=trend, rv20=rv20)
    ix = ix.raw or ix
    f = basic(ix)
    pos = np.searchsorted(ix.dates, dates)
    pos = np.minimum(pos, ix.n - 1)
    hit = ix.dates[pos] == dates
    p = pos[hit]
    ret[hit] = f["ret_open"][p]
    above[hit] = (f["C5"][p] > f["vwap5"][p]).astype(float)
    dc = ix.C[:, -1]
    sma50 = prior_mean(dc, 50, 40)
    pc = np.concatenate([[np.nan], dc[:-1]])
    trend[hit] = (pc[p] > sma50[p]).astype(float) - (pc[p] <= sma50[p]).astype(float)
    trend[hit] = np.where(np.isfinite(sma50[p]) & np.isfinite(pc[p]), trend[hit], np.nan)
    dr = np.concatenate([[np.nan], np.diff(np.log(dc))])
    rv = prior_std(dr, 20, 15) * np.sqrt(252)
    rv20[hit] = rv[p]
    return dict(ret=ret, above=above, trend=trend, rv20=rv20)


def basic(sd: StockDays) -> Dict[str, np.ndarray]:
    O5, H5, L5, C5, V5 = to5(sd.O, "first"), to5(sd.H, "max"), to5(sd.L, "min"), to5(sd.C, "last"), to5(sd.V, "sum")
    tp1 = (sd.H + sd.L + sd.C) / 3
    cpv = np.cumsum(np.where(sd.V > 0, tp1 * sd.V, 0), axis=1)
    cv = np.cumsum(sd.V, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vw1 = np.where(cv > 0, cpv / cv, np.nan)
    vw1 = np.where(np.isfinite(vw1), vw1, sd.C)
    vwap5 = vw1[:, 4::5]
    O0 = O5[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        ret_open = C5 / O0[:, None] - 1
    if sd.opening_complete is not None:
        ret_open = np.where(sd.opening_complete[:, None], ret_open, np.nan)
    return dict(O5=O5, H5=H5, L5=L5, C5=C5, V5=V5, vwap5=vwap5, vwap1=vw1, ret_open=ret_open)


def resistance_history_ok(sd: StockDays) -> np.ndarray:
    """True if all expected prior sessions in scope are present and complete.

    A genuinely short history may omit h52. A missing row is not short
    history. Use calendar positions instead of stored row count; after a
    split the resistance history starts from that split session.
    """
    days = sd.dates.astype("datetime64[D]").tolist()
    if not days:
        return np.zeros(0, dtype=bool)
    expected = list(cal.trading_days(days[0], days[-1]))
    qualities = dict(zip(days, sd.quality))
    splits = {str(event[0]) for items in (sd.splits, sd.reverse_splits, sd.split_rejected)
              for event in items}
    bad = np.zeros(len(expected) + 1, dtype=int)
    segment = 0
    result = np.zeros(sd.n, dtype=bool)
    row = {day: i for i, day in enumerate(days)}
    for i, d in enumerate(expected):
        op, cl = cal.session(d)
        real_minutes = qualities.get(d, 0.0) * N_MIN
        full = (cl - op).total_seconds() / 60
        if d.isoformat() in splits:
            segment = i
        # At <120 genuinely available sessions h52 is not used. Still
        # require the shorter resistance inputs' full 20-session window.
        lookback = 250 if i - segment >= 120 else 20
        lo = max(segment, i - lookback)
        if d in row:
            result[row[d]] = i > lo and bad[i] == bad[lo]
        bad[i + 1] = bad[i] + int(not np.isclose(real_minutes, full))
    return result


def build(sd: StockDays, spy: Optional[StockDays] = None, qqq: Optional[StockDays] = None) -> Dict[str, np.ndarray]:
    # Restart indicators at candidate splits instead of revising previous
    # features using later volume. A rejected jump also requires fresh history.
    sd = sd.raw or sd
    edges = [i for i, _, _ in candidates(sd)]
    if edges:
        chunks = []
        for a, b in zip([0] + edges, edges + [sd.n]):
            arrays = {k: v[a:b] for k, v in vars(sd).items() if isinstance(v, np.ndarray)}
            chunks.append(build(replace(sd, **arrays), spy, qqq))
        return {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    f = basic(sd)
    O5, H5, L5, C5, V5 = (f[k] for k in ("O5", "H5", "L5", "C5", "V5"))
    D = sd.n
    dO, dH, dL, dC, dV = O5[:, 0], H5.max(1), L5.min(1), C5[:, -1], V5.sum(1)
    pc = np.concatenate([[np.nan], dC[:-1]])
    linked = consecutive(sd)
    if sd.observed is not None:
        # The previous scheduled close, not the padded 16:00 slot,
        # determines prior-close validity after a shortened session.
        lasts = np.array([int((cl - op).total_seconds() / 60) - 1
                          for day in sd.dates.astype(object)
                          for op, cl in (cal.session(day),)])
        linked[1:] &= sd.observed[np.arange(D - 1), lasts[:-1]]
        complete = sd.observed.reshape(D, NB, 5).all(axis=2)
        V5 = np.where(complete, V5, np.nan)
        f["V5"] = V5
        scheduled = np.arange(N_MIN)[None, :] <= lasts[:, None]
        dV = np.where((sd.observed | ~scheduled).all(axis=1),
                      sd.V.sum(axis=1), np.nan)
    pc[~linked] = np.nan
    pdh = np.concatenate([[np.nan], dH[:-1]])
    pdl = np.concatenate([[np.nan], dL[:-1]])
    pdh[~linked] = pdl[~linked] = np.nan
    tr = np.fmax(dH - dL, np.fmax(np.abs(dH - pc), np.abs(dL - pc)))
    open_ok = sd.opening_complete if sd.opening_complete is not None else np.zeros(sd.n, dtype=bool)
    f.update(pc=pc, pdh=pdh, pdl=pdl, open=np.where(open_ok, dO, np.nan),
             gap=np.where(open_ok, dO / pc - 1, np.nan))
    f["atr_d"] = prior_mean(tr, 14, 10)
    f["adv20"] = prior_mean(dV * dC, 20, 10)
    f["h20"] = prior_max(dH, 20, 15)
    f["h52"] = prior_max(dH, 250, 120)
    events = {str(event[0]) for group in (sd.splits, sd.reverse_splits, sd.split_rejected) for event in group}
    if events:
        latest = 0
        for j, day in enumerate(sd.dates):
            if str(day) in events:
                latest = j
            if latest:
                if j - latest == 0:
                    f["pdh"][j] = np.nan
                f["h20"][j] = np.max(dH[max(latest, j - 20):j]) if j - latest >= 15 else np.nan
                f["h52"][j] = np.max(dH[max(latest, j - 250):j]) if j - latest >= 120 else np.nan
    f["sma50"] = prior_mean(dC, 50, 40)
    f["sma200"] = prior_mean(dC, 200, 150)
    c21 = np.full(D, np.nan)
    if D > 21:
        c21[21:] = dC[:-21]
    f["ret20"] = pc / c21 - 1                                          # close d-1 vs close d-21
    f["pm_high"], f["pm_vol"], f["pm_last"] = sd.pm_high, sd.pm_vol, sd.pm_last
    f["quality"] = sd.quality
    f["opening_ok"] = sd.opening_complete if sd.opening_complete is not None else np.zeros(sd.n, dtype=bool)
    f["resist_ok"] = resistance_history_ok(sd)
    # intraday
    hod = np.maximum.accumulate(H5, axis=1)
    lod = np.minimum.accumulate(L5, axis=1)
    f["hod"], f["lod"] = hod, lod
    f["hod_prev"], f["lod_prev"] = shift_bars(hod, 1), shift_bars(lod, 1)
    cumV = np.cumsum(V5, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["rvol_cum"] = cumV / prior_mean(cumV, 10, 5)
        f["rvol_bar"] = V5 / prior_mean(V5, 10, 5)
        f["z_move"] = f["ret_open"] / prior_std(f["ret_open"], 20, 10)
    for key in ("rvol_cum", "rvol_bar", "z_move"):
        f[key] = np.where(np.isfinite(f[key]), f[key], np.nan)
    cprev = np.concatenate([pc[:, None], C5[:, :-1]], axis=1)
    tr5 = np.fmax(H5 - L5, np.fmax(np.abs(H5 - cprev), np.abs(L5 - cprev)))
    f["atr5"] = prior_mean(np.nanmean(tr5, axis=1), 10, 5)              # per day, from prior days
    f["tr5"] = tr5
    f["ema9"], f["ema20"] = ema_day(C5, 9), ema_day(C5, 20)
    f["rsi"] = rsi_flat(C5, 14)
    f["rng12_hi"], f["rng12_lo"] = rolling_day(H5, 12, "max"), rolling_day(L5, 12, "min")
    f["hi6"], f["lo6"] = rolling_day(H5, 6, "max"), rolling_day(L5, 6, "min")
    f["hi3"], f["lo3"] = rolling_day(H5, 3, "max"), rolling_day(L5, 3, "min")
    f["slope6"] = C5 / shift_bars(C5, 6) - 1
    f["slope12"] = C5 / shift_bars(C5, 12) - 1
    f["minute"] = np.broadcast_to((np.arange(NB) + 1) * 5.0, (D, NB))  # minutes after the open at bar close
    s, q = index_frame(spy, sd.dates), index_frame(qqq, sd.dates)
    f["spy_ret"], f["spy_above"], f["spy_trend"], f["spy_rv20"] = s["ret"], s["above"], s["trend"], s["rv20"]
    f["qqq_ret"], f["qqq_above"] = q["ret"], q["above"]
    f["rs"] = f["ret_open"] - f["qqq_ret"]
    return f
