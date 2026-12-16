"""Execution simulator: entry methods, exit methods, costs. No look-ahead, stop never moves away.

Rules (tested in tests/test_strategylab.py):
- A signal is known when its bar closes (minute sig). The earliest fill is the OPEN of minute sig+1, plus slippage.
  Delayed entries (confirmation, pullback, retest ...) wait for a later 5-minute close and fill at the next minute's
  open. If the stop is touched while waiting, the setup is cancelled.
- No fill after 15:30 ET; everything still open exits at 15:55 (close of minute 384).
- Inside a minute the stop is checked before the target. A minute that opens through the stop exits at that open.
- Condition exits (momentum fade, volume fade, structure, invalidation, time stop) are decided on a 5-minute close
  and filled at the next minute's open. Trailing stops update on 5-minute closes and only toward profit.
- Shorts are simulated as longs on negated prices, so every rule is identical for both sides.
- Results in R: (net return) / (risk at entry + round-trip fees), risk = |fill - stop| / fill."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

N = 390
LAST_FILL = 360            # 15:30
EOD = 384                  # exit at the close of 15:54 (~15:55)
SLIP = 0.0005              # per side, on every fill (entry and exit)
FEE_RT = 0.0015            # commissions + spread beyond slippage, round trip (base). Total base cost ~0.25%.
MIN_RISK, MAX_RISK = 0.0025, 0.08

ENTRIES = {
    "break": "כניסה בפריצה (הדקה הבאה)",
    "confirm": "כניסה אחרי אישור (נר 5 דקות נוסף נסגר מעל הרמה)",
    "pullback": "כניסה אחרי תיקון אל הרמה",
    "retest": "כניסה אחרי בדיקה חוזרת של הרמה",
    "volume": "כניסה עם התחדשות המחזור",
    "rs": "כניסה כשהעוצמה היחסית משתפרת",
}

EXITS = {
    "fixed2r": dict(target_r=2.0, he="יעד קבוע פי 2 מהסיכון"),
    "atr": dict(atr_target=1.0, he="יעד לפי תנודתיות (ATR יומי אחד)"),
    "resist": dict(resist=True, he="יעד בהתנגדות הטכנית הקרובה"),
    "partial": dict(partial_r=1.0, target_r=3.0, he="מימוש חצי ב-1R, השאר ל-3R עם סטופ באיזון"),
    "trail": dict(trail_atr=2.0, he="סטופ נגרר 2 ATR5 מתחת לסגירה הגבוהה"),
    "breakeven": dict(target_r=2.0, be_r=1.0, he="סטופ לנקודת האיזון אחרי 1R, יעד 2R"),
    "mom_fade": dict(target_r=3.0, ema_after_r=0.5, he="יציאה בהיחלשות מומנטום (סגירה מתחת EMA9)"),
    "vol_fade": dict(target_r=3.0, vol_fade=3, he="יציאה כשהמחזור נחלש (3 נרות חלשים)"),
    "structure": dict(target_r=3.0, structure=3, he="יציאה בשבירת מבנה (מתחת לשפל 3 הנרות)"),
    "invalid": dict(target_r=3.0, invalid=True, he="יציאה כשהתרחיש כבר לא תקף (מתחת VWAP/הרמה)"),
    "time_stop": dict(target_r=2.0, time_bars=6, time_min_r=0.5, he="Time Stop: 30 דק' בלי 0.5R"),
    "hold_strong": dict(chand_atr=3.0, he="החזקה כל עוד המגמה חזקה (סטופ נגרר רחב, בלי יעד)"),
    # owner 14.12: "להחזיק עד היעד או קרוב ליעד ולמקם כל פעם סטופ בהתאם"
    "step": dict(be_r=1.0, step_lows=2, he="סטופ לאיזון ב-1R, ואז מתחת לשפל של 2 הנרות האחרונים, בלי יעד"),
    "step_4r": dict(be_r=1.0, step_lows=2, target_r=4.0, he="כמו מדרגות, עם יעד 4R"),
    "partial_step": dict(partial_r=1.0, step_lows=2, he="חצי ב-1R, השאר במדרגות מתחת לשפלים, בלי יעד"),
}


def _rows(a: np.ndarray, d: np.ndarray) -> np.ndarray:
    return a[d]


def gather(m1: Dict[str, np.ndarray], f: Dict[str, np.ndarray], d: np.ndarray, side: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-trade price rows in 'side space' (shorts negated, high/low swapped)."""
    s1 = side[:, None].astype(float)
    pos = s1 > 0
    O, H, L, C = (m1[k][d] for k in "OHLC")
    g = dict(O=s1 * O, C=s1 * C, H=np.where(pos, H, -L), L=np.where(pos, L, -H))
    volume = m1["V"][d]
    g["tradable"] = np.isfinite(volume) & (volume > 0)
    if "observed" in m1:
        g["tradable"] &= m1["observed"][d]
    # Synthetic mirror tests use signed paths. Raw prices are validated at ingestion.
    for price in (O, H, L, C):
        g["tradable"] &= np.isfinite(price) & (price != 0)
    g["C5"] = s1 * f["C5"][d]
    g["L5"] = np.where(pos, f["L5"][d], -f["H5"][d])
    g["vwap5"] = s1 * f["vwap5"][d]
    g["ema9"] = s1 * f["ema9"][d]
    g["rvol_bar"] = f["rvol_bar"][d]
    g["rs"] = s1 * f["rs"][d]
    g["atr5"] = f["atr5"][d]
    g["atr_d"] = f["atr_d"][d]
    return g


def entry_fill(g: Dict[str, np.ndarray], sig: np.ndarray, level_s: np.ndarray, stop_s: np.ndarray, method: str) -> np.ndarray:
    """Fill minute per trade (-1 = no entry). level_s/stop_s are in side space."""
    n = len(sig)
    fill = np.full(n, -1)
    if method == "break":
        fill = sig + 1
    else:
        jb = (sig + 1 + 4) // 5                       # first 5m bar that starts after the signal minute
        sc = g["C"][np.arange(n), np.minimum(sig, N - 1)]  # close at the signal
        rs0 = g["rs"][np.arange(n), np.minimum(sig // 5, 77)]
        alive = np.ones(n, bool)
        for k in range(6):
            j = jb + k
            okj = alive & (j <= 77) & (fill < 0)
            jj = np.minimum(j, 77)
            i = np.arange(n)
            c, lo = g["C5"][i, jj], g["L5"][i, jj]
            # stop touched while waiting -> setup cancelled
            hit = okj & (lo <= stop_s)
            alive &= ~hit
            okj &= ~hit
            if method == "confirm":
                cond = (k == 0) & (c > level_s)
                alive &= ~(okj & (k == 0) & ~cond)
            elif method == "pullback":
                cond = (lo <= level_s + 0.25 * (sc - level_s)) & (c > level_s)
            elif method == "retest":
                cond = (lo <= level_s + 0.002 * np.abs(level_s)) & (c > level_s)
            elif method == "volume":
                cond = (np.nan_to_num(g["rvol_bar"][i, jj]) >= 1.5) & (c > sc)
            elif method == "rs":
                cond = (np.nan_to_num(g["rs"][i, jj], nan=-9) > np.nan_to_num(rs0, nan=9)) & (c > sc)
            else:
                raise ValueError(method)
            take = okj & cond
            fill = np.where(take, 5 * jj + 5, fill)
    fill = np.where((fill > 0) & (fill <= LAST_FILL), fill, -1)
    return np.where(g["tradable"][np.arange(n), np.maximum(fill, 0)], fill, -1)


def simulate(g: Dict[str, np.ndarray], fill: np.ndarray, stop_s: np.ndarray, level_s: np.ndarray, exit_name: str,
             resist_s: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    X = EXITS[exit_name]
    n = len(fill)
    i = np.arange(n)
    valid = fill > 0
    fm = np.where(valid, fill, 0)
    valid &= g["tradable"][i, fm]
    raw = g["O"][i, fm]
    e = raw + np.abs(raw) * SLIP
    stop0 = stop_s.copy()
    risk_px = e - stop0
    risk = risk_px / np.abs(e)
    valid &= np.isfinite(risk) & (risk >= MIN_RISK) & (risk <= MAX_RISK)
    stop = stop0.copy()
    tgt = np.full(n, np.inf)
    if X.get("target_r"):
        tgt = e + X["target_r"] * risk_px
    if X.get("atr_target"):
        tgt = e + X["atr_target"] * np.where(np.isfinite(g["atr_d"]), g["atr_d"], np.inf)
    if X.get("resist"):
        r = resist_s if resist_s is not None else np.full(n, np.nan)
        ok = np.isfinite(r) & (r >= e + 0.5 * risk_px)
        tgt = np.where(ok, r, e + 2.0 * risk_px)
    part_px = np.where(X.get("partial_r") is not None, e + (X.get("partial_r") or 0) * risk_px, np.inf)
    part_done = np.zeros(n, bool)
    part_exit = np.full(n, np.nan)
    entered = valid.copy()
    active = valid.copy()
    out_px = np.full(n, np.nan)
    out_min = np.full(n, -1)
    reason = np.full(n, "", dtype=object)
    peak_h = e.copy()
    trough_l = e.copy()
    best_c = e.copy()
    weak_run = np.zeros(n)
    pending = np.zeros(n, bool)
    pend_reason = np.full(n, "", dtype=object)
    t0 = int(fm[valid].min()) if valid.any() else N
    for t in range(t0, N):
        live = active & (t >= fm)
        # No path through an unobserved minute can establish a stop,
        # target or pending exit. Preserve the entry for audit only.
        unknown = live & ~g["tradable"][:, t]
        valid[unknown] = active[unknown] = False
        live &= ~unknown
        if not live.any():
            if not (active & (t < fm)).any():
                break
            continue
        o, h, l, c = g["O"][:, t], g["H"][:, t], g["L"][:, t], g["C"][:, t]
        # a pending condition exit fills at this minute's open
        px_exit = live & pending
        out_px = np.where(px_exit, o, out_px)
        out_min = np.where(px_exit, t, out_min)
        reason = np.where(px_exit, pend_reason, reason)
        active &= ~px_exit
        live &= ~px_exit
        after = live & (t > fm)                         # the fill minute's open is the fill itself
        gap_stop = after & (o <= stop)
        out_px = np.where(gap_stop, o, out_px)
        out_min = np.where(gap_stop, t, out_min)
        reason = np.where(gap_stop, "stop", reason)
        active &= ~gap_stop
        live &= ~gap_stop
        hit = live & (l <= stop)
        out_px = np.where(hit, stop, out_px)
        out_min = np.where(hit, t, out_min)
        reason = np.where(hit, np.where(part_done, "breakeven" if X.get("partial_r") else "stop", "stop"), reason)
        reason = np.where(hit & (stop > stop0 + 1e-12) & ~part_done, "trail_stop", reason)
        active &= ~hit
        live &= ~hit
        # partial at 1R: half out, stop to break-even
        ph = live & ~part_done & (h >= part_px)
        part_exit = np.where(ph, np.maximum(part_px, o), part_exit)
        part_done |= ph
        stop = np.where(ph, np.maximum(stop, e), stop)
        th = live & (h >= tgt)
        out_px = np.where(th, np.maximum(tgt, o), out_px)
        out_min = np.where(th, t, out_min)
        reason = np.where(th, "target", reason)
        active &= ~th
        live &= ~th
        peak_h = np.where(live, np.maximum(peak_h, h), peak_h)
        trough_l = np.where(live, np.minimum(trough_l, l), trough_l)
        if X.get("be_r"):
            be = live & (peak_h >= e + X["be_r"] * risk_px)
            stop = np.where(be, np.maximum(stop, e), stop)
        if t == EOD:
            out_px = np.where(live, c, out_px)
            out_min = np.where(live, t, out_min)
            reason = np.where(live, "eod", reason)
            active &= ~live
            break
        if t % 5 == 4:                                 # a 5-minute bar closed
            k = t // 5
            c5 = g["C5"][:, k]
            best_c = np.where(live, np.maximum(best_c, c5), best_c)
            atr5 = g["atr5"]
            if X.get("trail_atr"):
                stop = np.where(live & np.isfinite(atr5), np.maximum(stop, best_c - X["trail_atr"] * atr5), stop)
            if X.get("step_lows") and k >= 1:
                armed = (peak_h >= e + (X.get("be_r") or X.get("partial_r") or 1.0) * risk_px)
                lows = g["L5"][:, max(0, k - X["step_lows"] + 1):k + 1].min(axis=1)
                stop = np.where(live & armed & (t >= fm + 4), np.maximum(stop, lows), stop)
            if X.get("chand_atr"):
                stop = np.where(live & np.isfinite(atr5), np.maximum(stop, peak_h - X["chand_atr"] * atr5), stop)
            cond = np.zeros(n, bool)
            why = np.full(n, "", dtype=object)
            if X.get("ema_after_r") is not None:
                cc = live & (peak_h >= e + X["ema_after_r"] * risk_px) & (c5 < g["ema9"][:, k])
                cond |= cc
                why = np.where(cc, "momentum_fade", why)
            if X.get("vol_fade"):
                weak = np.nan_to_num(g["rvol_bar"][:, k], nan=1.0) < 0.5
                weak_run = np.where(live, np.where(weak & (c5 <= best_c), weak_run + 1, 0), weak_run)
                cc = live & (weak_run >= X["vol_fade"])
                cond |= cc
                why = np.where(cc, "volume_fade", why)
            if X.get("structure") and k >= 3:
                lo3 = g["L5"][:, k - 3:k].min(axis=1)
                cc = live & (t >= fm + 4) & (c5 < lo3)
                cond |= cc
                why = np.where(cc, "structure_break", why)
            if X.get("invalid"):
                cc = live & ((c5 < g["vwap5"][:, k]) | (c5 < level_s - 0.1 * np.nan_to_num(g["atr5"])))
                cond |= cc
                why = np.where(cc, "invalidated", why)
            if X.get("time_bars"):
                bars_in = (t + 1 - fm) // 5
                cc = live & (bars_in >= X["time_bars"]) & (peak_h < e + X["time_min_r"] * risk_px)
                cond |= cc
                why = np.where(cc, "time_stop", why)
            pending = np.where(cond, True, pending)
            pend_reason = np.where(cond, why, pend_reason)
    still = active & np.isnan(out_px)
    valid[still] = False
    x = out_px - np.abs(out_px) * SLIP
    ret = (x - e) / np.abs(e)
    if X.get("partial_r") is not None:
        px1 = part_exit - np.abs(part_exit) * SLIP
        r1 = (px1 - e) / np.abs(e)
        ret = np.where(part_done, 0.5 * r1 + 0.5 * ret, ret)
    with np.errstate(invalid="ignore", divide="ignore"):
        mfe = (peak_h - e) / risk_px
        mae = (trough_l - e) / risk_px
    return dict(valid=valid, fill_min=np.where(entered, fm, -1), exit_min=np.where(valid, out_min, -1),
                ret=np.where(valid, ret, np.nan), risk=np.where(valid, risk, np.nan),
                reason=np.where(valid, reason, np.where(entered, "unresolved", "")), mfe=np.where(valid, mfe, np.nan),
                mae=np.where(valid, mae, np.nan), stop_final=stop, stop0=stop0, entry=np.where(entered, e, np.nan))


def r_multiple(ret: np.ndarray, risk: np.ndarray, fee_rt: float = FEE_RT) -> np.ndarray:
    return (ret - fee_rt) / (risk + fee_rt)
