"""Move-phase classifier (spec section 3): one of 10 states per 5-minute bar, from measured inputs only.

States (long side; a falling stock mostly reads 1/2/10):
  1 normal            nothing unusual
  2 unusual           RVOLbar >= 2 or |z_move| >= 1.5 (move since the open vs the same time on the previous 20 days)
  3 developing        z_move >= 2, rising over 30 min, above VWAP, RVOLcum >= 1.5, no breakout yet
  4 breakout          first close above the previous high of day (from bar 3) on RVOLbar >= 1.5
  5 pullback          after a breakout: >= 1 ATR5 under the high of day, still above VWAP
  6 continuation      after a breakout and a pullback: a close above the previous high of day again
  7 acceleration      after a breakout: new-high close with a 30-min rise >= 3 ATR5 on RVOLbar >= 1.5
  8 weakening         after a breakout: no new high for 6+ bars, 30-min slope <= 0, RVOLbar < 1, above VWAP
  9 exhaustion        >= 4 ATR5 over VWAP and (RVOLbar >= 3 with an upper wick >= 50% of the bar, or RSI >= 85)
 10 possible reversal after a breakout: a close under VWAP
Priority when several hold: 10, 9, 4, 7, 6, 5, 8, 3, 2, 1. Bar j uses bars 0..j of the day and earlier days only."""
from __future__ import annotations

from typing import Dict

import numpy as np

NAMES_HE = {1: "מסחר רגיל", 2: "פעילות חריגה ראשונית", 3: "התפתחות מומנטום", 4: "פריצה", 5: "תיקון",
            6: "המשך מגמה", 7: "האצה נוספת", 8: "היחלשות מומנטום", 9: "מיצוי תנועה", 10: "היפוך מגמה אפשרי"}


def classify(f: Dict[str, np.ndarray]) -> np.ndarray:
    C, H, L, O = f["C5"], f["H5"], f["L5"], f["O5"]
    D, NB = C.shape
    atr = f["atr5"][:, None]
    vw = f["vwap5"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ext = (C - vw) / atr
        rng = H - L
        wick = (H - np.fmax(O, C)) / np.where(rng > 0, rng, np.nan)
    rvb = np.nan_to_num(f["rvol_bar"], nan=0.0)
    rvc = np.nan_to_num(f["rvol_cum"], nan=0.0)
    z = np.nan_to_num(f["z_move"], nan=0.0)
    rsi = np.nan_to_num(f["rsi"], nan=50.0)
    ext = np.nan_to_num(ext, nan=0.0)
    wick = np.nan_to_num(wick, nan=0.0)
    hod_prev = f["hod_prev"]
    out = np.ones((D, NB), dtype=np.int8)
    broke = np.zeros(D, bool)
    pulled = np.zeros(D, bool)
    last_hi = np.full(D, -1)
    ok_atr = np.isfinite(f["atr5"]) & (f["atr5"] > 0)
    for j in range(NB):
        c = C[:, j]
        above = c > vw[:, j]
        hp = hod_prev[:, j]
        newhi = np.nan_to_num(c > hp, nan=0).astype(bool) if j > 0 else np.zeros(D, bool)
        if j >= 6:
            s6 = np.nan_to_num((c - C[:, j - 6]) / f["atr5"], nan=0.0)
        else:
            s6 = np.nan_to_num((c - O[:, 0]) / f["atr5"], nan=0.0)
        dd = np.nan_to_num((np.fmax(hp, H[:, j]) - c) / f["atr5"], nan=0.0) if j > 0 else np.zeros(D)
        st = np.ones(D, dtype=np.int8)
        unusual = (rvb[:, j] >= 2) | (np.abs(z[:, j]) >= 1.5)
        st[unusual] = 2
        dev = (~broke) & (z[:, j] >= 2) & (s6 > 0) & above & (rvc[:, j] >= 1.5)
        st[dev] = 3
        age = np.where(last_hi >= 0, j - last_hi, 0)
        weak = broke & (age >= 6) & (s6 <= 0) & (rvb[:, j] < 1) & above
        st[weak] = 8
        pb = broke & (dd >= 1.0) & above
        st[pb] = 5
        cont = broke & pulled & newhi
        st[cont] = 6
        acc = broke & newhi & (s6 >= 3) & (rvb[:, j] >= 1.5)
        st[acc] = 7
        first_bo = (~broke) & (j >= 3) & newhi & (rvb[:, j] >= 1.5)
        st[first_bo] = 4
        exh = (ext[:, j] >= 4) & (((rvb[:, j] >= 3) & (wick[:, j] >= 0.5)) | (rsi[:, j] >= 85))
        st[exh] = 9
        rev = broke & (~above)
        st[rev] = 10
        st[~ok_atr] = 1
        out[:, j] = st
        # update memory after classifying bar j
        pulled = pulled | pb
        broke = broke | first_bo
        last_hi = np.where(newhi | first_bo, j, last_hi)
    return out
