"""Scenario tags for replay experience.

Two kinds, kept apart so a tag never becomes a hidden input:
  ctx_*   known at the decision moment (may be used by a policy)  - from the decision features
  post_*  known only afterwards (for grouping results, never as an input) - from later bars / the day's close

Owner's list (14.12): openings, earnings days, market crashes, up and down markets, true and false breakouts, trend
changes, news spikes, high volatility, missed opportunities, losing streaks, low liquidity."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..strategylab import strategies as st

CTX_HE = {
    "ctx_opening": "פתיחת מסחר (30 הדקות הראשונות)",
    "ctx_earnings": "יום דוחות (דוח פורסם לפני ההחלטה)",
    "ctx_news_spike": "זינוק חדשות (פער של 8% ומעלה)",
    "ctx_bull": "שוק עולה (SPY מעל ממוצע 50 יום)",
    "ctx_bear": "שוק יורד (SPY מתחת לממוצע 50 יום)",
    "ctx_mkt_weak_now": "השוק יורד באותו רגע (SPY מינוס 1% מהפתיחה)",
    "ctx_high_vol": "תנודתיות גבוהה (SPY מעל 25% שנתי)",
    "ctx_low_liq": "נזילות נמוכה (מחזור יומי ממוצע מתחת 50 מיליון דולר)",
    "ctx_trend_change": "שינוי מגמה (SPY חצה את ממוצע 50 יום ב-3 הימים האחרונים)",
}
POST_HE = {
    "post_crash_day": "יום קריסה (SPY ירד 3% ומעלה באותו יום)",
    "post_bo_true": "פריצה אמיתית",
    "post_bo_false": "פריצת שווא (חזר מתחת לרמה תוך 30 דקות)",
    "post_losing_streak": "אחרי רצף של 3 הפסדים ומעלה בחשבון",
}


def ctx_tags(F: Dict[str, np.ndarray], trend_change: np.ndarray = None) -> Dict[str, np.ndarray]:
    """F: decision features (arrays named like engine.FEAT_NAMES)."""
    nz = lambda a, v=0.0: np.nan_to_num(np.asarray(a, dtype=float), nan=v)  # noqa: E731
    out = dict(
        ctx_opening=nz(F["minute"], 999) <= 30,
        ctx_earnings=nz(F["earn"]) > 0,
        ctx_news_spike=np.abs(nz(F["gap"])) >= 0.08,
        ctx_bull=nz(F["spy_trend"]) > 0,
        ctx_bear=nz(F["spy_trend"]) < 0,
        ctx_mkt_weak_now=nz(F["spy_ret"]) <= -0.01,
        ctx_high_vol=nz(F["spy_rv"]) >= 0.25,
        ctx_low_liq=nz(F["adv_m"], 1e9) < 50,
    )
    if trend_change is not None:
        out["ctx_trend_change"] = np.asarray(trend_change, bool)
    return out


def post_trade(ms, fs, d, side, level, fill, xm, why, sids: Sequence[str], sidx) -> Dict[str, np.ndarray]:
    """True / false breakout for long breakout-type setups: after the fill, a 1-minute close back under the broken
    level within 30 minutes = false breakout. -1 = not a breakout setup or no fill."""
    n = len(d)
    fam = np.array([st.BY_ID[sids[i]]["family"] for i in sidx])
    is_bo = (side > 0) & np.isin(fam, ["opening", "intraday"]) & (fill > 0)
    bo = np.full(n, -1, dtype=np.int8)
    C = ms["C"]
    for i in np.where(is_bo)[0]:
        a = int(fill[i])
        b = min(a + 30, 389)
        seg = C[d[i], a:b + 1]
        bo[i] = 1 if np.nanmin(seg) < level[i] else 0
    return dict(post_bo_false=(bo == 1).astype(np.int8), post_bo_true=(bo == 0).astype(np.int8))


def missed_moves(ms, fs, dates, seen_t: Dict[str, np.ndarray], sids: Sequence[str]) -> List[tuple]:
    """Big intraday up-moves (open -> high >= 6%, high after 10:00) and whether any long setup was seen before the
    move was half done. Returns rows (day, gain, half_minute, first_long_decision_minute or -1, strategy or '')."""
    H, O = ms["H"], ms["O"]
    O0 = O[:, 0]
    hi = np.nanmax(H, axis=1)
    hi_i = np.nanargmax(np.where(np.isfinite(H), H, -np.inf), axis=1)
    gain = hi / O0 - 1
    rows = []
    longs = [s for s in sids if st.BY_ID[s]["side"] > 0]
    for dd in np.where((gain >= 0.06) & (hi_i >= 30))[0]:
        half = O0[dd] + 0.5 * (hi[dd] - O0[dd])
        hm = int(np.argmax(H[dd] >= half))
        first, who = -1, ""
        for s in longs:
            t = int(seen_t[s][dd])
            if 0 <= t and (first < 0 or t < first):
                first, who = t, s
        rows.append((str(dates[dd]), float(gain[dd]), hm, first, who))
    return rows
