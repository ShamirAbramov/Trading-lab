"""Virtual account simulator for the A-D comparison (spec section 9): same start, risk, limits and costs for all.

Trades are intraday (fill and exit on the same day). Per day, in fill-time order: positions whose exit came
first are closed, then a new trade is sized to risk RISK of current equity incl. round-trip fees
(size = risk / (risk fraction + fees)), capped at MAX_POS of equity and at free cash (no leverage),
at most MAX_OPEN at once, one trade per stock per day."""
from __future__ import annotations

from typing import Dict

import numpy as np

from .execution import FEE_RT
from .stats import monte_carlo_dd

START = 20000.0
RISK = 0.005
MAX_OPEN = 3
MAX_POS = 0.5


def run(day, sym, fill_min, exit_min, ret, risk, fee_rt: float = FEE_RT, start: float = START, risk_pct: float = RISK,
        max_open: int = MAX_OPEN, max_pos: float = MAX_POS, all_days=None) -> Dict:
    day = np.asarray(day)
    order = np.lexsort((np.asarray(fill_min), day))
    eq = start
    curve_days, curve = [], []
    pnls, rs = [], []
    fees = 0.0
    used = 0.0
    taken = 0
    days = np.unique(day) if all_days is None else np.asarray(all_days)
    by = {}
    for i in order:
        by.setdefault(day[i], []).append(i)
    for d in days:
        idx = by.get(d, [])
        open_ = []                    # (exit_min, size, i)
        seen = set()
        day_pnl = 0.0
        for i in idx:
            fm = fill_min[i]
            still = []
            for xm, sz, k in open_:
                if xm <= fm:
                    p = sz * (ret[k] - fee_rt)
                    day_pnl += p
                    pnls.append(p)
                    rs.append((ret[k] - fee_rt) / (risk[k] + fee_rt))
                    used += sz * (xm - fill_min[k])
                else:
                    still.append((xm, sz, k))
            open_ = still
            if sym[i] in seen or len(open_) >= max_open or not np.isfinite(ret[i]):
                continue
            cur = eq + day_pnl
            size = min(risk_pct * cur / (risk[i] + fee_rt), max_pos * cur, cur - sum(s for _, s, _ in open_))
            if size <= 0:
                continue
            seen.add(sym[i])
            fees += size * fee_rt
            open_.append((exit_min[i], size, i))
            taken += 1
        for xm, sz, k in open_:
            p = sz * (ret[k] - fee_rt)
            day_pnl += p
            pnls.append(p)
            rs.append((ret[k] - fee_rt) / (risk[k] + fee_rt))
            used += sz * (xm - fill_min[k])
        eq += day_pnl
        curve_days.append(d)
        curve.append(eq)
    curve = np.array(curve)
    daily = np.diff(np.concatenate([[start], curve])) if len(curve) else np.array([])
    peak = np.maximum.accumulate(np.concatenate([[start], curve]))
    dd = float(np.max((peak - np.concatenate([[start], curve])) / peak)) if len(curve) else 0.0
    dret = daily / np.concatenate([[start], curve[:-1]]) if len(curve) else np.array([])
    pn = np.array(pnls)
    rs = np.array(rs)
    w, l = pn[pn > 0], pn[pn <= 0]
    streak = best = 0
    for x in pn:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    out = dict(start=start, end=float(curve[-1]) if len(curve) else start, trades=int(taken),
               net_return_pct=float(100 * ((curve[-1] if len(curve) else start) / start - 1)),
               win=float((pn > 0).mean()) if len(pn) else None,
               exp_r=float(rs.mean()) if len(rs) else None,
               avg_win_ils=float(w.mean()) if len(w) else None, avg_loss_ils=float(l.mean()) if len(l) else None,
               pf=float(w.sum() / -l.sum()) if len(l) and l.sum() < 0 else None,
               max_dd_pct=float(100 * dd),
               sharpe=float(dret.mean() / dret.std() * np.sqrt(252)) if len(dret) > 5 and dret.std() > 0 else None,
               sortino=float(dret.mean() / dret[dret < 0].std() * np.sqrt(252)) if (dret < 0).sum() > 5 else None,
               max_loss_streak=int(best), fees_ils=float(fees),
               capital_use_pct=float(100 * used / (max(1, len(days)) * 390 * start)),
               days=int(len(days)))
    out["mc"] = monte_carlo_dd(daily, start) if len(daily) > 5 else {}
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
    out["_daily"] = daily
    out["_days"] = curve_days
    return out
