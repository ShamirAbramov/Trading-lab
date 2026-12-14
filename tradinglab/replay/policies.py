"""Replay policies taken from outside research, implemented from the source's own rules.

orb_sip: "A Profitable Day Trading Strategy For The U.S. Equity Market" (Zarattini, Barbon, Aziz, 2024; Concretum
Research / SSRN 4729284), rules as stated in the paper:
  universe   open > $5, 14-day average volume >= 1,000,000 shares, 14-day ATR > $0.50
  in play    relative volume = first 5-minute volume / average first 5-minute volume of the previous 14 days >= 1.0;
             only the top 20 by relative volume that day
  direction  first 5-minute candle up -> long only (stop-buy at its high); down -> short only (stop-sell at its low);
             open == close -> no trade
  stop       10% of the 14-day ATR from the executed entry price
  exit       stop, or the session close (16:00)
  sizing     risk 1% of capital per position, total leverage at most 4x; costs in the paper: $0.0035 per share
Point in time: everything used for the decision is known when the first 5-minute candle closes (09:35): previous days'
volume and ATR, today's first candle. The entry is a stop order that fills only when a later minute trades through the
level; a minute that opens beyond the level fills at its open. If the stop is touched in the entry minute the trade is
counted as stopped (worst case); same_minute="next" checks the stop only from the next minute (best case), so the
two bracket what a tick-level test would give."""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..strategylab.features import prior_mean
from . import clock

FIRST = 4            # minute index whose close completes the first 5-minute candle


def orb_sip_candidates(sd) -> Dict[str, np.ndarray]:
    """Per day of one stock: eligibility, direction, relative volume, entry level and ATR, all known at 09:35."""
    O, H, L, C, V = sd.O, sd.H, sd.L, sd.C, sd.V
    D = sd.n
    dH, dL, dC = np.nanmax(H, 1), np.nanmin(L, 1), C[:, -1]
    pc = np.concatenate([[np.nan], dC[:-1]])
    tr = np.fmax(dH - dL, np.fmax(np.abs(dH - pc), np.abs(dL - pc)))
    atr14 = prior_mean(tr, 14, 14)                      # previous 14 days only
    vol14 = prior_mean(V.sum(1), 14, 14)
    v5 = V[:, :5].sum(1)
    v5_avg = prior_mean(v5, 14, 14)
    # today's first candle through the point-in-time view (raises if anything later were visible)
    _, mv = clock.view({}, dict(O=O, H=H, L=L, C=C, V=V), FIRST)
    clock.check_no_future({}, mv, FIRST)
    o0, c4 = mv["O"][:, 0], mv["C"][:, FIRST]
    h5, l5 = np.nanmax(mv["H"][:, :5], 1), np.nanmin(mv["L"][:, :5], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rvol = v5 / v5_avg
    side = np.where(c4 > o0, 1, np.where(c4 < o0, -1, 0))
    elig = (o0 > 5) & (vol14 >= 1e6) & (atr14 > 0.5) & (rvol >= 1.0) & (side != 0) & np.isfinite(rvol)
    return dict(elig=elig, side=side, rvol=rvol, level=np.where(side > 0, h5, l5), atr=atr14, open=o0, vol14=vol14)


def orb_sip_trade(sd, d: int, side: int, level: float, atr: float, slip_px: float = 0.0,
                  same_minute: str = "worst") -> Dict[str, float]:
    """One stop-entry trade on day d (minutes 5..389). Returns gross return (side-adjusted, before commissions),
    stop distance as a share of entry, fill and exit minutes. slip_px: adverse price slippage per fill, in dollars."""
    O, H, L, C = sd.O[d], sd.H[d], sd.L[d], sd.C[d]
    s = side
    for t in range(FIRST + 1, 390):
        hit = (H[t] >= level) if s > 0 else (L[t] <= level)
        if not hit:
            continue
        raw = max(O[t], level) if s > 0 else min(O[t], level)
        entry = raw + s * slip_px
        stop = entry - s * 0.1 * atr
        # stop touched in the entry minute -> stopped (worst case)
        for u in range(t if same_minute == "worst" else t + 1, 390):
            if (L[u] <= stop) if s > 0 else (H[u] >= stop):
                px = (min(O[u], stop) if s > 0 else max(O[u], stop)) if u > t else stop
                ex = px - s * slip_px
                return dict(ret=s * (ex - entry) / entry, risk=0.1 * atr / entry, fill=t, exit=u, why="stop",
                            entry=entry)
        ex = C[389] - s * slip_px
        return dict(ret=s * (ex - entry) / entry, risk=0.1 * atr / entry, fill=t, exit=389, why="close", entry=entry)
    return dict(ret=np.nan, risk=np.nan, fill=-1, exit=-1, why="no_fill", entry=np.nan)
