"""Replay of one stock over all its days.

For every eligible day the robot is walked through the session moment by moment (clock.moments). At each moment
every strategy of the strategy lab is evaluated on the point-in-time view only; the first moment a strategy's signal
exists is the decision. A signal can only be acted on after the moment it is seen: the fill is the open of the next
minute (execution.entry_fill 'break'), and the trade is then managed by execution.simulate, which walks forward one
minute at a time. The outcome's known-time is the exit minute.

Look-ahead audit: the same strategies are also run once on the full day (the strategy lab's normal vectorised run).
With no look-ahead the two must give the same signal minute on every day. Any difference is counted per strategy
(replay_only / full_only / moved) and printed; the replay always trades on what it saw, never on the full run."""
from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..strategylab import execution as ex
from ..strategylab import features as feat
from ..strategylab import phase as ph
from ..strategylab import strategies as st
from . import clock, scenarios

MINUTE_LEVEL = ("orb1", "orb3", "orb5", "orb10", "orb15", "gap_go")   # read 1-minute closes; others read 5m closes
EXITS = ("fixed2r", "step")
FEAT_NAMES = ("gap", "price", "adv_m", "atr_pct", "rvol_cum", "rvol_bar", "z", "rs", "ext", "day_ret", "spy_ret",
              "qqq_ret", "spy_above", "spy_trend", "spy_rv", "minute", "dist_hod", "slope6", "phase", "earn",
              "qqq_above", "dvol5_m")


def eligible(f: Dict[str, np.ndarray], prev_quality: np.ndarray, dates: np.ndarray, from_date=None) -> np.ndarray:
    """Point-in-time eligibility, from values known before the open only (unlike a whole-day quality filter)."""
    ok = ((np.nan_to_num(prev_quality) >= 0.9) & (np.nan_to_num(f["pc"]) >= 5) & (np.nan_to_num(f["adv20"]) >= 20e6)
          & np.isfinite(f["atr_d"]) & np.isfinite(f["atr5"]) & np.isfinite(f["spy_trend"]))
    if from_date is not None:
        ok &= dates >= from_date
    return ok


def _decision_features(fv, mv, t, rows, P=None) -> Dict[str, np.ndarray]:
    jb = clock.last_bar(t)
    n = len(rows)

    def bar(k):
        if jb < 0:
            return np.full(n, np.nan)
        return fv[k][rows, jb]

    pc = fv["pc"][rows]
    c = mv["C"][rows, t]
    atr5 = fv["atr5"][rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(
            gap=fv["gap"][rows], price=pc, adv_m=fv["adv20"][rows] / 1e6, atr_pct=fv["atr_d"][rows] / pc,
            rvol_cum=bar("rvol_cum"), rvol_bar=bar("rvol_bar"), z=bar("z_move"), rs=bar("rs"),
            ext=(c - fv["vwap1"][rows, t]) / atr5, day_ret=c / pc - 1, spy_ret=bar("spy_ret"), qqq_ret=bar("qqq_ret"),
            spy_above=bar("spy_above"), spy_trend=fv["spy_trend"][rows], spy_rv=fv["spy_rv20"][rows],
            minute=np.full(n, t + 1.0), dist_hod=(np.nanmax(mv["H"][rows, :t + 1], axis=1) - c) / atr5,
            slope6=bar("slope6"), phase=(P[rows, jb].astype(float) if (P is not None and jb >= 0) else np.zeros(n)),
            earn=np.maximum(fv["earn_pre"][rows], np.isfinite(fv["earn_min"][rows])).astype(float),
            qqq_above=bar("qqq_above"),
            dvol5_m=np.nansum(mv["V"][rows, max(0, t - 4):t + 1] * mv["C"][rows, max(0, t - 4):t + 1], axis=1) / 1e6)
    return out


def replay_stock(sd, spy, qqq, sids: Optional[Sequence[str]] = None, earn_pre: Optional[np.ndarray] = None,
                 earn_min: Optional[np.ndarray] = None, from_date=None, ts: Optional[List[int]] = None,
                 audit: bool = True, entries: Sequence[str] = ()) -> Dict:
    """Replays one stock. earn_pre[d] = 1 if an earnings release was public before day d's open; earn_min[d] = minute
    of a release during day d's session (-1 none). Returns decisions (one per strategy-day), audit and timing."""
    T0 = time.time()
    sids = list(sids or [s["id"] for s in st.SPECS])
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    f = feat.build(sd, spy, qqq)
    D = sd.n
    prev_q = np.concatenate([[np.nan], sd.quality[:-1]])
    f["prev_quality"] = prev_q
    f["earn_pre"] = np.zeros(D) if earn_pre is None else np.asarray(earn_pre, dtype=float)
    em = np.full(D, -1.0) if earn_min is None else np.asarray(earn_min, dtype=float)
    m1_full = st.minute_arrays(sd, f)
    elig = eligible(f, prev_q, sd.dates, from_date)
    rows_all = np.where(elig)[0]
    res = dict(sym=sd.symbol, days=int(D), elig_days=int(len(rows_all)), splits=sd.splits)
    if not len(rows_all):
        return res
    # work on the eligible days only (whole-day rows; previous days' values are already inside the features)
    fs = {k: (np.asarray(a)[rows_all] if np.ndim(a) and np.shape(a)[0] == D else a) for k, a in f.items()
          if k != "quality"}
    fs["earn_min"] = em[rows_all]
    ms = {k: a[rows_all] for k, a in m1_full.items()}
    De = len(rows_all)
    seen_t = {s: np.full(De, -1) for s in sids}
    lvl = {s: np.full(De, np.nan) for s in sids}
    stp = {s: np.full(De, np.nan) for s in sids}
    feats: Dict[str, List[np.ndarray]] = {k: [] for k in FEAT_NAMES}
    dec = dict(d=[], sid=[], t=[], level=[], stop=[])
    sid_k = {s: i for i, s in enumerate(sids)}
    minute_set = [s for s in sids if s in MINUTE_LEVEL]
    leaks = 0
    for t in (ts or clock.moments()):
        now = sids if t % 5 == 4 else minute_set
        if not now:
            continue
        fv, mv = clock.view(fs, ms, t)
        P = None
        for s in now:
            out = st.BY_ID[s]["fn"](fv, mv)
            sig = np.asarray(out["sig"])
            new = (sig >= 0) & (seen_t[s] < 0)
            if not new.any():
                continue
            if (sig[new] > t).any():
                leaks += int((sig[new] > t).sum())          # impossible by construction; kept as a tripwire
                new &= sig <= t
            w = np.where(new)[0]
            seen_t[s][w] = t
            lv = np.asarray(out["level"])
            sp = np.asarray(out["stop"])
            lvl[s][w] = lv[w] if lv.ndim else lv
            stp[s][w] = sp[w] if sp.ndim else sp
            ok = np.isfinite(lvl[s][w]) & np.isfinite(stp[s][w])
            w = w[ok]
            if not len(w):
                continue
            if P is None and clock.last_bar(t) >= 0:
                P = ph.classify(fv)
            fx = _decision_features(fv, mv, t, w, P)
            for k in FEAT_NAMES:
                feats[k].append(fx[k])
            dec["d"].append(w)
            dec["sid"].append(np.full(len(w), sid_k[s]))
            dec["t"].append(np.full(len(w), t))
            dec["level"].append(lvl[s][w])
            dec["stop"].append(stp[s][w])
    res["tripwire"] = leaks
    res["t_replay_s"] = round(time.time() - T0, 1)
    # ---- look-ahead audit against the normal full-day run
    if audit:
        full = {s: st.BY_ID[s]["fn"](fs, ms) for s in sids}
        aud = {}
        for s in sids:
            fsg = np.asarray(full[s]["sig"])
            r = seen_t[s]
            aud[s] = dict(both=int(((fsg >= 0) & (r >= 0) & (fsg == r)).sum()),
                          moved=int(((fsg >= 0) & (r >= 0) & (fsg != r)).sum()),
                          full_only=int(((fsg >= 0) & (r < 0)).sum()),
                          replay_only=int(((fsg < 0) & (r >= 0)).sum()))
        res["audit"] = aud
    if not dec["d"]:
        return res
    d = np.concatenate(dec["d"])
    sidx = np.concatenate(dec["sid"])
    tt = np.concatenate(dec["t"])
    side = np.array([st.BY_ID[sids[i]]["side"] for i in sidx])
    level = np.concatenate(dec["level"])
    stop = np.concatenate(dec["stop"])
    # ---- execution (forward in time from the decision)
    g = ex.gather(ms, fs, d, side)
    fill = ex.entry_fill(g, tt, side * level, side * stop, "break")
    R = dict(sym=np.full(len(d), sd.symbol), day=sd.dates[rows_all][d].astype("int64"), sid=sidx.astype(np.int16),
             side=side.astype(np.int8), t=tt.astype(np.int16))
    for xn in EXITS:
        r = ex.simulate(g, fill, side * stop, side * level, xn)
        R["ret_" + xn] = r["ret"].astype(np.float32)
        R["risk_" + xn] = r["risk"].astype(np.float32)
        R["xm_" + xn] = r["exit_min"].astype(np.int16)
        R["why_" + xn] = r["reason"].astype("U14")
        if xn == "fixed2r":
            R["fill"] = r["fill_min"].astype(np.int16)
            R["mfe"] = r["mfe"].astype(np.float32)
            R["mae"] = r["mae"].astype(np.float32)
    for en in entries:                           # delayed entries (confirmation, retest ...) on the same decisions
        base, _, k = en.partition("_d")           # "<method>_d<k>": the same entry filled k minutes later
        fl = ex.entry_fill(g, tt, side * level, side * stop, base)
        if k:
            fl = np.where((fl > 0) & (fl + int(k) <= ex.LAST_FILL), fl + int(k), -1)
        r = ex.simulate(g, fl, side * stop, side * level, "fixed2r")
        R["ret_e_" + en] = r["ret"].astype(np.float32)
        R["risk_e_" + en] = r["risk"].astype(np.float32)
        R["fill_e_" + en] = r["fill_min"].astype(np.int16)
        R["xm_e_" + en] = r["exit_min"].astype(np.int16)
    for k in FEAT_NAMES:
        R["f_" + k] = np.concatenate(feats[k]).astype(np.float32)
    # ---- scenario tags: known at decision time vs known only afterwards
    R.update(scenarios.post_trade(ms, fs, d, side, level, R["fill"], R["xm_fixed2r"], R["why_fixed2r"], sids, sidx))
    res["dec"] = R
    res["missed"] = scenarios.missed_moves(ms, fs, sd.dates[rows_all], seen_t, sids)
    res["t_total_s"] = round(time.time() - T0, 1)
    return res


def invariance_check(sd, spy, qqq, sids, n: int = 20, seed: int = 0, from_date=None) -> Dict:
    """Look-ahead invariance on real data: for n random (day, minute) pairs, replace everything after that minute of
    that day with random prices and volumes, drop later days, and replay that day again. Every decision made at or
    before the minute must be identical (same strategy, moment, level, stop and features)."""
    from ..strategylab.data import StockDays
    rng = np.random.default_rng(seed)
    days = np.where(sd.dates >= (from_date if from_date is not None else sd.dates[0]))[0]
    checked = diff = 0
    for d in rng.choice(days[30:], size=min(n, max(0, len(days) - 30)), replace=False):
        m = int(rng.integers(10, 300))
        cut = lambda a: np.array(a[:d + 1], copy=True)  # noqa: E731
        clean = StockDays(sd.symbol, cut(sd.dates), *(cut(getattr(sd, k)) for k in "OHLCV"), cut(sd.pm_high),
                          cut(sd.pm_vol), cut(sd.pm_last), cut(sd.quality))
        bad = StockDays(sd.symbol, cut(sd.dates), *(cut(getattr(sd, k)) for k in "OHLCV"), cut(sd.pm_high),
                        cut(sd.pm_vol), cut(sd.pm_last), cut(sd.quality))
        for k in "OHLC":
            a = getattr(bad, k)
            a[d, m + 1:] = a[d, m] * (1 + rng.normal(0, 0.05, a.shape[1] - m - 1))
        bad.H[d] = np.maximum.reduce([bad.H[d], bad.O[d], bad.C[d]])
        bad.L[d] = np.minimum.reduce([bad.L[d], bad.O[d], bad.C[d]])
        bad.V[d, m + 1:] = rng.integers(1, 10 ** 7, bad.V.shape[1] - m - 1)
        ts = [t for t in clock.moments() if t <= m]
        a = replay_stock(clean, spy, qqq, sids, from_date=sd.dates[d], ts=ts, audit=False)
        b = replay_stock(bad, spy, qqq, sids, from_date=sd.dates[d], ts=ts, audit=False)
        checked += 1

        def key(r):
            R = r.get("dec")
            if not R:
                return []
            return sorted(zip(R["sid"].tolist(), R["t"].tolist(),
                              *[np.round(np.nan_to_num(R["f_" + f].astype(float), nan=-999.0), 6).tolist() for f in FEAT_NAMES]))
        if key(a) != key(b):
            diff += 1
    return dict(checked=checked, changed=diff)
