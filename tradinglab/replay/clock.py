"""Replay moments and the point-in-time view.

A replay moment is the close of 1-minute bar t of a regular session (t = 0..389, minute 0 = 09:30-09:31 ET).
At moment t the robot may know: every earlier day in full, today's pre-market, and today's minutes 0..t.
5-minute bar j is known once its last minute 5j+4 has closed.

`view(f, m1, t)` returns copies in which every intraday value after moment t is NaN. Day-level values are allowed only
if they are on the PRE_OPEN whitelist (computed from earlier days or known at the open); an unknown day-level key
raises, so a new feature cannot slip into the replay without someone deciding when it is known. `quality` (share of
real minutes in the WHOLE day) is future information and is replaced by the share of real minutes so far."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

N_MIN = 390
NB = 78

# day-level arrays known before or at the open (all computed from previous days, the pre-market or the opening print)
PRE_OPEN = {
    "pc", "pdh", "pdl", "open", "gap", "atr_d", "adv20", "h20", "h52", "sma50", "sma200", "ret20",
    "pm_high", "pm_vol", "pm_last", "atr5", "spy_trend", "spy_rv20",
    # replay extras
    "earn_pre", "prev_quality",
}
FUTURE_DAY = {"quality"}          # day-level but only known after the close -> rebuilt from minutes so far
EVENT_MIN = {"earn_min"}          # minute of an event during the session: visible only once that minute has passed


class LookAheadError(RuntimeError):
    pass


def last_bar(t: int) -> int:
    """Index of the last COMPLETED 5-minute bar at moment t (-1 if none yet)."""
    return (t + 1) // 5 - 1


def moments(minute_steps_until: int = 120, last: int = 359) -> List[int]:
    """Replay moments: every minute while minute-level setups can fire, then every 5-minute close.
    The last moment is 15:29 (fills stop at 15:30)."""
    ts = list(range(0, min(minute_steps_until, last + 1)))
    ts += [t for t in range(minute_steps_until, last + 1) if t % 5 == 4]
    return sorted(set(ts))


def _mask_cols(a: np.ndarray, keep: int) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    if keep + 1 < out.shape[1]:
        out[:, max(keep + 1, 0):] = np.nan
    return out


def view(f: Dict[str, np.ndarray], m1: Dict[str, np.ndarray], t: int,
         day_rows: np.ndarray = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Point-in-time copies of features f and minute arrays m1 at moment t, for all days at once (each day is cut at
    its own minute t). day_rows: optional subset of day indices (rows) to return."""
    jb = last_bar(t)
    rows = slice(None) if day_rows is None else day_rows
    fv: Dict[str, np.ndarray] = {}
    for k, a in f.items():
        a = np.asarray(a)
        if a.ndim == 2 and a.shape[1] == NB:
            fv[k] = _mask_cols(a[rows], jb)
        elif a.ndim == 2 and a.shape[1] == N_MIN:
            fv[k] = _mask_cols(a[rows], t)
        elif a.ndim == 1:
            if k in EVENT_MIN:
                v = np.asarray(a[rows], dtype=np.float64)
                fv[k] = np.where((v >= 0) & (v <= t), v, np.nan)
            elif k in PRE_OPEN:
                fv[k] = np.array(a[rows], copy=True)
            elif k in FUTURE_DAY:
                continue
            else:
                raise LookAheadError(f"day-level feature '{k}' is not on the pre-open whitelist")
        else:
            raise LookAheadError(f"feature '{k}' has an unknown shape {a.shape}")
    mv = {}
    for k, a in m1.items():
        mv[k] = _mask_cols(np.asarray(a)[rows], t)
    vv = mv.get("V")
    if vv is not None:
        fv["quality_sofar"] = np.nanmean(np.where(np.isfinite(vv[:, :t + 1]), vv[:, :t + 1] > 0, 0), axis=1)
    return fv, mv


def check_no_future(fv: Dict[str, np.ndarray], mv: Dict[str, np.ndarray], t: int) -> None:
    """Raise if any intraday value after moment t is visible (used by tests and the audit)."""
    jb = last_bar(t)
    for k, a in list(fv.items()) + list(mv.items()):
        if a.ndim == 2 and a.shape[1] == NB and jb + 1 < NB and np.isfinite(a[:, jb + 1:]).any():
            raise LookAheadError(f"{k}: 5-minute values after bar {jb} are visible at minute {t}")
        if a.ndim == 2 and a.shape[1] == N_MIN and t + 1 < N_MIN and np.isfinite(a[:, t + 1:]).any():
            raise LookAheadError(f"{k}: minute values after minute {t} are visible")


def iter_moments(ts: Iterable[int] = None):
    for t in (ts if ts is not None else moments()):
        yield t
