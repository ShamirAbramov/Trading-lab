"""Minute bars -> fixed day x minute arrays (regular session 09:30-16:00 ET = 390 minutes) + pre-market summary.

StockDays holds, per stock: dates (D,), O/H/L/C/V (D, 390) float64, pm_high/pm_vol/pm_last (D,), quality (D,) =
share of real (not filled) minutes. Missing minutes are filled from the previous close with volume 0 and counted
in `quality`, so a thin day is visible and can be excluded (never silently treated as a normal day)."""
from __future__ import annotations

import warnings
from copy import copy
from dataclasses import dataclass, field
from datetime import date, timedelta
from numbers import Number
import re
from typing import Dict, Optional

import numpy as np

from ..core import calendar as cal

N_MIN = 390                 # regular-session minutes
OPEN_MIN = 570              # 09:30 ET in minutes after midnight
PM_FROM = 240               # 04:00 ET
REVIEW_ONLY = (1.5, 7)  # reset features but never rescale from price alone
SPLITS = (2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50)


@dataclass
class StockDays:
    symbol: str
    dates: np.ndarray                 # datetime64[D]
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    pm_high: np.ndarray
    pm_vol: np.ndarray
    pm_last: np.ndarray
    quality: np.ndarray
    splits: list = field(default_factory=list)
    source: str = ""
    reverse_splits: list = field(default_factory=list)      # (date, n) for 1:n reverse splits adjusted
    split_rejected: list = field(default_factory=list)      # (date, n, 'fwd'|'rev') price jumps volume did not confirm

    opening_complete: Optional[np.ndarray] = None
    observed: Optional[np.ndarray] = None
    raw: Optional[StockDays] = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return len(self.dates)


def split_ratio(prev_close: float, open_: float, tol: float = 0.06) -> Optional[float]:
    if not np.isfinite(prev_close) or not np.isfinite(open_) or prev_close <= 0 or open_ <= 0:
        return None
    r = prev_close / open_
    for k in SPLITS + REVIEW_ONLY:
        if abs(r / k - 1) < tol:
            return k
    return None


def _values(column):
    a = np.asarray(column)
    if a.dtype.kind in "bmMc" or (a.dtype.kind == "O" and any(isinstance(x, (bool, np.bool_, date, timedelta, complex,
                                                                           np.complexfloating, np.datetime64, np.timedelta64)) for x in a)):
        raise ValueError("OHLCV requires numeric prices/volume, not bools, dates or complex numbers")
    return a.astype(np.float64, copy=False)


def from_minutes(symbol: str, et_minutes: np.ndarray, dates: np.ndarray, o, h, l, c, v, source: str = "",
                 adjust: bool = True) -> Optional[StockDays]:
    """NYSE regular sessions only; preserve actual shortened sessions as history.

    A shortened session has post-close padding in the fixed 390-slot array, but
    those slots are never observed or eligible for an executable intraday replay.
    adjust=True is retrospective inspection only.
    """
    dates = np.asarray(dates, dtype="datetime64[D]")
    mins = np.asarray(et_minutes)
    if not np.issubdtype(mins.dtype, np.integer) or np.isnat(dates).any():
        raise ValueError("Expected dated integer ET minutes")
    o, h, l, c, v = (_values(x) for x in (o, h, l, c, v))
    unique, inverse = np.unique(dates, return_inverse=True)
    ends = {d: OPEN_MIN + int((cl - op).total_seconds() / 60)
            for d in unique.astype(object) if (s := cal.session(d))
            for op, cl in (s,)}
    day_ends = np.array([ends.get(d, 0) for d in unique.astype(object)])
    keep = (mins >= PM_FROM) & (mins < day_ends[inverse])
    idx = np.flatnonzero(keep)
    idx = idx[np.lexsort((mins[idx], dates[idx]))]
    if ((dates[idx[1:]] == dates[idx[:-1]]) & (mins[idx[1:]] == mins[idx[:-1]])).any():
        raise ValueError("Duplicate symbol/date/minute")
    # Reject malformed OHLC instead of manufacturing highs/lows.
    ok = np.isfinite(v) & (v >= 0)
    for price in (o, h, l, c):
        ok &= np.isfinite(price) & (price > 0)
    ok &= (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
    idx = idx[ok[idx]]
    et_minutes, dates, o, h, l, c, v = (x[idx] for x in (mins, dates, o, h, l, c, v))
    reg = et_minutes >= OPEN_MIN
    if not reg.any():
        return None
    days = np.unique(dates[reg])
    D = len(days)
    di = np.searchsorted(days, dates)
    k = et_minutes - OPEN_MIN
    A = {n: np.full((D, N_MIN), np.nan) for n in "OHLC"}
    Vv = np.zeros((D, N_MIN))
    r = np.where(reg)[0]
    A["O"][di[r], k[r]] = o[r]
    A["H"][di[r], k[r]] = h[r]
    A["L"][di[r], k[r]] = l[r]
    A["C"][di[r], k[r]] = c[r]
    Vv[di[r], k[r]] = v[r]
    real = np.isfinite(A["C"])
    quality = real.mean(axis=1)
    # Never borrow the first later print to impute an earlier price.
    idx = np.maximum.accumulate(np.where(real, np.arange(N_MIN), -1), axis=1)
    fill = np.take_along_axis(A["C"], np.maximum(idx, 0), axis=1)
    for n in "OHLC":
        A[n] = np.where(real, A[n], fill)
    # pre-market 04:00-09:30
    pm = (et_minutes >= PM_FROM) & (et_minutes < OPEN_MIN)
    pm_high = np.full(D, np.nan)
    pm_vol = np.zeros(D)
    pm_last = np.full(D, np.nan)
    if pm.any():
        pdi = np.searchsorted(days, dates[pm])
        inside = (pdi < D) & (days[np.minimum(pdi, D - 1)] == dates[pm])
        pdi, ph, pv, pc = pdi[inside], h[pm][inside], v[pm][inside], c[pm][inside]
        np.fmax.at(pm_high, pdi, ph)
        np.add.at(pm_vol, pdi, pv)
        pm_last[pdi] = pc                      # rows are in time order: the last write is the last print
    sd = StockDays(symbol, days, A["O"], A["H"], A["L"], A["C"], Vv, pm_high, pm_vol, pm_last, quality, source=source,
                   opening_complete=real[:, :5].all(axis=1), observed=real)
    if adjust:
        back_adjust(sd)
    return sd


def consecutive(sd: StockDays) -> np.ndarray:
    days = sd.dates.astype(object)
    return np.array([False] + [cal.prev_trading_day(b) == a for a, b in zip(days, days[1:])])


def candidates(sd: StockDays):
    """Price-only boundaries, known at the open. Never use future volume here."""
    for i in range(1, sd.n):
        pc, op = sd.C[i - 1, -1], sd.O[i, 0]
        k = split_ratio(pc, op)
        kr = None if k else split_ratio(op, pc)
        if k or kr:
            yield i, k or kr, "fwd" if k else "rev"


def back_adjust(sd: StockDays) -> None:
    """Retrospective only. Compare complete sessions in the same share units."""
    if sd.raw is not None:
        return
    f = np.ones(sd.n)
    found, rev, rejected = [], [], []
    dv = sd.V.sum(axis=1)
    # A fully populated grid may still contain provider padding. Zero
    # volume can be legitimate, but is insufficient for split inference.
    complete = (sd.quality == 1) & (sd.V > 0).all(axis=1) & np.isfinite(dv)
    events = list(candidates(sd))
    edges = [0] + [i for i, _, _ in events] + [sd.n]
    linked = consecutive(sd)
    for j, (i, k, direction) in enumerate(events):
        start, end = max(i - 10, edges[j]), min(i + 10, edges[j + 2])
        before = dv[start:i][complete[start:i]]
        after = dv[i:end][complete[i:end]]
        if k in REVIEW_ONLY or not linked[i] or not complete[i-1:i+1].all() or not len(before) or not len(after):
            rejected.append((str(sd.dates[i]), k, direction))
            continue
        ratio = np.median(after) / np.median(before)
        if direction == "fwd" and ratio >= max(0.4 * k, 1.5):
            found.append((str(sd.dates[i]), k))
            f[:i] *= k
        elif direction == "rev" and ratio <= min(2.0 / k, 0.6):
            rev.append((str(sd.dates[i]), k))
            f[:i] /= k
        else:
            rejected.append((str(sd.dates[i]), k, direction))
    sd.reverse_splits, sd.split_rejected = rev, rejected
    if not found and not rev:
        return
    sd.raw = copy(sd)  # arrays below are replaced, never modified in place
    for n in ("O", "H", "L", "C"):
        setattr(sd, n, getattr(sd, n) / f[:, None])
    sd.V = sd.V * f[:, None]
    sd.pm_high = sd.pm_high / f
    sd.pm_last = sd.pm_last / f
    sd.pm_vol = sd.pm_vol * f
    sd.splits = found


def to5(a: np.ndarray, how: str) -> np.ndarray:
    """(D, 390) -> (D, 78) five-minute bars."""
    b = a.reshape(a.shape[0], 78, 5)
    if how == "first":
        return b[:, :, 0]
    if how == "last":
        return b[:, :, -1]
    if how == "max":
        return b.max(axis=2)
    if how == "min":
        return b.min(axis=2)
    return b.sum(axis=2)


def research_timestamps(series):
    """Require explicit timestamps, never infer time units for raw numbers."""
    import pandas as pd
    if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_timedelta64_dtype(series.dtype):
        raise ValueError("ts must be timestamps, not numeric epochs or timedeltas")
    if not pd.api.types.is_datetime64_any_dtype(series.dtype):
        if any(isinstance(value, Number) or isinstance(value, np.timedelta64) for value in series.dropna()):
            raise ValueError("ts must be timestamps, not numeric epochs or timedeltas")
        # Pandas can truncate sub-nanosecond fractions to an exact minute.
        fraction = series.astype("string").str.extract(r"\.(\d+)", expand=False)
        nonzero = fraction.str.contains(r"[1-9]", na=False)
        series = series.mask(nonzero)
    ts = pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    return ts.where(ts.eq(ts.dt.floor("min")))


def from_dataframe(symbol: str, df, source: str = "huggingface-syncster") -> Optional[StockDays]:
    """Frame with UTC minute timestamps and numeric OHLCV. Invalid/missing bars don't count as observed."""
    import pandas as pd
    for key in ("symbol", "ticker"):
        if key in df and (df[key].isna().any() or not df[key].eq(symbol).all()):
            raise ValueError("Unexpected symbol in minute data")
    ts = research_timestamps(df["ts"])
    good = ts.notna()
    if not good.all():
        warnings.warn(f"Excluded {(~good).sum()} missing or off-grid timestamps", RuntimeWarning)
    df = df.loc[good].copy()
    ts = ts.loc[good]
    if ts.duplicated().any():
        raise ValueError("Duplicate symbol/date/minute")
    df = df.assign(_timestamp=ts).sort_values("_timestamp")
    if "is_padded" in df:
        flags = df["is_padded"]
        if not pd.api.types.is_bool_dtype(flags) or flags.isna().any():
            raise ValueError("Expected boolean is_padded flags")
        df = df.loc[~flags].copy()
    ts = df["_timestamp"].dt.tz_convert("America/New_York")
    mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    dates = ts.dt.tz_localize(None).dt.normalize().to_numpy().astype("datetime64[D]")

    def numeric(column):
        col = df[column]
        if (pd.api.types.is_bool_dtype(col.dtype) or pd.api.types.is_timedelta64_dtype(col.dtype)
                or pd.api.types.is_datetime64_any_dtype(col.dtype) or pd.api.types.is_complex_dtype(col.dtype)
                or (col.dtype.kind == "O" and any(isinstance(x, (bool, np.bool_, date, timedelta, complex, np.complexfloating,
                                                           np.datetime64, np.timedelta64)) for x in col.dropna()))):
            raise ValueError(f"{column} must contain numeric market data, not bools, dates or complex numbers")
        return pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)

    return from_minutes(symbol, mins, dates, *(numeric(col) for col in ("open", "high", "low", "close", "volume")),
                        source=source)


def align(sd: StockDays, dates: np.ndarray) -> Dict[str, np.ndarray]:
    """Rows of sd for the given dates (index -1 where the stock has no such day)."""
    pos = np.searchsorted(sd.dates, dates)
    pos = np.minimum(pos, sd.n - 1)
    hit = sd.dates[pos] == dates
    return dict(pos=np.where(hit, pos, -1))
