"""Minute bars -> fixed day x minute arrays (regular session 09:30-16:00 ET = 390 minutes) + pre-market summary.

StockDays holds, per stock: dates (D,), O/H/L/C/V (D, 390) float64, pm_high/pm_vol/pm_last (D,), quality (D,) =
share of real (not filled) minutes. Missing minutes are filled from the previous close with volume 0 and counted
in `quality`, so a thin day is visible and can be excluded (never silently treated as a normal day)."""
from __future__ import annotations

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

    @property
    def n(self) -> int:
        return len(self.dates)


def split_ratio(prev_close: float, open_: float, tol: float = 0.06) -> Optional[int]:
    if not prev_close or not open_ or prev_close <= 0 or open_ <= 0:
        return None
    r = prev_close / open_
    for k in SPLITS:
        if abs(r / k - 1) < tol:
            return k
    return None


def from_minutes(symbol: str, et_minutes: np.ndarray, dates: np.ndarray, o, h, l, c, v, source: str = "",
                 adjust: bool = True) -> Optional[StockDays]:
    """et_minutes: minute of day in ET (int), dates: datetime64[D] ET date per row, rows in time order."""
    def values(x):
        arr = np.asarray(x)
        if arr.dtype.kind in "bmM":
            raise ValueError("OHLCV requires numeric prices/volume, not bools or dates")
        if arr.dtype.kind == "O" and any(isinstance(x, (bool, np.bool_, date, timedelta, np.datetime64, np.timedelta64))
                                        for x in arr):
            raise ValueError("OHLCV requires numeric prices/volume, not bools or dates")
        return arr.astype(np.float64, copy=False)
    o, h, l, c, v = (values(x) for x in (o, h, l, c, v))
    ok = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c) & (l > 0) & (o > 0) & (c > 0)
    ok &= np.isfinite(v) & (v >= 0)
    et_minutes, dates, o, h, l, c, v = et_minutes[ok], dates[ok], o[ok], h[ok], l[ok], c[ok], v[ok]
    h = np.maximum.reduce([h, o, c])
    l = np.minimum.reduce([l, o, c])
    v = np.where(np.isfinite(v) & (v > 0), v, 0.0)
    reg = (et_minutes >= OPEN_MIN) & (et_minutes < OPEN_MIN + N_MIN)
    if reg.any():
        reg_days, day_indices = np.unique(dates, return_inverse=True)
        ends = {x: 9 * 60 + 30 + int((x_close - x_open).total_seconds() / 60)
                for x in reg_days.astype("datetime64[D]").tolist()
                if (session := cal.session(x))
                for x_open, x_close in (session,)}
        day_ends = np.array([ends.get(d, 0) for d in reg_days.astype("datetime64[D]").tolist()])
        reg &= et_minutes < day_ends[day_indices]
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
    # fill gaps inside a day: previous close (or the first real open for leading gaps)
    C = A["C"]
    idx = np.where(real, np.arange(N_MIN)[None, :], -1)
    np.maximum.accumulate(idx, axis=1, out=idx)
    first = np.argmax(real, axis=1)
    lead = idx < 0
    rows = np.arange(D)[:, None]
    prev_c = C[rows, np.where(lead, first[:, None], idx)]
    first_open = A["O"][np.arange(D), first]
    fill = np.where(lead, first_open[:, None], prev_c)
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
                   opening_complete=real[:, :5].all(axis=1))
    if adjust:
        back_adjust(sd)
    return sd


def back_adjust(sd: StockDays) -> None:
    """Adjust earlier days for splits so prices are continuous (41-item list, item 31).

    n:1 split: a clean overnight DROP (previous close / next open within 6% of n). 1:n reverse split: a clean
    overnight JUMP of n. Raw share volume confirms a split: after an n:1 split the median daily volume of the next
    sessions (the split day included, up to 10) is at least max(0.4 n, 1.5) times the median of the 10 before; after
    a 1:n reverse split it is at most min(2 / n, 0.6) times. A drop or jump that volume does not confirm is a real move or a data
    error, not a split: it is left as it is and listed in split_rejected. Where there is no volume before the jump,
    an n:1 drop is still adjusted (as before) and a 1:n jump is left as it is and listed."""
    f = np.ones(sd.n)
    found, rev, rejected = [], [], []
    dv = sd.V.sum(axis=1)
    for i in range(1, sd.n):
        pc, op = sd.C[i - 1, -1], sd.O[i, 0]
        k = split_ratio(pc, op)
        kr = None if k else split_ratio(op, pc)
        if not k and not kr:
            continue
        before = dv[max(0, i - 10):i]
        before = before[before > 0]
        after = dv[i:i + 10]
        after = after[after > 0]
        vr = float(np.median(after) / np.median(before)) if len(before) and len(after) else None
        if k:
            if vr is None or vr >= max(0.4 * k, 1.5):
                found.append((str(sd.dates[i]), k))
                f[:i] *= k
            else:
                rejected.append((str(sd.dates[i]), k, "fwd"))
        else:
            if vr is not None and vr <= min(2.0 / kr, 0.6):
                rev.append((str(sd.dates[i]), kr))
                f[:i] /= kr
            else:
                rejected.append((str(sd.dates[i]), kr, "rev"))
    sd.reverse_splits, sd.split_rejected = rev, rejected
    if not found and not rev:
        return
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
    ts = research_timestamps(df["ts"])
    df = df.loc[ts.notna()].copy()
    ts = ts.loc[ts.notna()]
    if ts.duplicated().any():
        raise ValueError("Duplicate symbol/date/minute")
    df = df.assign(_timestamp=ts).sort_values("_timestamp")
    ts = df["_timestamp"].dt.tz_convert("America/New_York")
    mins = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    dates = ts.dt.tz_localize(None).dt.normalize().to_numpy().astype("datetime64[D]")

    def numeric(column):
        col = df[column]
        if (pd.api.types.is_bool_dtype(col.dtype) or pd.api.types.is_timedelta64_dtype(col.dtype)
                or pd.api.types.is_datetime64_any_dtype(col.dtype)
                or (col.dtype.kind == "O" and any(isinstance(x, (bool, np.bool_, date, timedelta,
                                                           np.datetime64, np.timedelta64)) for x in col.dropna()))):
            raise ValueError(f"{column} must contain numeric market data, not bools or dates")
        return pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)

    return from_minutes(symbol, mins, dates, *(numeric(col) for col in ("open", "high", "low", "close", "volume")),
                        source=source)


def align(sd: StockDays, dates: np.ndarray) -> Dict[str, np.ndarray]:
    """Rows of sd for the given dates (index -1 where the stock has no such day)."""
    pos = np.searchsorted(sd.dates, dates)
    pos = np.minimum(pos, sd.n - 1)
    hit = sd.dates[pos] == dates
    return dict(pos=np.where(hit, pos, -1))
