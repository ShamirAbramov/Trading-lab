"""Research-only reader for the free Hugging Face minute dataset syncster-data/historical-market-data.

Owner 14.12: "חבר את המאגר למנוע הבדיקות ההיסטוריות הקיים" after a quality check (docs/STATUS.md, 14.12).
- No account or key. README: free, for research and education only, as-is; upstream source not named.
- Stocks/ETFs at 1 minute, UTC, 04:00-20:00 ET, data to 23.10.2026 (built 30.10.2026, no updates since).
- Read in place one file at a time and turned into the engine's Series; nothing is stored in the repository.
- Known flaws, handled here: a few files are not split-adjusted before an old split (AAPL before 31.8.2020) ->
  `adjust_splits` back-adjusts prices AND volume on clean n:1 overnight jumps; volume is not split-adjusted in the
  file and its level changes between years (0.3-0.45 of Yahoo's daily volume in 2022-2024 for many names), so
  compare volume only to nearby days. Survivorship bias: delisted stocks are missing.
- Never used by the live robot: it needs pandas + pyarrow (not a dependency of the live system) and the data ends
  in 10.2026. Use it from research jobs (experiments/*) that install them."""
from __future__ import annotations

import io
import time as _time
import urllib.request
from datetime import datetime, timezone
from typing import List, Optional, Sequence, Tuple

from ..core.bars import Bar, Series

REPO = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
SOURCE = "huggingface-syncster"
SPLITS = (2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50)


def file_url(symbol: str) -> str:
    s = symbol.upper()
    return f"{REPO}data/stocks/1m/{s[0] if s[0].isalpha() else '0-9'}/{s}.parquet"


def fetch(symbol: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(file_url(symbol), headers={"User-Agent": "trading-lab research"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            _time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


def split_ratio(prev_close: float, open_: float, tol: float = 0.06) -> Optional[int]:
    """n when the overnight drop prev_close -> open is a clean n:1 split (e.g. 506 -> 127 = 4), else None.
    Reverse splits are left alone (rare in this universe, and a real crash can look like one)."""
    if prev_close <= 0 or open_ <= 0:
        return None
    r = prev_close / open_
    for n in SPLITS:
        if abs(r / n - 1) < tol:
            return n
    return None


def adjust_splits(days: Sequence[Tuple[object, List[list]]]) -> Tuple[List[Tuple[object, List[list]]], List[tuple]]:
    """days: [(day, [[t, o, h, l, c, v], ...]), ...] in time order. Divides prices (and multiplies volume) of every
    day before an unadjusted n:1 split, so the whole history is on today's share basis. Returns (days, splits)."""
    found = []
    for i in range(1, len(days)):
        prev, cur = days[i - 1][1], days[i][1]
        if prev and cur:
            n = split_ratio(prev[-1][4], cur[0][1])
            if n:
                found.append((days[i][0], n))
    if not found:
        return list(days), []
    out = []
    for day, rows in days:
        f = 1
        for sd, n in found:
            if day < sd:
                f *= n
        out.append((day, [[t, o / f, h / f, l / f, c / f, v * f] for t, o, h, l, c, v in rows] if f != 1 else rows))
    return out, found


def series(symbol: str, start: datetime, end: datetime, interval_min: int = 5, extended: bool = False,
           raw: Optional[bytes] = None) -> Series:
    """5-minute (or other) bars for [start, end) from the dataset as an engine Series (bar time = bar open, ET).
    extended=False keeps 09:30-16:00 ET only."""
    import pandas as pd                                   # research jobs only (see the module note)
    df = pd.read_parquet(io.BytesIO(raw if raw is not None else fetch(symbol)),
                         columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= pd.Timestamp(start).tz_convert("UTC")) & (df["ts"] < pd.Timestamp(end).tz_convert("UTC"))]
    d = df.set_index(df["ts"].dt.tz_convert("America/New_York"))
    o = d.resample(f"{interval_min}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    m = o.index.hour * 60 + o.index.minute
    o = o[(m >= 570) & (m < 960)] if not extended else o[(m >= 240) & (m < 1200)]
    o = o[(o["low"] > 0)]
    by_day = []
    for day, g in o.groupby(o.index.date):
        by_day.append((day, [[t, float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)]
                             for t, r in zip(g.index, g.itertuples())]))
    by_day, _ = adjust_splits(by_day)
    bars = []
    for _, rows in by_day:
        for t, op, hi, lo, cl, v in rows:
            hi, lo = max(hi, op, cl), min(lo, op, cl)
            bars.append(Bar(t.to_pydatetime(), op, hi, lo, cl, v))
    return Series(symbol, f"{interval_min}m", bars, source=SOURCE, adjusted=True)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
