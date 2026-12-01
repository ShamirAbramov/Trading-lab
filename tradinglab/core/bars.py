"""OHLCV bars: validation, loading (generic CSV / Binance klines / .zip), resampling."""
from __future__ import annotations

import csv
import glob
import io
import os
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Iterable, List, Sequence

TIME_KEYS = ("time", "timestamp", "open_time", "date", "datetime")


@dataclass(frozen=True, slots=True)
class Bar:
    time: datetime          # bar OPEN time, timezone-aware
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self):
        if self.time.utcoffset() is None:
            raise ValueError(f"Bar time must be timezone-aware: {self.time!r}")
        prices = (self.open, self.high, self.low, self.close)
        if not all(isfinite(x) and x > 0 for x in prices):
            raise ValueError(f"Invalid prices at {self.time}: {prices}")
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError(f"Inconsistent OHLC at {self.time}: {prices}")
        if not isfinite(self.volume) or self.volume < 0:
            raise ValueError(f"Invalid volume at {self.time}: {self.volume}")


def parse_time(value: str) -> datetime:
    """ISO-8601 with offset, or epoch seconds / milliseconds / microseconds (UTC)."""
    s = value.strip()
    try:
        n = float(s)
    except ValueError:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.utcoffset() is None:
            raise ValueError(f"Timestamp without timezone: {value!r} (add +00:00 or Z)")
        return dt
    if n > 1e17:
        n /= 1e9   # nanoseconds
    elif n > 1e14:
        n /= 1e6   # microseconds (Binance spot from 2025)
    elif n > 1e11:
        n /= 1e3   # milliseconds
    return datetime.fromtimestamp(n, tz=timezone.utc)


def _rows_from_text(text: str) -> List[Bar]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    first = lines[0].split(",")[0].strip()
    headerless = first.replace(".", "", 1).isdigit()
    out: List[Bar] = []
    if headerless:
        # Binance kline layout: open_time, open, high, low, close, volume, close_time, ...
        for row in csv.reader(lines):
            out.append(Bar(parse_time(row[0]), float(row[1]), float(row[2]),
                           float(row[3]), float(row[4]), float(row[5])))
        return out
    reader = csv.DictReader(lines)
    fields = {f.strip().lower(): f for f in (reader.fieldnames or [])}
    tkey = next((fields[k] for k in TIME_KEYS if k in fields), None)
    missing = [k for k in ("open", "high", "low", "close", "volume") if k not in fields]
    if tkey is None or missing:
        raise ValueError(f"CSV needs a time column {TIME_KEYS} and {missing or 'OHLCV'}; got {reader.fieldnames}")
    for r in reader:
        out.append(Bar(parse_time(r[tkey]), *(float(r[fields[k]]) for k in ("open", "high", "low", "close")),
                       float(r[fields["volume"]])))
    return out


def load_csv(path: str) -> List[Bar]:
    """Load one CSV (or a .zip that contains CSVs, e.g. Binance public data)."""
    if path.lower().endswith(".zip"):
        bars: List[Bar] = []
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith(".csv"):
                    bars.extend(_rows_from_text(io.TextIOWrapper(z.open(name), encoding="utf-8").read()))
        return bars
    with open(path, newline="", encoding="utf-8-sig") as f:
        return _rows_from_text(f.read())


def load(paths: Iterable[str] | str) -> List[Bar]:
    """Load many files/globs/directories, merge, sort, de-duplicate by time."""
    if isinstance(paths, str):
        paths = [paths]
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.csv")) + glob.glob(os.path.join(p, "*.zip")))
        else:
            hits = sorted(glob.glob(p))
            files += hits or [p]
    if not files:
        raise FileNotFoundError(f"No data files in {paths}")
    by_time = {}
    for f in files:
        for b in load_csv(f):
            by_time[b.time] = b
    return [by_time[t] for t in sorted(by_time)]


def check_order(bars: Sequence[Bar]) -> None:
    for a, b in zip(bars, bars[1:]):
        if a.time >= b.time:
            raise ValueError(f"Bars must be strictly ordered: {a.time} then {b.time}")


def resample(bars: Sequence[Bar], minutes: int) -> List[Bar]:
    """Aggregate bars into fixed UTC-aligned buckets of `minutes`."""
    if minutes <= 0:
        raise ValueError("minutes must be > 0")
    check_order(bars)
    step = minutes * 60
    out: List[Bar] = []
    cur = None
    for b in bars:
        ts = int(b.time.timestamp())
        key = ts - ts % step
        if cur is None or cur[0] != key:
            if cur:
                out.append(_mk(cur, b.time.tzinfo))
            cur = [key, b.open, b.high, b.low, b.close, b.volume]
        else:
            cur[2] = max(cur[2], b.high)
            cur[3] = min(cur[3], b.low)
            cur[4] = b.close
            cur[5] += b.volume
    if cur:
        out.append(_mk(cur, bars[-1].time.tzinfo))
    return out


def _mk(c, tz) -> Bar:
    return Bar(datetime.fromtimestamp(c[0], tz=timezone.utc).astimezone(tz), c[1], c[2], c[3], c[4], c[5])


def parse_timeframe(tf: str) -> int:
    tf = tf.strip().lower()
    mult = {"m": 1, "h": 60, "d": 1440}
    if tf[-1] in mult and tf[:-1].isdigit():
        return int(tf[:-1]) * mult[tf[-1]]
    raise ValueError(f"Bad timeframe {tf!r} (use e.g. 1m, 5m, 15m, 1h)")


def write_csv(bars: Sequence[Bar], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "open", "high", "low", "close", "volume"])
        for b in bars:
            w.writerow([b.time.isoformat(), b.open, b.high, b.low, b.close, b.volume])


def bar_seconds(bars: Sequence[Bar]) -> float:
    """Median spacing between bars, in seconds."""
    if len(bars) < 2:
        return 60.0
    d = sorted((b.time - a.time).total_seconds() for a, b in zip(bars[:200], bars[1:201]))
    return d[len(d) // 2]


__all__ = ["Bar", "Series", "load", "load_csv", "resample", "parse_time", "parse_timeframe",
           "write_csv", "check_order", "bar_seconds", "timedelta"]


@dataclass
class Series:
    """Bars for one symbol + provenance. `synthetic=True` must never be shown as market data."""
    symbol: str
    timeframe: str                 # "1d", "5m", ...
    bars: List[Bar]
    source: str = "unknown"
    synthetic: bool = False
    adjusted: bool = False         # split/dividend adjusted prices

    def __post_init__(self):
        self.symbol = self.symbol.upper()
        check_order(self.bars)

    def __len__(self):
        return len(self.bars)

    def slice(self, start=None, end=None) -> "Series":
        b = [x for x in self.bars if (start is None or x.time >= start) and (end is None or x.time < end)]
        return Series(self.symbol, self.timeframe, b, self.source, self.synthetic, self.adjusted)
