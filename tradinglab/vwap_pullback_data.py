"""Read-only data intake for the offline US VWAP-pullback experiment.

The verified upstream artifact stores the exchange session date and minute
offset since 09:30 ET, not UTC timestamps. The archive generator's session
label contract is audited in experiments/intraday_fetch.py at f942044.
This module never downloads data or reaches a market service.
"""
from __future__ import annotations

import csv
import hashlib
import math
import re
import shutil
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .core import calendar
from .core.bars import Bar

ETF_SYMBOLS = frozenset("SPY QQQ IWM DIA TQQQ SQQQ SPXL SPXS UPRO SOXL SOXS TNA TZA LABU LABD TSLL NVDL".split())
STOCK_SYMBOLS = frozenset("AAPL MSFT NVDA AMZN META GOOGL TSLA AMD NFLX AVGO JPM XOM BAC INTC MU COIN PLTR SMCI BA DIS UBER SHOP".split())
FIXED_UNIVERSE = {s: ("etf" if s in ETF_SYMBOLS else "stock") for s in sorted(ETF_SYMBOLS | STOCK_SYMBOLS)}
ARCHIVE_SHA256 = "333f4a9a49c0df6f493c24f61190e4cf5c67b6a29286c055532c356552798b02"
ARCHIVE_FROM, ARCHIVE_TO = date(2016, 1, 4), date(2026, 12, 18)
_ARCHIVE_FILENAME = re.compile(r"min1_fixed_\d{4}_\d{4}\.parquet")
_OHLCV = ("open", "high", "low", "close", "volume")
_D = timedelta(minutes=1)


@dataclass(frozen=True, slots=True)
class SessionData:
    symbol: str
    session_date: date
    start: datetime
    close: datetime
    bars: tuple[Bar, ...]
    status: str
    expected_minutes: int
    observed_minutes: int
    missing_minutes: int
    invalid_rows: int
    duplicate_rows: int
    outside_regular_rows: int
    prior_close: float | None = None
    prior_bars: tuple[Bar, ...] = ()
    atr14: float | None = None

    @property
    def issues(self) -> tuple[str, ...]:
        return tuple(k for k, v in (
            ("missing_minutes", self.missing_minutes), ("invalid_rows", self.invalid_rows),
            ("duplicate_rows", self.duplicate_rows), ("outside_regular_rows", self.outside_regular_rows)
        ) if v)


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _time(value) -> datetime:
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("minute-open timestamp must include an explicit timezone")
    return dt.astimezone(timezone.utc)


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _grid(d: date):
    start, close = calendar.session(d)
    return start.astimezone(timezone.utc), close.astimezone(timezone.utc)


def _build(symbol, d, rows, prior, atr14) -> SessionData:
    start, close = _grid(d)
    n = int((close - start) / _D)
    slots = {}
    invalid, duplicates, outside = 0, 0, 0
    assigned = set()
    for stamp, values in rows:
        try:
            if isinstance(stamp, int) and not isinstance(stamp, bool):
                if not 0 <= stamp < 390:
                    raise ValueError("invalid exchange minute offset")
                offset = stamp
                at = start + offset * _D
            else:
                at = _time(stamp)
                if at.second or at.microsecond:
                    raise ValueError("not a minute-open timestamp")
                offset = int((at - start) / _D)
            if not 0 <= offset < n:
                outside += 1
                continue
            if offset in assigned:
                duplicates += 1
                continue
            assigned.add(offset)
            if any(isinstance(x, bool) for x in values):
                raise ValueError("bool is not OHLCV")
            normalized = tuple(float(v) for v in values)
            slots[offset] = Bar(at, *normalized)
        except (ValueError, TypeError, OverflowError):
            invalid += 1
    missing = n - len(slots)
    status = "invalid_data" if duplicates or invalid else "missing_data" if missing else "complete"
    bars = tuple(slots[i] for i in range(n)) if status == "complete" else ()
    return SessionData(symbol, d, start, close, bars, status, n, len(slots), missing, invalid, duplicates, outside,
                       prior[-1].close if prior else None, prior, atr14)


class MinuteArchive:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._csv_groups = None
        self._daily_checkpoints = {}
        self._expected_from = ARCHIVE_FROM
        filetype = self.path.suffix.lower()
        if filetype not in {".zip", ".parquet", ".csv"}:
            raise ValueError("minute archive must be the local ZIP/Parquet or a canonical CSV")
        digest = _digest(self.path)
        source_verified = filetype == ".zip" and digest == ARCHIVE_SHA256
        self.metadata = {
            "source_sha256": digest,
            "source_archive_verified": source_verified,
            "calendar": "NYSE (Trading-Lab core.calendar rules; half-days included)",
            "calendar_sha256": _digest(Path(calendar.__file__)),
            "bar_timestamp_convention": "minute open in UTC; parquet offsets are 09:30 New York",
            "daily_context_method": "prior complete same-basis RTH sessions; Wilder ATR(14), seeded with mean of first 14 true ranges; reset on data gaps",
            "price_basis": "alpaca_split_adjusted" if source_verified else "not_attested_local_input",
            "source_run": 50704868211 if source_verified else None,
            "source_artifact": 17399064285 if source_verified else None,
            "artifact_id": 17399064285 if source_verified else None,
            "feed": ("Alpaca SIP requested; provider can fall back to IEX; feed not recorded per row"
                     if source_verified else "not_attested_local_input"),
            "archive_first": ARCHIVE_FROM.isoformat() if source_verified else None,
            "archive_last": ARCHIVE_TO.isoformat() if source_verified else None,
        }
        if self.metadata["calendar_sha256"] == "2c6419d3adff366b90b9b367ddee2d75a2b9ae49455293df17e2b1b6249874c6":
            self.metadata["calendar_verification"] = {
                "comparison": "exchange_calendars 4.13.4 / XNYS, exact UTC opens and closes",
                "from": "2016-01-04", "through": "2026-12-18",
                "session_count": 2757, "differences": 0,
            }
        self.universe = dict(FIXED_UNIVERSE)
        if filetype == ".csv":
            self._load_csv()

    def _load_csv(self):
        self._csv_groups = defaultdict(list)
        counts = defaultdict(int)
        symbol_groups = {}
        bases = set()
        with self.path.open(newline="", encoding="utf-8-sig") as fp:
            rd = csv.DictReader(fp)
            required = {"symbol", "timestamp", *_OHLCV}
            if not required <= set(rd.fieldnames or ()):
                raise ValueError("CSV requires symbol,timestamp,open,high,low,close,volume")
            for row in rd:
                symbol = row["symbol"]
                if not symbol or not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol):
                    raise ValueError("invalid or missing local symbol")
                kind = row.get("group") or FIXED_UNIVERSE.get(symbol)
                if kind not in {"stock", "etf"} or symbol_groups.get(symbol, kind) != kind:
                    raise ValueError(f"missing or conflicting stock/etf group for {symbol}")
                symbol_groups[symbol] = kind
                bases.add(row.get("price_basis") or "not_attested_local_input")
                try:
                    observed = _time(row["timestamp"]).astimezone(calendar.ET).date()
                    d = _as_date(row["session_date"]) if row.get("session_date") else observed
                    if d != observed:
                        raise ValueError("timestamp and declared exchange date mismatch")
                except (ValueError, TypeError, OverflowError):
                    # Without assignable dates, dropping a malformed row could fake complete coverage.
                    if not row.get("session_date"):
                        raise ValueError("unassignable bad timestamp; supply validated exchange date") from None
                    d = _as_date(row["session_date"])
                    counts["invalid_timestamp_rows"] += 1
                    self._csv_groups[(symbol, d)].append((None, ()))
                    continue
                if not calendar.is_trading_day(d):
                    counts["closed_session_rows"] += 1
                    continue
                self._csv_groups[(symbol, d)].append((row["timestamp"], tuple(row[k] for k in _OHLCV)))
        if not symbol_groups:
            raise ValueError("empty archive")
        if len(bases) != 1:
            raise ValueError("local CSV mixes price bases; no same-basis context is safe")
        self.universe = symbol_groups
        self.metadata["price_basis"] = bases.pop()
        self.metadata.update(counts)
        self._expected_from = min((d for _, d in self._csv_groups), default=ARCHIVE_FROM)

    def _history_start(self, symbol, start):
        target = start if calendar.is_trading_day(start) else calendar.next_trading_day(start)
        cache = self._daily_checkpoints.get(symbol)
        if cache is not None and calendar.next_trading_day(cache[0]) == target:
            return target, cache
        return min(start, self._expected_from), None

    def _run_symbol(self, symbol, start, end, grouped):
        anchor, cache = self._history_start(symbol, start)
        _, prior, atr14, past = cache or (None, (), None, ())
        seed = list(past)
        last = None
        for d in calendar.trading_days(anchor, end):
            last = d
            entry = _build(symbol, d, grouped(d), prior, atr14)
            if entry.status == "complete":
                if prior:
                    h, l, pc = max(b.high for b in entry.bars), min(b.low for b in entry.bars), prior[-1].close
                    tr = max(h - l, abs(h - pc), abs(l - pc))
                    if atr14 is not None:
                        atr14 = (13 * atr14 + tr) / 14
                    else:
                        seed.append(tr)
                        if len(seed) == 14:
                            atr14 = math.fsum(seed) / 14
                            seed.clear()
                prior = entry.bars
            else:
                prior, atr14 = (), None
                seed.clear()
            if d >= start:
                yield entry
        # Used only for the immediately following calendar session in a subsequent period.
        if last is not None:
            self._daily_checkpoints[symbol] = last, prior, atr14, tuple(seed)

    def sessions(self, start: date | str, end: date | str, *, symbols=None):
        start, end = _as_date(start), _as_date(end)
        if start > end:
            raise ValueError("start date later than end date")
        symbols = tuple(sorted(set(symbols or self.universe)))
        if any(s not in self.universe for s in symbols):
            raise ValueError("requested symbols not in declared archive universe")
        if self._csv_groups is not None:
            for symbol in symbols:
                yield from self._run_symbol(symbol, start, end, lambda d: self._csv_groups.get((symbol, d), ()))
            return
        try:
            import pyarrow as pa
            import pyarrow.dataset as ds
        except ImportError as exc:
            raise RuntimeError("pyarrow is required to read the local parquet archive; install it separately") from exc
        with tempfile.TemporaryDirectory(prefix="tl-minute-") as wd:
            if self.path.suffix.lower() == ".zip":
                with zipfile.ZipFile(self.path) as z:
                    members = [m for m in z.infolist() if _ARCHIVE_FILENAME.fullmatch(Path(m.filename).name)]
                    if not members or len({Path(m.filename).name for m in members}) != len(members):
                        raise ValueError("archive missing unique fixed-minute parquet members")
                    if sum(m.file_size for m in members) > 2_000_000_000:
                        raise ValueError("minute archive exceeds declared ingestion size budget")
                    parts = []
                    for member in members:
                        out = Path(wd) / Path(member.filename).name
                        with z.open(member) as inp, out.open("wb") as fp:
                            shutil.copyfileobj(inp, fp, 1024 * 1024)
                        parts.append(str(out))
            else:
                parts = [str(self.path)]
            data = ds.dataset(parts, format="parquet")
            needed = {"symbol", "date", "m", *_OHLCV}
            if not needed <= set(data.schema.names):
                raise ValueError("fixed-minute parquet schema mismatch")
            def window(lo_day):
                typ = data.schema.field("date").type
                if pa.types.is_timestamp(typ):
                    lo = pa.scalar(datetime.combine(lo_day, datetime.min.time()), type=typ)
                    hi = pa.scalar(datetime.combine(end + timedelta(days=1), datetime.min.time()), type=typ)
                    return (ds.field("date") >= lo) & (ds.field("date") < hi)
                if pa.types.is_date(typ):
                    return (ds.field("date") >= pa.scalar(lo_day, type=typ)) & (
                        ds.field("date") <= pa.scalar(end, type=typ))
                return None

            cols = ["date", "m", *_OHLCV]
            earliest = min(self._history_start(s, start)[0] for s in symbols)
            partition = len(symbols) > 1
            if partition:
                cache_dir = str(Path(wd) / "by_symbol")
                where = ds.field("symbol").isin(list(symbols))
                if (restrict := window(earliest)) is not None:
                    where = where & restrict
                scanner = data.scanner(columns=["symbol", *cols], filter=where, batch_size=131072)
                # One pass over the original file. Every raw row in the
                # requested time window is decoded at most once.
                ds.write_dataset(scanner, cache_dir, format="parquet", partitioning=["symbol"],
                                 max_open_files=48, min_rows_per_group=16384, max_rows_per_group=131072,
                                 max_rows_per_file=524288)
            for symbol in symbols:
                anchor, _ = self._history_start(symbol, start)
                if partition:
                    directory = Path(cache_dir) / symbol
                    if not directory.exists():
                        yield from self._run_symbol(symbol, start, end, lambda _d: ())
                        continue
                    source = ds.dataset(str(directory), format="parquet")
                    where = window(anchor)
                else:
                    source = data
                    where = ds.field("symbol") == symbol
                    if (restrict := window(anchor)) is not None:
                        where = where & restrict
                # Group one symbol at a time instead of retaining 38M Python bar objects.
                tab = source.to_table(columns=cols, filter=where)
                grouped = defaultdict(list)
                vectors = (tab[k].to_pylist() for k in cols)
                for raw_day, offset, *values in zip(*vectors):
                    d = _as_date(raw_day)
                    if anchor <= d <= end and calendar.is_trading_day(d):
                        grouped[d].append((offset, values))
                del tab, vectors
                yield from self._run_symbol(symbol, start, end, lambda d: grouped.pop(d, ()))


def open_archive(path: str | Path) -> MinuteArchive:
    """Create the local reader, verify identity where known, do not create output."""
    return MinuteArchive(path)
