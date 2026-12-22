"""Point-in-time screen and offline OHLC access for daily swing simulation."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

from .core import calendar

PRIMARY_ARCHIVE_SHA = "846f650c4f6c3299493a639bfd6c508ee7de45f60ad7244a603db4618c2ae83f"
CLOSE_ONLY_SHA = "9d68b517aad8094a37989917d81c87028340e9bd6fd965acf0cae19e94805ee7"
_PRICE = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True, slots=True)
class DailyBar:
    open: float
    high: float
    low: float
    close: float
    volume: float
    sma10: float | None = None
    raw_close: float | None = None


@dataclass(frozen=True, slots=True)
class SwingSignal:
    symbol: str
    signal_date: date
    atr14: float
    breakout: float
    score: float
    close: float
    rvol: float
    avg_dollar_volume: float
    raw_price_used: bool


@dataclass(slots=True)
class DailyDataset:
    sessions: tuple[date, ...]
    bars_by_symbol: dict[str, Mapping]
    signals_by_date: dict[date, tuple[SwingSignal, ...]]
    market_by_date: dict[date, bool | None]
    corp_actions_by_symbol: dict[str, frozenset[date]] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)

    @property
    def price_basis(self):
        return self.metadata.get("source_price_basis", "unattested")


class _Bars(Mapping):
    """Sparse on dates, numeric columns internally; create bars only on access."""
    def __init__(self, dates, positions, values):
        self._dates, self._positions, self._values = dates, positions, values

    def __len__(self):
        return len(self._positions)

    def __iter__(self):
        return (self._dates[int(i)] for i in self._positions)

    def __getitem__(self, when):
        from bisect import bisect_left
        ix = bisect_left(self._dates, when)
        i = int(self._positions.searchsorted(ix))
        if (ix >= len(self._dates) or self._dates[ix] != when or i >= len(self._positions) or
                self._positions[i] != ix):
            raise KeyError(when)
        o, h, l, c, v, s, raw = map(float, self._values[i])
        return DailyBar(o, h, l, c, v, s if s == s else None, raw if raw == raw else None)


def _date(v):
    return v.date() if isinstance(v, datetime) else v if isinstance(v, date) else date.fromisoformat(v)


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_daily_swing(path: str | Path) -> DailyDataset:
    """Load verified daily archive or documented local fixture; never fetch network."""
    import pandas as pd

    path = Path(path)
    sha = _digest(path)
    if sha == CLOSE_ONLY_SHA:
        raise ValueError("Close-only 49658805646 archive lacks open/high/low; execution impossible")
    meta = {"source_sha256": sha,
            "source_run": 50560750709 if sha == PRIMARY_ARCHIVE_SHA else None,
            "artifact_id": 17338908552 if sha == PRIMARY_ARCHIVE_SHA else None,
            "archive_exact_verified": sha == PRIMARY_ARCHIVE_SHA,
            "source_price_basis": "Alpaca split-adjusted OHLC and share volume" if sha == PRIMARY_ARCHIVE_SHA
            else "local input; provider basis not attested",
            "factor_market": "SPY same-date close strictly above its trailing SMA50 including current observed close",
            "corporate_actions": "No separately verified action manifest in primary archive. Adjusted-assumption replay only.",
            "universe": "Static archive of tickers with stored time series; non-PIT listing/security-ID coverage.",
            "screen_ranking": "Close-to-close return descending; ties by symbol",
            "dollar_volume_window": "20 regular closes including the signal close; same-basis price × volume",
            "atr14": "Wilder, prior close within contiguous NYSE session history, current closed signal bar included",
            "calendar": "Trading-Lab core.calendar NYSE; all dates and opens/closes matched exchange_calendars 4.13.4 XNYS 2016–2026",
            "calendar_sha256": _digest(Path(calendar.__file__))}
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(prefix="tl-swing-src-") as temp:
            members = [x for x in z.infolist() if Path(x.filename).name == "daily_ohlc.parquet"]
            if len(members) != 1 or members[0].file_size > 1_000_000_000:
                raise ValueError("expected exactly one bounded daily_ohlc.parquet archive member")
            p = Path(temp) / "daily_ohlc.parquet"
            with z.open(members[0]) as src, p.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            frame = pd.read_parquet(p)
    else:
        raise ValueError("expected local ZIP/Parquet or canonical CSV")
    return from_frame(frame, metadata=meta)


def _wilder_atr(tr):
    import numpy as np
    out = np.full(len(tr), np.nan)
    total, seen, prev = 0.0, 0, np.nan
    for i in np.flatnonzero(np.isfinite(tr)):
        if i == 0 or not np.isfinite(tr[i - 1]):
            total, seen, prev = 0.0, 0, np.nan
        seen += 1
        if seen <= 14:
            total += tr[i]
            if seen == 14:
                prev = total / 14
        else:
            prev = (prev * 13 + tr[i]) / 14
        out[i] = prev
    return out


def from_frame(frame, *, metadata=None) -> DailyDataset:
    """Frame columns: symbol,date,split/same-basis OHLCV; optional raw close and volume."""
    import numpy as np
    import pandas as pd

    if not {"date", "symbol", *_PRICE} <= set(frame.columns):
        raise ValueError("daily data must have symbol/date and open/high/low/close/volume (close-only is incomplete)")
    raw_key = next((key for key in ("raw_close", "close_raw") if key in frame), None)
    raw_v_key = next((key for key in ("raw_volume", "volume_raw") if key in frame), None)
    if raw_v_key and not raw_key:
        raise ValueError("raw volume requires matching raw prices")
    frame = frame[["symbol", "date", *_PRICE, *([raw_key] if raw_key else []), *([raw_v_key] if raw_v_key else [])]].copy()
    archive_count = len(frame)
    dates = pd.to_datetime(frame["date"], errors="raise")
    if getattr(dates.dt, "tz", None) is not None:
        raise ValueError("daily date must be an exchange-local date, not a provider instant")
    if not dates.eq(dates.dt.normalize()).all():
        raise ValueError("daily date must not contain a time-of-day")
    if frame["symbol"].isna().any() or frame["symbol"].eq("").any():
        raise ValueError("missing symbol")
    symbols = int(frame["symbol"].nunique())
    first, last = dates.min().date(), dates.max().date()
    sessions = tuple(calendar.trading_days(first, last))
    lookup = pd.Series(np.arange(len(sessions), dtype=np.int32), index=pd.to_datetime(sessions))
    frame["ix"] = dates.map(lookup)
    closed_rows = int(frame["ix"].isna().sum())
    frame = frame.loc[frame["ix"].notna()].drop(columns="date")
    frame["ix"] = frame["ix"].astype(np.int32)
    bad_dupe = frame.duplicated(["symbol", "ix"], keep=False)
    duplicate_rows = int(bad_dupe.sum())
    frame = frame.loc[~bad_dupe]
    cols = list(_PRICE)
    fr = frame[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    o, h, l, c, v = fr.T
    valid = (np.isfinite(fr).all(axis=1) & (l > 0) & (v >= 0) &
             (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h))
    corrupt_rows = int((~valid).sum())
    frame = frame.loc[valid]
    del fr, o, h, l, c, v, valid
    groups = frame.groupby("symbol", sort=False)
    bars_by = {}
    signals = defaultdict(list)
    counts = Counter()
    market_state = np.full(len(sessions), np.nan)

    def dense(rows, keys):
        values = np.full((len(sessions), len(keys)), np.nan)
        i = rows["ix"].to_numpy(dtype=np.int32)
        values[i] = rows[keys].to_numpy(dtype=np.float64)
        return i, values

    def average(values, count):
        return pd.Series(values).rolling(count, min_periods=count).mean().to_numpy()

    if "SPY" in groups.groups:
        _, spy = dense(groups.get_group("SPY"), ["close"])
        m = spy[:, 0]
        s50 = average(m, 50)
        good = np.isfinite(m) & np.isfinite(s50)
        market_state[good] = (m[good] > s50[good]).astype(float)

    for symbol, bars in groups:
        ii, m = dense(bars, [*cols, *([raw_key] if raw_key else []), *([raw_v_key] if raw_v_key else [])])
        o, h, l, c, v = m[:, :5].T
        raw = m[:, 5] if raw_key else np.full(len(c), np.nan)
        has_raw = np.isfinite(raw) & (raw > 0)
        raw_volume = m[:, 6] if raw_v_key else np.full(len(c), np.nan)
        px_for_floor = np.where(has_raw, raw, c)
        # Pair prices and shares on the same adjustment basis; never pair raw with split shares.
        turnover = np.where(has_raw & np.isfinite(raw_volume) & (raw_volume >= 0), raw * raw_volume, c * v)
        pc = np.r_[np.nan, c[:-1]]
        sma10, sma50 = average(c, 10), average(c, 50)
        sma50_10 = np.r_[np.full(10, np.nan), sma50[:-10]] if len(c) >= 10 else np.full(len(c), np.nan)
        prior20_vol = average(np.r_[np.nan, v[:-1]], 20)
        avg20_dv = average(turnover, 20)
        breakout = pd.Series(np.r_[np.nan, h[:-1]]).rolling(20, min_periods=20).max().to_numpy()
        # SMA(t-10) and SMA(t) windows overlap; finite windows therefore require
        # all intervening 60 sessions. ATR state resets on a missing prior close.
        tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
        atr14 = _wilder_atr(tr)
        with np.errstate(divide="ignore", invalid="ignore"):
            rvol = v / prior20_vol
            increase = (c - pc) / pc
            location = (c - l) / (h - l)
        usable = np.isfinite(sma50_10) & np.isfinite(atr14) & np.isfinite(rvol) & (atr14 > 0)
        market_known = np.isfinite(market_state)
        candidate = (usable & (px_for_floor >= 5) & (avg20_dv >= 10_000_000) &
                     (c > sma50) & (sma50 > sma50_10) & (increase >= .04 - 1e-12) &
                     (location >= .70 - 1e-12) & (rvol >= 2) & (c >= breakout))
        for i in np.flatnonzero(candidate if symbol != "SPY" else np.zeros_like(candidate)):
            signals[sessions[i]].append(SwingSignal(symbol, sessions[i], float(atr14[i]), float(breakout[i]),
                float(increase[i]), float(c[i]), float(rvol[i]), float(avg20_dv[i]), bool(has_raw[i])))
        within = np.arange(int(ii.min()), int(ii.max()) + 1)
        counts["usable_bar_rows"] += len(ii)
        counts["missing_between_observed_sessions"] += len(within) - len(ii)
        counts["valid_bars_without_indicator_history"] += int(np.sum(~usable[ii]))
        counts["valid_bars_without_market_decision"] += int(np.sum(~market_known[ii]))
        counts["raw_price_rows"] += int(np.sum(has_raw[ii]))
        counts["adjusted_price_fallback_rows"] += int(np.sum(~has_raw[ii]))
        ii = np.sort(ii)  # pandas may expose a read-only array
        bars_by[symbol] = _Bars(sessions, ii, np.column_stack((m[:, :5], sma10, raw))[ii].astype(np.float32))
    meta = dict(metadata or {})
    meta.update({"archive_rows": archive_count, "archived_symbols": symbols,
                 "first_archive_date": first.isoformat(), "last_archive_date": last.isoformat(),
                 "price_floor": "Raw close if available, otherwise adjusted close proxy (non-PIT limitation)"})
    counts.update(archive_rows=archive_count, duplicate_rows=duplicate_rows, invalid_ohlcv_rows=corrupt_rows,
                  exchange_closed_rows=closed_rows, symbols=symbols, expected_market_sessions=len(sessions),
                  market_state_missing_sessions=int(np.sum(~np.isfinite(market_state))))
    signals = {d: tuple(sorted(seq, key=lambda s: (-s.score, s.symbol)))
               for d, seq in signals.items()}
    counts["signals"] = sum(len(s) for s in signals.values())
    return DailyDataset(sessions, bars_by, signals,
                        {d: None if not np.isfinite(x) else bool(x) for d, x in zip(sessions, market_state)},
                        metadata=meta, coverage=dict(counts))
