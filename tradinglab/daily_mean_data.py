"""Offline daily mean-reversion screens on ordered XNYS daily OHLCV."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
import shutil
import tempfile
import zipfile
from pathlib import Path

from .core import calendar

from .daily_swing_data import PRIMARY_ARCHIVE_SHA, CLOSE_ONLY_SHA, DailyDataset, _Bars, _digest, _wilder_atr

_PRICE = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True, slots=True)
class MeanBar:
    open: float
    high: float
    low: float
    close: float
    volume: float
    sma5: float | None = None
    raw_close: float | None = None


@dataclass(frozen=True, slots=True)
class MeanSignal:
    symbol: str
    signal_date: date
    atr14: float
    trigger: str
    score: float
    close: float
    rsi2: float | None
    drawdown5: float
    avg_dollar_volume: float
    raw_price_used: bool


class _MeanBars(_Bars):
    """Keep the tape compact; preserve derived SMA for strict comparisons."""

    def __init__(self, dates, positions, values, sma):
        super().__init__(dates, positions, values)
        self._sma = sma

    def __getitem__(self, when):
        from bisect import bisect_left
        ix = bisect_left(self._dates, when)
        i = int(self._positions.searchsorted(ix))
        if (ix >= len(self._dates) or self._dates[ix] != when or i >= len(self._positions) or
                self._positions[i] != ix):
            raise KeyError(when)
        o, h, l, c, v, raw = map(float, self._values[i])
        s = float(self._sma[i])
        return MeanBar(o, h, l, c, v, s if s == s else None, raw if raw == raw else None)


def load_daily_mean(path: str | Path, *, strict_rsi2=False) -> DailyDataset:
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
            "factor_market": "SPY same-date close strictly above its trailing contiguous SMA200 including current observed close",
            "corporate_actions": "No separately verified action manifest in primary archive. Adjusted-assumption replay only.",
            "universe": "Static archive of tickers with stored time series; non-PIT listing/security-ID coverage.",
            "screen_ranking": "Independently by trigger: A 100−RSI2 descending; B high5 drawdown descending; ties by symbol",
            "rsi2": "Wilder RSI over gains/losses; first two close changes seed, reset on missing sessions; no changes => 50",
            "setup_b": "three strictly lower closes and close at least 5% below highest high in five sessions including t",
            "dollar_volume_window": "20 regular closes including the signal close; same-basis price × volume",
            "atr14": "Wilder, prior close within contiguous NYSE session history, current closed signal bar included",
            "calendar": "Trading-Lab core.calendar NYSE; all dates and opens/closes matched exchange_calendars 4.13.4 XNYS 2016–2026",
            "calendar_sha256": _digest(Path(calendar.__file__))}
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(prefix="tl-mean-src-") as temp:
            members = [x for x in z.infolist() if Path(x.filename).name == "daily_ohlc.parquet"]
            if len(members) != 1 or members[0].file_size > 1_000_000_000:
                raise ValueError("expected exactly one bounded daily_ohlc.parquet archive member")
            p = Path(temp) / "daily_ohlc.parquet"
            with z.open(members[0]) as src, p.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            frame = pd.read_parquet(p)
    else:
        raise ValueError("expected local ZIP/Parquet or canonical CSV")
    return from_frame(frame, metadata=meta, strict_rsi2=strict_rsi2)



def wilder_rsi2(closes):
    """Causal Wilder RSI(2), exactly seeded by two contiguous changes."""
    import numpy as np
    c = np.asarray(closes, dtype=np.float64)
    out = np.full(len(c), np.nan)
    if len(c) < 3:
        return out
    gain = loss = 0.0
    n = 0
    delta = np.diff(c)
    for i, change in enumerate(delta, start=1):
        if not np.isfinite(change):
            n, gain, loss = 0, 0.0, 0.0
            continue
        up, down = max(0.0, change), max(0.0, -change)
        n += 1
        if n == 1:
            gain, loss = up, down
            continue
        # At n==2 these average the first two changes. Then they
        # recursively apply the Wilder alpha=1/period recurrence.
        gain, loss = (gain + up) / 2, (loss + down) / 2
        out[i] = 100 * gain / (gain + loss) if gain + loss > 0 else 50.0
    return out


def from_frame(frame, *, metadata=None, strict_rsi2=False) -> DailyDataset:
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
    if not archive_count:
        raise ValueError("empty daily archive")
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
        s200 = average(m, 200)
        good = np.isfinite(m) & np.isfinite(s200)
        market_state[good] = (m[good] > s200[good]).astype(float)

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
        sma5, sma200 = average(c, 5), average(c, 200)
        avg20_dv = average(turnover, 20)
        high5 = pd.Series(h).rolling(5, min_periods=5).max().to_numpy()
        tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
        atr14 = _wilder_atr(tr)
        rsi = wilder_rsi2(c)
        down = c < pc  # NaN comparisons fail closed.
        down3 = pd.Series(down.astype(np.float64)).rolling(3, min_periods=3).sum().to_numpy() == 3
        with np.errstate(divide="ignore", invalid="ignore"):
            drawdown = (high5 - c) / high5
        usable = np.isfinite(sma200) & np.isfinite(sma5) & np.isfinite(atr14) & (atr14 > 0)
        market_known = np.isfinite(market_state)
        base = usable & (px_for_floor >= 5) & (avg20_dv >= 10_000_000) & (c > sma200)
        trigger_a = base & (rsi < 10) & (c < sma5)
        trigger_b = base & down3 & (c <= 0.95 * high5)
        if strict_rsi2:
            # All inputs close-t; strict crash filter excludes exactly −10%.
            # Compare prices directly to avoid a floating-point division tie.
            trigger_a &= (px_for_floor >= 10) & (avg20_dv >= 20_000_000) & (rsi < 5)
            trigger_a &= np.isfinite(pc) & (c > .9 * pc)
            trigger_b &= False
        if symbol != "SPY":
            for trigger, eligible in (("A", trigger_a), ("B", trigger_b)):
                for i in np.flatnonzero(eligible):
                    rv = float(rsi[i]) if np.isfinite(rsi[i]) else None
                    dd = float(drawdown[i])
                    score = (100.0 - rv) if trigger == "A" else dd
                    signals[sessions[i]].append(MeanSignal(symbol, sessions[i], float(atr14[i]), trigger,
                              float(score), float(c[i]), rv, dd, float(avg20_dv[i]), bool(has_raw[i])))
                    counts[f"signals_{trigger}"] += 1
                    counts[f"signals_{trigger}_market_approved"] += int(market_state[i] == 1)
            counts["overlap_symbol_sessions"] += int(np.count_nonzero(trigger_a & trigger_b))
        within = np.arange(int(ii.min()), int(ii.max()) + 1)
        counts["usable_bar_rows"] += len(ii)
        counts["missing_between_observed_sessions"] += len(within) - len(ii)
        counts["valid_bars_without_indicator_history"] += int(np.sum(~usable[ii]))
        counts["valid_bars_without_market_decision"] += int(np.sum(~market_known[ii]))
        counts["raw_price_rows"] += int(np.sum(has_raw[ii]))
        counts["adjusted_price_fallback_rows"] += int(np.sum(~has_raw[ii]))
        ii = np.sort(ii)  # pandas may expose a read-only array
        bars_by[symbol] = _MeanBars(sessions, ii, np.column_stack((m[:, :5], raw))[ii].astype(np.float32), sma5[ii])
    meta = dict(metadata or {})
    meta.update({"archive_rows": archive_count, "archived_symbols": symbols,
                 "first_archive_date": first.isoformat(), "last_archive_date": last.isoformat(),
                 "price_floor": "Raw close if available, otherwise adjusted close proxy (non-PIT limitation)"})
    if strict_rsi2:
        meta["screen_ranking"] = "Strict RSI2 only: 100−RSI2 descending; ties by symbol"
        meta["rsi2_limit_screen"] = {"price_floor_usd": 10, "avg20_dollar_volume_floor_usd": 20_000_000,
                                      "strict_rsi2_upper": 5, "strict_return_floor_pct": -10,
                                      "stock_regime": "close > SMA200", "market_regime": "SPY close > SMA200"}
        meta.pop("setup_b", None)
    counts.update(archive_rows=archive_count, duplicate_rows=duplicate_rows, invalid_ohlcv_rows=corrupt_rows,
                  exchange_closed_rows=closed_rows, symbols=symbols, expected_market_sessions=len(sessions),
                  market_state_missing_sessions=int(np.sum(~np.isfinite(market_state))))
    signals = {d: tuple(sorted(seq, key=lambda s: (s.trigger, -s.score, s.symbol)))
               for d, seq in signals.items()}
    counts["signals"] = sum(len(s) for s in signals.values())
    return DailyDataset(sessions, bars_by, signals,
                        {d: None if not np.isfinite(x) else bool(x) for d, x in zip(sessions, market_state)},
                        metadata=meta, coverage=dict(counts))
