"""Causal research-only higher-timeframe and relative-strength filters [DOT].

Inputs are single-symbol bar-start-indexed frames (UTC/aware, immutable snapshot).
The caller supplies the *historically known* universe for any cross-section; a
present-day membership list is not proof of point-in-time membership.

Use prepare_alpha_tape once for a whole historical series. Every lookup is as-of
a closed source bar, with no forward fill, no inferred quotes and no network I/O.
RS is measured over 240 regular-session trading minutes for NYSE equities and
240 elapsed UTC minutes for crypto. Both endpoints and every intervening source
bar must be present for the asset and its SPY/BTC/USD benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from collections.abc import Mapping
from math import isfinite

import numpy as np
import pandas as pd

from tradinglab.core import calendar

EQUITY = "EQUITY"
CRYPTO = "CRYPTO"
THRESHOLD_PP = 1.5


def _asset(value: str) -> str:
    if value not in (EQUITY, CRYPTO):
        raise ValueError("asset_class must be EQUITY or CRYPTO")
    return value


def _utc(value) -> pd.Timestamp:
    if isinstance(value, (int, float, np.number)):
        raise ValueError("explicit timezone-aware timestamp required")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("explicit timezone-aware timestamp required")
    return stamp.tz_convert("UTC")


def _minutes(source_minutes: int) -> int:
    if (isinstance(source_minutes, bool) or not isinstance(source_minutes, (int, np.integer))
            or source_minutes <= 0 or 60 % source_minutes or 240 % source_minutes):
        raise ValueError("source_minutes must divide a 60-minute and 240-minute bucket")
    return int(source_minutes)


def entry_window_allowed(signal_time, asset_class: str) -> bool:
    """Time gate for an actual entry timestamp, also suitable at signal close.

    Half-open intervals prevent a new entry at an interval's end. Apply again
    at the modeled execution timestamp because a signal may have closed earlier.
    Crypto has no exchange-session restriction.
    """
    stamp = _utc(signal_time)
    if _asset(asset_class) == CRYPTO:
        return True
    local = stamp.tz_convert("America/New_York")
    bounds = calendar.session(local.date())
    if bounds is None:
        return False
    op, cl = (pd.Timestamp(x).tz_convert("UTC") for x in bounds)
    if not op <= stamp < cl:
        return False
    t = local.time()
    return time(9, 45) <= t < time(11, 45) or time(14) <= t < time(15, 30)


@dataclass(frozen=True)
class AlphaGrid:
    asset_class: str
    source_minutes: int
    closes: pd.DatetimeIndex
    higher_ends: pd.DatetimeIndex
    higher_last: np.ndarray


def make_alpha_grid(start, end, asset_class: str, *, source_minutes: int = 5) -> AlphaGrid:
    """Shared expected source close grid, including missing sessions/buckets.

    Bounds may be bar starts, final close, or any instants inside the desired
    archive dates. Full boundary sessions/days are included, but their omitted
    source bars remain missing; no partial HTF candle is manufactured.
    """
    asset_class, source_minutes = _asset(asset_class), _minutes(source_minutes)
    a, b = _utc(start), _utc(end)
    if a > b:
        raise ValueError("start exceeds end")
    step = pd.Timedelta(minutes=source_minutes)
    htf_minutes = 60 if asset_class == EQUITY else 240
    n = htf_minutes // source_minutes
    all_ns = []
    higher_last = []
    offset = 0
    if asset_class == EQUITY:
        a_date, b_date = (x.tz_convert("America/New_York").date() for x in (a, b))
        spans = [calendar.session(d) for d in calendar.trading_days(a_date, b_date)]
    else:
        spans = [(a.normalize(), b.normalize() + pd.Timedelta(days=1))]
    for start_, end_ in spans:
        op, cl = (_utc(t) for t in (start_, end_))
        count = (cl - op) // step
        if count <= 0:
            continue
        all_ns.append(op.value + np.arange(1, count + 1, dtype=np.int64) * step.value)
        higher_last.extend(range(offset + n - 1, offset + count, n))
        offset += count
    ns = np.concatenate(all_ns) if all_ns else np.empty(0, dtype=np.int64)
    closes = pd.to_datetime(ns, unit="ns", utc=True)
    last = np.asarray(higher_last, dtype=np.int64)
    last.setflags(write=False)
    return AlphaGrid(asset_class, source_minutes, closes, closes[last], last)


@dataclass(frozen=True)
class AlphaTrend:
    status: str
    close: float | None = None
    ema: float | None = None
    direction: str | None = None
    bar_start: pd.Timestamp | None = None
    bar_end: pd.Timestamp | None = None
    completed_bars: int = 0


@dataclass(frozen=True)
class RelativeStrength:
    status: str
    own_return_pct: float | None = None
    benchmark_return_pct: float | None = None
    excess_pct: float | None = None
    strong: bool = False
    weak: bool = False
    anchor_time: pd.Timestamp | None = None
    measured_time: pd.Timestamp | None = None
    lookback_clock: str | None = None


@dataclass(frozen=True)
class RSRanking:
    status: str
    top15: tuple[str, ...]
    bottom15: tuple[str, ...]
    strengths: Mapping[str, RelativeStrength]
    universe_size: int
    valid_count: int
    missing_count: int
    missing_symbols: tuple[str, ...]
    measured_time: pd.Timestamp
    cohort_size: int


@dataclass(frozen=True)
class PreparedAlphaTape:
    grid: AlphaGrid
    ema_period: int
    close: np.ndarray
    own_returns: np.ndarray
    htf_close: np.ndarray
    htf_ema: np.ndarray
    htf_run_length: np.ndarray


def _frame_values(frame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    # Empty frames are acceptable if the caller gives an explicit shared grid.
    if isinstance(frame, pd.Series):
        data = frame.to_frame(name="close")
    elif isinstance(frame, pd.DataFrame):
        data = frame
    else:
        raise TypeError("single-symbol DataFrame or close Series required")
    idx = data.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or idx.hasnans
            or not idx.is_monotonic_increasing or idx.has_duplicates):
        raise ValueError("aware, chronological, unique bar-start DatetimeIndex required")
    if not data.columns.is_unique or "close" not in data:
        raise ValueError("one numeric close column required")
    values = {}
    for col in ("open", "high", "low", "close", "volume"):
        if col in data:
            s = data[col]
            if (not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                    or pd.api.types.is_complex_dtype(s)):
                raise ValueError(f"numeric {col} required")
            values[col] = s.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values["close"]) & (values["close"] > 0)
    for col, arr in values.items():
        valid &= np.isfinite(arr)
        valid &= arr >= 0 if col == "volume" else arr > 0
    if {"open", "high", "low", "close"} <= values.keys():
        o, h, l, c = (values[x] for x in ("open", "high", "low", "close"))
        valid &= (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
    return idx.tz_convert("UTC"), np.where(valid, values["close"], np.nan)


def _period(period) -> int:
    if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or period < 1:
        raise ValueError("positive integer ema_period required")
    return int(period)


def prepare_alpha_tape(frame, asset_class: str, *, source_minutes: int = 5,
                       ema_period: int = 50, grid: AlphaGrid | None = None) -> PreparedAlphaTape:
    """Prepare aligned close, complete-window return and closed HTF EMA arrays.

    This vectorized pass runs once per symbol, not per candidate. Higher bars
    use only their terminal close after all expected source bars exist. The EMA
    is seeded with a simple mean of its first contiguous period, then recursive;
    any missing higher bucket resets the seed. A session's intentional terminal
    partial hour is excluded, not considered a missing hour.
    """
    asset_class, source_minutes = _asset(asset_class), _minutes(source_minutes)
    ema_period = _period(ema_period)
    idx, values = _frame_values(frame)
    step = pd.Timedelta(minutes=source_minutes)
    if grid is None:
        if idx.empty:
            raise ValueError("empty frame requires explicit AlphaGrid")
        grid = make_alpha_grid(idx[0], idx[-1] + step - pd.Timedelta(nanoseconds=1),
                               asset_class, source_minutes=source_minutes)
    if grid.asset_class != asset_class or grid.source_minutes != source_minutes:
        raise ValueError("grid asset class/source timeframe mismatch")
    closes = np.full(len(grid.closes), np.nan)
    positions = grid.closes.get_indexer(idx + step)
    # Off-session or misaligned source bars are never treated as market data.
    keep = positions >= 0
    closes[positions[keep]] = values[keep]
    # Prefix sum of missing source closes yields exact coverage for each N+1
    # endpoint window, including the reference bar immediately preceding the
    # 240-minute movement. Overnight/weekend gaps have no expected RTH bars.
    bad = np.concatenate(([0], np.cumsum(~np.isfinite(closes), dtype=np.int64)))
    lookback = 240 // source_minutes
    own = np.full(len(closes), np.nan)
    i = np.arange(lookback, len(closes))
    good = bad[i + 1] == bad[i - lookback]
    j = i[good]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        own[j] = (closes[j] / closes[j - lookback] - 1.0) * 100
    own[~np.isfinite(own)] = np.nan
    last = grid.higher_last
    width = (60 if asset_class == EQUITY else 240) // source_minutes
    whole = bad[last + 1] == bad[last - width + 1]
    hc = np.where(whole, closes[last], np.nan)
    ema = np.full(len(hc), np.nan)
    run = np.zeros(len(hc), dtype=np.int64)
    cumulative = 0.0
    previous = np.nan
    count = 0
    alpha = 2.0 / (ema_period + 1)
    for k, p in enumerate(hc):
        if not isfinite(p):
            count, cumulative, previous = 0, 0.0, np.nan
            continue
        count += 1
        run[k] = count
        if count <= ema_period:
            cumulative += p
            if count == ema_period:
                previous = cumulative / ema_period
        else:
            previous += alpha * (p - previous)
        if isfinite(previous):
            ema[k] = previous
    for arr in (closes, own, hc, ema, run):
        arr.setflags(write=False)
    return PreparedAlphaTape(grid, ema_period, closes, own, hc, ema, run)


def _tape(frame, asset_class, source_minutes, ema_period=50, grid=None):
    if isinstance(frame, PreparedAlphaTape):
        if frame.grid.asset_class != asset_class or frame.grid.source_minutes != source_minutes:
            raise ValueError("prepared tape asset class/source timeframe mismatch")
        return frame
    return prepare_alpha_tape(frame, asset_class, source_minutes=source_minutes,
                              ema_period=ema_period, grid=grid)


def higher_timeframe_trend(frame, signal_time, asset_class: str, *, source_minutes: int = 5,
                           ema_period: int = 50) -> AlphaTrend:
    """Most recent expected HTF bar that is fully closed by signal_time.

    The same-close HTF bar is usable in a closed-bar research replay. A currently
    open HTF bar cannot affect direction. Missing current expected HTF bars
    cannot be replaced with an older value.
    """
    stamp = _utc(signal_time)
    _asset(asset_class); _minutes(source_minutes); _period(ema_period)
    if frame is None or isinstance(frame, (pd.DataFrame, pd.Series)) and frame.empty:
        return AlphaTrend("missing_data")
    tape = _tape(frame, asset_class, source_minutes, ema_period)
    if tape.ema_period != ema_period:
        raise ValueError("prepared EMA period mismatch")
    k = tape.grid.higher_ends.searchsorted(stamp, side="right") - 1
    if k < 0:
        return AlphaTrend("insufficient_history")
    # Grid may end before the signal: do not silently reuse stale HTF values
    # outside the expected calendar through the signal time.
    if not len(tape.grid.closes) or stamp > tape.grid.closes[-1]:
        return AlphaTrend("stale_data")
    end = tape.grid.higher_ends[k]
    start = end - pd.Timedelta(hours=1 if asset_class == EQUITY else 4)
    if not isfinite(tape.htf_close[k]):
        return AlphaTrend("missing_higher_bar", bar_start=start, bar_end=end)
    p, n = float(tape.htf_close[k]), int(tape.htf_run_length[k])
    if not isfinite(tape.htf_ema[k]):
        return AlphaTrend("insufficient_history", close=p, bar_start=start, bar_end=end, completed_bars=n)
    ema = float(tape.htf_ema[k])
    return AlphaTrend("ok", p, ema, "bullish" if p > ema else "bearish" if p < ema else "flat",
                      start, end, n)


def _return_at(tape: PreparedAlphaTape, stamp: pd.Timestamp):
    idx = tape.grid.closes
    # Exact match only: no stale current bar or tolerance-based as-of join.
    i = idx.searchsorted(stamp)
    if i >= len(idx) or idx[i] != stamp:
        return ("missing_current", None, None)
    if not isfinite(tape.close[i]):
        return ("missing_current", None, None)
    n = 240 // tape.grid.source_minutes
    if i < n:
        return ("insufficient_history", None, None)
    anchor = idx[i - n]
    r = tape.own_returns[i]
    if not isfinite(r):
        return ("missing_window", None, anchor)
    return ("ok", float(r), anchor)


def relative_strength(symbol_frame, benchmark_frame, signal_time, asset_class: str = EQUITY,
                      *, source_minutes: int = 5) -> RelativeStrength:
    """Exact 240-minute own return less benchmark return, percentage points.

    Caller must supply same asset-class/price basis, own and benchmark histories.
    SPY or BTC/USD identity is a caller responsibility, not inference from price.
    No action is implied by the strong/weak tags.
    """
    stamp = _utc(signal_time)
    asset_class, source_minutes = _asset(asset_class), _minutes(source_minutes)
    label = "regular_session_minutes" if asset_class == EQUITY else "utc_elapsed_minutes"
    if symbol_frame is None or isinstance(symbol_frame, (pd.DataFrame, pd.Series)) and symbol_frame.empty:
        return RelativeStrength("asset_missing_current", measured_time=stamp, lookback_clock=label)
    if benchmark_frame is None or isinstance(benchmark_frame, (pd.DataFrame, pd.Series)) and benchmark_frame.empty:
        return RelativeStrength("benchmark_missing_current", measured_time=stamp, lookback_clock=label)
    own = _tape(symbol_frame, asset_class, source_minutes)
    bench = _tape(benchmark_frame, asset_class, source_minutes)
    ostatus, oret, oanchor = _return_at(own, stamp)
    bstatus, bret, banchor = _return_at(bench, stamp)
    if ostatus != "ok":
        return RelativeStrength("asset_" + ostatus, measured_time=stamp, anchor_time=oanchor, lookback_clock=label)
    if bstatus != "ok":
        return RelativeStrength("benchmark_" + bstatus, own_return_pct=oret,
                                measured_time=stamp, anchor_time=oanchor, lookback_clock=label)
    if oanchor != banchor:
        return RelativeStrength("unmatched_anchor", measured_time=stamp, lookback_clock=label)
    excess = oret - bret
    if not isfinite(excess):
        return RelativeStrength("invalid_return", measured_time=stamp, lookback_clock=label)
    # Strict >1.5 pp, symmetric weakness; small numerical noise cannot turn
    # exactly the threshold into a strong observation.
    return RelativeStrength("ok", oret, bret, excess, excess > THRESHOLD_PP + 1e-10,
                            excess < -THRESHOLD_PP - 1e-10, oanchor, stamp, label)


def rank_relative_strength(universe_frames: Mapping[str, object], benchmark_frame,
                           signal_time, asset_class: str = EQUITY, *, source_minutes: int = 5) -> RSRanking:
    """Rank only the supplied contemporaneous universe with exact valid RS.

    Invalid/missing names stay visible as partial coverage. For <30 valid names
    use two disjoint equally sized cohorts (min(15, floor(n/2))), not overlapping
    top/bottom groups. Ties use lexical symbol order for a reproducible result.
    No retrospective universe membership is inferred.
    """
    stamp = _utc(signal_time)
    asset_class, source_minutes = _asset(asset_class), _minutes(source_minutes)
    bench = (None if benchmark_frame is None or
             isinstance(benchmark_frame, (pd.DataFrame, pd.Series)) and benchmark_frame.empty
             else _tape(benchmark_frame, asset_class, source_minutes))
    rows = {}
    label = "regular_session_minutes" if asset_class == EQUITY else "utc_elapsed_minutes"
    for symbol, frame in sorted(universe_frames.items()):
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("universe symbol keys must be nonempty strings")
        if frame is None:
            rows[symbol] = RelativeStrength("asset_missing_current", measured_time=stamp, lookback_clock=label)
        else:
            rows[symbol] = relative_strength(frame, bench, stamp, asset_class, source_minutes=source_minutes)
    valid = sorted((name for name, row in rows.items() if row.status == "ok"),
                   key=lambda name: (-rows[name].excess_pct, name))
    missing = tuple(name for name, row in rows.items() if row.status != "ok")
    count = min(15, len(valid) // 2)
    top = tuple(valid[:count])
    bottom = tuple(reversed(valid[-count:])) if count else ()
    status = "insufficient_coverage" if not count else "partial_coverage" if missing else "ok"
    return RSRanking(status, top, bottom, rows, len(rows), len(valid), len(missing), missing, stamp, count)
