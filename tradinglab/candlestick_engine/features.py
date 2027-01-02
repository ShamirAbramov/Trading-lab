"""Causal, offline candle geometry and confluence features.

Input is one symbol's immutable CLOSED, regular-session OHLCV bars at
bar-start timestamps. No API, execution or production state is touched.
Missing expected bars reset recursive/trailing indicators; a missing
session prefix makes VWAP unknown for that session. Missing prior RVOL
observations are missing evidence, never filled with zero.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Literal

import numpy as np
import pandas as pd

from tradinglab.core import calendar

AssetClass = Literal["EQUITY", "CRYPTO"]
_TIMEFRAMES = {"1m": "1m", "1min": "1m", "5m": "5m", "5min": "5m",
               "15m": "15m", "15min": "15m", "1h": "1h", "1hour": "1h",
               "60m": "1h", "60min": "1h"}
MIN_CLOSED_HISTORY = 100
OHLCV = ("open", "high", "low", "close", "volume")


def canonical_timeframe(timeframe: str) -> str:
    """Canonical supported identifier (also used by deduplication)."""
    if not isinstance(timeframe, str) or timeframe.strip().lower() not in _TIMEFRAMES:
        raise ValueError("timeframe must be 1m, 5m, 15m or 1h")
    return _TIMEFRAMES[timeframe.strip().lower()]


def validate_asset_class(asset_class: AssetClass) -> None:
    if asset_class not in ("EQUITY", "CRYPTO"):
        raise ValueError("asset_class must be EQUITY or CRYPTO")


def _validated(frame: pd.DataFrame, as_of) -> tuple[pd.DataFrame, pd.Timestamp]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("nonempty single-symbol OHLCV DataFrame required")
    index = frame.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or index.hasnans
            or not index.is_monotonic_increasing or index.has_duplicates):
        raise ValueError("aware chronological unique DatetimeIndex of bar starts required")
    if not frame.columns.is_unique or not set(OHLCV) <= set(frame.columns):
        raise ValueError("unique lower-case open/high/low/close/volume columns required")
    for col in OHLCV:
        if (not pd.api.types.is_numeric_dtype(frame[col])
                or pd.api.types.is_bool_dtype(frame[col])
                or pd.api.types.is_complex_dtype(frame[col])):
            raise ValueError(f"numeric {col} required")
    now = pd.Timestamp(as_of)
    if pd.isna(now) or now.tzinfo is None:
        raise ValueError("explicit timezone-aware as_of required")
    out = frame.loc[:, OHLCV].astype("float64").copy()
    out.index = index.tz_convert("UTC")
    out.index.name = index.name
    o, h, l, c, v = (out[col].to_numpy() for col in OHLCV)
    if not (np.isfinite(out.to_numpy()).all() and np.all(l > 0)
            and np.all(v >= 0) and np.all(h >= np.maximum(o, c))
            and np.all(l <= np.minimum(o, c))):
        raise ValueError("invalid OHLCV geometry, price, volume or non-finite value")
    return out, now.tz_convert("UTC")


def _session_grid(index: pd.DatetimeIndex, asset_class: AssetClass, duration: pd.Timedelta):
    """Return session date, bucket, declared count map and contiguous segment.

    For equities only complete bars within NYSE RTH, anchored to its 09:30
    ET open, are accepted. Nonexistent terminal partial buckets (such as an
    hour crossing regular/early close) are not missing bars. Crypto day
    boundaries are UTC midnight. Both conventions match data_client.
    """
    if asset_class == "EQUITY":
        # Reuse the shared NYSE calendar: holidays, early closes, DST and
        # known exceptional closures. Do not treat overnight as a data gap.
        labels = index.tz_convert("America/New_York").date
        dates = list(calendar.trading_days(labels[0], labels[-1]))
        sessions = [calendar.session(d) for d in dates]
        starts = {d: pd.Timestamp(s[0]).tz_convert("UTC") for d, s in zip(dates, sessions)}
        counts = {d: int((pd.Timestamp(s[1]) - pd.Timestamp(s[0])) // duration)
                  for d, s in zip(dates, sessions)}
        if not set(labels) <= set(starts):
            raise ValueError("equity data outside an NYSE regular session")
        base = pd.DatetimeIndex([starts[d] for d in labels])
    else:
        base = index.normalize()
        labels = base.date
        dates = list(pd.date_range(base[0], base[-1], freq="D").date)
        counts = {d: int(pd.Timedelta(days=1) // duration) for d in dates}
    offsets = index - base
    slot = np.asarray(offsets // duration, dtype=np.int64)
    nslots = np.fromiter((counts[d] for d in labels), dtype=np.int64, count=len(index))
    if (np.any(slot < 0) or np.any(slot >= nslots)
            or np.any(offsets % duration != pd.Timedelta(0))):
        raise ValueError("unexpected bar grid (outside session, unaligned or partial bucket)")
    ordinal = {d: i for i, d in enumerate(dates)}
    session_num = np.fromiter((ordinal[d] for d in labels), dtype=np.int64, count=len(index))
    within = (session_num[1:] == session_num[:-1]) & (slot[1:] == slot[:-1] + 1)
    transition = ((session_num[1:] == session_num[:-1] + 1)
                  & (slot[:-1] == nslots[:-1] - 1) & (slot[1:] == 0))
    segment = np.cumsum(np.r_[True, ~(within | transition)])
    return labels, slot, dates, counts, segment


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Exactly SMA-seeded Wilder smoothing; reset on every NaN."""
    # EWM reproduces the Wilder recurrence once seeded with the first full
    # SMA. Iteration only over contiguous runs rather than every bar.
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for start, end in edges:
        if end - start < period:
            continue
        seed = start + period - 1
        rest = values[seed:end].copy()
        rest[0] = np.mean(values[start:seed + 1])
        out[seed:end] = pd.Series(rest).ewm(alpha=1 / period, adjust=False).mean().to_numpy()
    return pd.Series(out, index=series.index)


def _equity_rvol(volume, labels, slots, dates, counts):
    """Actual prior twenty scheduled *same local-time* buckets.

    A holiday/early-close bucket that was never scheduled is excluded.
    A scheduled but absent observation retains NaN, blocking the ratio
    until a new complete twenty eligible-session baseline exists.
    """
    table = pd.DataFrame({"session": labels, "slot": slots, "volume": volume.to_numpy()})
    result = np.full(len(volume), np.nan)
    for bucket, group in table.groupby("slot", sort=False):
        scheduled = [d for d in dates if counts[d] > bucket]
        per_session = group.set_index("session")["volume"].reindex(scheduled)
        baseline = per_session.shift(1).rolling(20, min_periods=20).mean()
        refs = baseline.reindex(group["session"]).to_numpy()
        out_val = np.full(len(group), np.nan)
        np.divide(group["volume"].to_numpy(), refs, out=out_val,
                  where=np.isfinite(refs) & (refs > 0))
        result[group.index.to_numpy()] = out_val
    return pd.Series(result, index=volume.index)


def compute_features(frame: pd.DataFrame, asset_class: AssetClass, timeframe: str,
                     as_of) -> pd.DataFrame:
    """Compute one symbol's normalized OHLCV, prior levels and directional ADX.

    The latest input must already be an immutable closed bar. No partial
    row is silently truncated: invalid, future or still-open bars raise.
    The time of a bar-close decision is `bar_end`; data-client publication
    grace is enforced upstream. Feature results are prefix-invariant.
    Warm-up requires at least 100 contiguous bars; equities additionally
    require the prior 20 relevant exchange-session RVOL observations.

    ATR/EMA/Bollinger/swing/volume baselines and session VWAP are prior
    observations only (not self-referential to the candidate). ADX at t is
    the Wilder value incorporating *closed* t, compared against t-1.
    """
    validate_asset_class(asset_class)
    tf = canonical_timeframe(timeframe)
    duration = pd.Timedelta(tf)
    out, now = _validated(frame, as_of)
    recorded_asset = frame.attrs.get("asset_class")
    recorded_tf = frame.attrs.get("timeframe")
    if ((recorded_asset is not None and recorded_asset != asset_class)
            or (recorded_tf is not None and canonical_timeframe(recorded_tf) != tf)):
        raise ValueError("input data provenance disagrees with requested asset or timeframe")
    ends = out.index + duration
    if np.any(ends > now):
        raise ValueError("bar not closed by as_of")
    sessions, slots, dates, counts, segments = _session_grid(out.index, asset_class, duration)
    out["bar_end"], out["session"], out["slot"], out["segment"] = ends, sessions, slots, segments
    groups = out.groupby("segment", sort=False)
    o, h, l, c, v = (out[col] for col in OHLCV)
    raw_range = h - l
    out["price_range"] = raw_range
    out["range"] = np.maximum(raw_range, 1e-9)  # numeric guard, not a trade threshold
    out["body"] = (c - o).abs()
    out["upper_wick"] = h - np.maximum(o, c)
    out["lower_wick"] = np.minimum(o, c) - l
    out["body_ratio"] = out["body"] / out["range"]
    prev_c = groups["close"].shift(1)
    out["close_lag1"] = prev_c
    out["close_lag3"] = groups["close"].shift(3)
    out["open_lag1"] = groups["open"].shift(1)
    body_lag = (out["body"].groupby(out["segment"], sort=False).shift(1))
    out["body_lag1"] = body_lag
    # Include first bar range in the ATR seed but use the previous closed
    # ATR for geometry (candidate cannot inflate its own threshold).
    tr = pd.concat([raw_range, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_closed = tr.groupby(out["segment"], sort=False).transform(lambda s: _wilder(s, 14))
    out["atr_14"] = atr_closed.groupby(out["segment"], sort=False).shift(1)
    for source, name in (("price_range", "range_atr"), ("body", "body_atr"),
                         ("upper_wick", "upper_wick_atr"), ("lower_wick", "lower_wick_atr")):
        out[name] = out[source] / out["atr_14"].where(out["atr_14"] > 0)
    out["ema_20"] = groups["close"].transform(
        lambda s: s.ewm(span=20, adjust=False, min_periods=20).mean().shift(1))
    mid = groups["close"].transform(lambda s: s.shift(1).rolling(20, min_periods=20).mean())
    std = groups["close"].transform(lambda s: s.shift(1).rolling(20, min_periods=20).std(ddof=0))
    out["bollinger_mid"], out["bollinger_lower"], out["bollinger_upper"] = mid, mid - 2 * std, mid + 2 * std
    out["swing_low"] = groups["low"].transform(lambda s: s.shift(1).rolling(50, min_periods=50).min())
    out["swing_high"] = groups["high"].transform(lambda s: s.shift(1).rolling(50, min_periods=50).max())

    # Session VWAP is a prior-bar typical-price approximation, not a
    # tick VWAP. Unknown when prefix bars are missing; no fake first bar.
    price_volume = ((h + l + c) / 3) * v
    cum_pv = price_volume.groupby(out["session"], sort=False).cumsum()
    cum_v = v.groupby(out["session"], sort=False).cumsum()
    prior_pv = cum_pv.groupby(out["session"], sort=False).shift(1)
    prior_v = cum_v.groupby(out["session"], sort=False).shift(1)
    prefix_complete = (out.groupby("session", sort=False).cumcount() == out["slot"])
    out["session_vwap"] = (prior_pv / prior_v.where(prior_v > 0)).where(prefix_complete)

    if asset_class == "EQUITY":
        out["rvol"] = _equity_rvol(v, sessions, slots, dates, counts)
    else:
        ref = groups["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=20).mean())
        out["rvol"] = v / ref.where(ref > 0)

    # ADX: standard 14 true-range/movement observations; DX then Wilder
    # smoothing over 14 DX values. Zero movement with positive evidence
    # is DX=0, not NaN. First segment observation has no prior movement.
    up = h - groups["high"].shift(1)
    down = groups["low"].shift(1) - l
    plus = up.where((up > down) & (up > 0), 0.0).where(prev_c.notna())
    minus = down.where((down > up) & (down > 0), 0.0).where(prev_c.notna())

    def smooth(s):
        return s.groupby(out["segment"], sort=False).transform(lambda x: _wilder(x, 14))

    adx_tr = smooth(tr.where(prev_c.notna()))
    plus_di = 100 * smooth(plus) / adx_tr.where(adx_tr > 0)
    minus_di = 100 * smooth(minus) / adx_tr.where(adx_tr > 0)
    di_sum = plus_di + minus_di
    dx = (100 * (plus_di - minus_di).abs() / di_sum.where(di_sum > 0)).mask(di_sum.eq(0), 0)
    # Flat prices have TR=0 and no directional move; retain unknown ADX
    # for absent ATR rather than silently qualifying the regime.
    out["adx_14"] = smooth(dx).clip(lower=0, upper=100)
    out["adx_prev"] = out["adx_14"].groupby(out["segment"], sort=False).shift(1)
    out["closed_history"] = groups.cumcount() + 1
    out["warmup_ready"] = out["closed_history"] >= MIN_CLOSED_HISTORY
    out.attrs = {**frame.attrs, "asset_class": asset_class, "timeframe": tf,
                 "timestamp_basis": "bar_start", "vwap_basis": "prior_regular_session_typical_price"}
    return out
