"""One causal, research-only confluence decision per symbol and closed bar."""
from __future__ import annotations

from hashlib import sha256
import re

import numpy as np
import pandas as pd

from .features import AssetClass, canonical_timeframe, validate_asset_class
from .patterns import PatternDetector, PATTERN_NAMES

NO_SIGNAL = "NO_SIGNAL"
WATCH_ONLY = "WATCH_ONLY"
CONFIRMED_RESEARCH = "CONFIRMED_RESEARCH"

_REQUIRED = {"bar_end", "high", "low", "atr_14", "session_vwap",
             "bollinger_lower", "bollinger_upper", "swing_low", "swing_high",
             "rvol", "adx_14", "adx_prev", "warmup_ready"}


def _symbol(symbol: str, asset_class: AssetClass) -> str:
    if not isinstance(symbol, str):
        raise ValueError("symbol string required")
    name = symbol.strip().upper()
    pattern = r"[A-Z0-9]+/[A-Z0-9]+" if asset_class == "CRYPTO" else r"[A-Z][A-Z0-9.\-]*"
    if not re.fullmatch(pattern, name):
        raise ValueError("symbol does not match Alpaca asset class format")
    return name


def signal_identity(asset_class: AssetClass, symbol: str, timeframe: str,
                    bar_start, direction: str) -> str:
    """Stable identity; multiple agreeing pattern masks are one decision."""
    validate_asset_class(asset_class)
    sym, tf = _symbol(symbol, asset_class), canonical_timeframe(timeframe)
    ts = pd.Timestamp(bar_start)
    if pd.isna(ts) or ts.tzinfo is None or direction not in ("LONG", "SHORT", "NONE"):
        raise ValueError("aware timestamp and explicit direction required")
    raw = f"candlestick-v1|{asset_class}|{sym}|{tf}|{ts.tz_convert('UTC').isoformat()}|{direction}"
    return "cndl_" + sha256(raw.encode("ascii")).hexdigest()


def evaluate_confluence(features: pd.DataFrame, asset_class: AssetClass,
                        symbol: str, timeframe: str, *, include_extended_patterns: bool = False, include_quant_models:bool=False) -> pd.DataFrame:
    """Return masks, diagnostics and one versioned decision per bar.

    `CONFIRMED_RESEARCH` means conjunction of all filters on an already
    closed directional setup. It is not an order or an executable fill:
    a confirmed breakout/trigger, price/quantity constraints and paper
    risk checks are separate downstream steps. Raw/doji/conflicting
    setups stay WATCH_ONLY. Bearish crypto can be researched as an exit
    watch, never a spot short entry. No state or API mutation here.
    """
    validate_asset_class(asset_class)
    sym, tf = _symbol(symbol, asset_class), canonical_timeframe(timeframe)
    if not _REQUIRED <= set(features.columns):
        raise ValueError("compute_features output required")
    index = features.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or index.hasnans
            or not index.is_monotonic_increasing or index.has_duplicates):
        raise ValueError("chronological and unique aware feature index required")
    if (features.attrs.get("asset_class", asset_class) != asset_class
            or features.attrs.get("timeframe", tf) != tf):
        raise ValueError("feature provenance disagrees with requested asset or timeframe")
    recorded_symbol = features.attrs.get("symbol")
    if recorded_symbol is not None and _symbol(recorded_symbol, asset_class) != sym:
        raise ValueError("feature symbol provenance disagrees with requested symbol")
    if not pd.DatetimeIndex(features["bar_end"]).equals(index + pd.Timedelta(tf)):
        raise ValueError("bar_end disagrees with expected complete bar grid")
    f = features
    patterns = PatternDetector(asset_class).detect(f)
    bull = patterns["bullish_hammer"] | patterns["bullish_engulfing"]
    bear = patterns["bearish_shooting_star"] | patterns["bearish_engulfing"]
    pattern_order = PATTERN_NAMES
    if type(include_extended_patterns) is not bool:
        raise ValueError("explicit boolean extended-pattern opt-in required")
    if include_extended_patterns:
        from .extended_patterns import (ExtendedPatternDetector, EXTENDED_PATTERN_NAMES,
                                        BULLISH_EXTENDED, BEARISH_EXTENDED)
        extra = ExtendedPatternDetector(asset_class).detect(f)
        patterns = pd.concat([patterns, extra], axis=1)
        bull |= extra[list(BULLISH_EXTENDED)].any(axis=1)
        bear |= extra[list(BEARISH_EXTENDED)].any(axis=1)
        pattern_order += EXTENDED_PATTERN_NAMES
    doji = patterns["high_volatility_doji"]
    raw = bull | bear | doji
    direction = pd.Series(np.select([bull & ~bear & ~doji, bear & ~bull & ~doji],
                                    ["LONG", "SHORT"], default="NONE"), index=index)
    atr = f["atr_14"].where(f["atr_14"].gt(0) & np.isfinite(f["atr_14"]))
    threshold = .5 * atr

    def near(value, references):
        masks = [(value - f[ref]).abs().le(threshold) & np.isfinite(f[ref])
                 for ref in references]
        return masks[0] | masks[1] | masks[2]

    support = near(f["low"], ("session_vwap", "bollinger_lower", "swing_low"))
    resistance = near(f["high"], ("session_vwap", "bollinger_upper", "swing_high"))
    location = ((direction.eq("LONG") & support) | (direction.eq("SHORT") & resistance))
    volume_pass = np.isfinite(f["rvol"]) & f["rvol"].ge(1.5)
    regime = np.isfinite(f["adx_14"]) & (f["adx_14"].lt(40) | f["adx_14"].lt(f["adx_prev"]))
    ready = f["warmup_ready"].eq(True) & atr.notna()
    routable_direction = direction.ne("NONE")
    if asset_class == "CRYPTO":
        routable_direction &= direction.eq("LONG")
    confirmed = raw & ready & routable_direction & location & volume_pass & regime

    status = pd.Series(np.select([confirmed, raw], [CONFIRMED_RESEARCH, WATCH_ONLY],
                                 default=NO_SIGNAL), index=index)
    # Stable reason priority. Individual flags preserve all failed filters.
    reason = pd.Series(np.select(
        [~raw, bull & bear, doji, ~ready, direction.eq("SHORT") & (asset_class == "CRYPTO"),
         ~location, ~np.isfinite(f["rvol"]), ~volume_pass, ~np.isfinite(f["adx_14"]), ~regime],
        ["NO_RAW_PATTERN", "CONFLICTING_DIRECTION", "DIRECTIONLESS_DOJI",
         "INSUFFICIENT_CLOSED_HISTORY", "CRYPTO_SPOT_SHORT_UNSUPPORTED",
         "STRUCTURAL_PROXIMITY_NOT_MET_OR_MISSING", "RVOL_MISSING",
         "RVOL_BELOW_MINIMUM", "ADX_MISSING", "ADX_REGIME_NOT_MET"],
        default="CONFLUENCE_CONFIRMED_RESEARCH"), index=index)
    names = patterns.to_numpy()
    pattern_names = [tuple(name for name, found in zip(pattern_order, row) if found) for row in names]
    # Same symbol, timeframe and closed bar can produce only one signal
    # identity even if several compatible raw patterns qualify.
    ids = [signal_identity(asset_class, sym, tf, ts, dr) if candidate else None
           for ts, dr, candidate in zip(index, direction, raw)]
    out = patterns.copy()
    for col in ("high", "low", "atr_14", "session_vwap", "bollinger_lower",
                "bollinger_upper", "swing_low", "swing_high", "rvol", "adx_14", "adx_prev"):
        out[col] = f[col]
    out["asset_class"], out["symbol"], out["timeframe"] = asset_class, sym, tf
    out["bar_start"], out["bar_end"] = index, f["bar_end"]
    out["pattern_names"], out["direction"] = pattern_names, direction
    out["warmup_pass"], out["support_near"], out["resistance_near"] = ready, support, resistance
    out["location_pass"], out["volume_pass"], out["regime_pass"] = location, volume_pass, regime
    out["status"], out["reason"], out["signal_id"] = status, reason, ids
    out["trading_enabled"], out["is_simulated_fill"] = False, False
    if include_quant_models:
        from .quant_models import evaluate_quant_filters
        q=evaluate_quant_filters(features,direction)
        for column in ("quant_pass","quant_reason","er_pass","vrr_pass","pressure_pass","zscore_pass","vwap_zscore","efficiency_ratio_10","volatility_regime_ratio","signed_pressure"):
            out[column]=q[column]
        # Preserve baseline status for paired offline research, expose a separate
        # stricter status so a blocked setup is never misrepresented as quant-qualified.
        out["quant_status"]=np.where(confirmed&q.quant_pass,CONFIRMED_RESEARCH,
                         np.where(raw,WATCH_ONLY,NO_SIGNAL))
    out.attrs = {**features.attrs, "research_only": True}
    return out
