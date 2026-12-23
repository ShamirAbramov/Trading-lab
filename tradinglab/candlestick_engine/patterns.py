"""Vectorized raw patterns; these masks never submit an order."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import AssetClass, validate_asset_class

PATTERN_NAMES = ("bullish_hammer", "bearish_shooting_star",
                 "bullish_engulfing", "bearish_engulfing", "high_volatility_doji")

_REQUIRED = {"open", "close", "price_range", "range", "body", "body_ratio",
             "upper_wick", "lower_wick", "atr_14", "ema_20",
             "close_lag1", "close_lag3", "open_lag1", "body_lag1"}


class PatternDetector:
    def __init__(self, asset_class: AssetClass):
        validate_asset_class(asset_class)
        self.asset_class = asset_class

    def detect(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return five named raw boolean masks in stable specification order.

        Unknown baseline/lag evidence evaluates False. A zero-range candle
        can never qualify. ATR and EMA baselines come from completed prior
        bars. Doji is directionless and interpreted by confluence only.
        """
        if not _REQUIRED <= set(features.columns):
            raise ValueError("compute_features output required")
        if features.attrs.get("asset_class", self.asset_class) != self.asset_class:
            raise ValueError("asset_class disagrees with feature provenance")
        f = features
        valid = (f["price_range"].gt(0) & f["atr_14"].gt(0)
                 & np.isfinite(f["atr_14"]) & np.isfinite(f["body_ratio"]))
        body, ratio, wick_upper, wick_lower, r = (f[x] for x in
              ("body", "body_ratio", "upper_wick", "lower_wick", "range"))
        atr = f["atr_14"]
        c, o, pc, po = (f[x] for x in ("close", "open", "close_lag1", "open_lag1"))
        k = 2.5 if self.asset_class == "CRYPTO" else 2.0
        hammer = (ratio.le(.30) & wick_lower.ge(k * body) & wick_upper.le(.10 * r)
                  & f["price_range"].ge(.8 * atr) & c.lt(f["ema_20"])
                  & pc.lt(f["close_lag3"]))
        star = (ratio.le(.30) & wick_upper.ge(k * body) & wick_lower.le(.10 * r)
                & f["price_range"].ge(.8 * atr) & c.gt(f["ema_20"])
                & pc.gt(f["close_lag3"]))
        if self.asset_class == "CRYPTO":
            bullish_open = o.le(pc * 1.0015)
            bearish_open = o.ge(pc * .9985)
            doji_max = .08
        else:
            bullish_open, bearish_open = o.lt(pc), o.gt(pc)
            doji_max = .05
        expansion = body.ge(1.5 * f["body_lag1"]) & body.ge(.8 * atr)
        bullish_engulfing = pc.lt(po) & c.gt(o) & bullish_open & c.gt(po) & expansion
        bearish_engulfing = pc.gt(po) & c.lt(o) & bearish_open & c.lt(po) & expansion
        doji = ratio.le(doji_max) & f["price_range"].ge(atr)
        return pd.DataFrame(dict(zip(PATTERN_NAMES, (hammer, star, bullish_engulfing,
                                                       bearish_engulfing, doji))),
                            index=f.index).fillna(False).astype(bool).mul(valid, axis=0).astype(bool)
