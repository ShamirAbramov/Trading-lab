"""Optional three-candle research hypotheses [DOT].

Strict trend and ATR-normalized geometry; these patterns alone are not
trade recommendations or evidence of an established statistical edge.
Use only compute_features output. Existing five masks remain unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import AssetClass, validate_asset_class

BULLISH_EXTENDED = ("morning_star", "three_white_soldiers")
BEARISH_EXTENDED = ("evening_star", "three_black_crows")
EXTENDED_PATTERN_NAMES = BULLISH_EXTENDED + BEARISH_EXTENDED
_REQUIRED = {"open", "close", "body", "body_ratio", "price_range", "upper_wick",
             "lower_wick", "atr_14", "ema_20", "segment", "closed_history"}


class ExtendedPatternDetector:
    """Vectorized, opt-in three-candle patterns using a shared feature frame."""
    def __init__(self, asset_class: AssetClass):
        validate_asset_class(asset_class)
        self.asset_class = asset_class

    def detect(self, features: pd.DataFrame) -> pd.DataFrame:
        """Independent masks: final candle t, first t-2, prior context t-3.

        All lags are constrained to one contiguous declared feature segment.
        Prior ATR at *first* candle normalizes all three candles, ensuring no
        pattern geometry changes its own baseline. Equity gap is literal body
        gap; crypto is continuous and allows at most 0.15 prior ATR separation
        between adjacent open/close, not an arbitrary dollar amount.
        """
        if not _REQUIRED <= set(features.columns):
            raise ValueError("compute_features output required")
        if features.attrs.get("asset_class", self.asset_class) != self.asset_class:
            raise ValueError("asset_class disagrees with feature provenance")
        index = features.index
        if (not isinstance(index,pd.DatetimeIndex) or index.tz is None or index.hasnans
                or not index.is_monotonic_increasing or index.has_duplicates):
            raise ValueError("unique chronological aware feature index required")
        f = features
        seg = f["segment"]
        g = f.groupby(seg,sort=False)

        def lag(col,n):
            return g[col].shift(n) if n else f[col]

        o2,c2=lag("open",2),lag("close",2)
        o1,c1=lag("open",1),lag("close",1)
        o,c=f["open"],f["close"]
        a=lag("atr_14",2)
        prior_close=lag("close",3)
        prior_ema=lag("ema_20",2)
        prior_earlier=lag("close",5)
        down=prior_close.lt(prior_ema)&prior_close.lt(prior_earlier)
        up=prior_close.gt(prior_ema)&prior_close.gt(prior_earlier)
        # All three candles must be real nonzero ranges, with valid baselines
        # and uninterrupted prior trend observations in the same segment.
        valid=np.isfinite(a)&a.gt(0)&f["closed_history"].ge(6)
        for n in (0,1,2):
            valid &= lag("price_range",n).gt(0)&np.isfinite(lag("body_ratio",n))
        body_first=lag("body",2)
        body_mid=lag("body",1)
        mid_small=(body_mid.le(.3*a)&lag("body_ratio",1).le(.35)
                   &body_mid.le(.4*body_first))
        first_strong=body_first.ge(.8*a)&lag("body_ratio",2).ge(.6)
        last_strong=f["body"].ge(.6*a)&f["body_ratio"].ge(.6)
        midpoint=(o2+c2)/2
        mid_bottom=pd.concat([o1,c1],axis=1).min(axis=1)
        mid_top=pd.concat([o1,c1],axis=1).max(axis=1)
        if self.asset_class=="EQUITY":
            # Two literal body gaps; restrictive intraday hypothesis.
            morning_gap=mid_top.lt(c2)&o.gt(mid_top)
            evening_gap=mid_bottom.gt(c2)&o.lt(mid_bottom)
            soldier_open=(o1.ge(o2)&o1.le(c2)&o.ge(o1)&o.le(c1))
            crow_open=(o1.le(o2)&o1.ge(c2)&o.le(o1)&o.ge(c1))
        else:
            tol=.15*a
            continuous=(o1-c2).abs().le(tol)&(o-c1).abs().le(tol)
            morning_gap=continuous&mid_top.le(c2+tol)&mid_bottom.lt(c2)
            evening_gap=continuous&mid_bottom.ge(c2-tol)&mid_top.gt(c2)
            soldier_open=continuous&(o1.ge(o2-tol)&o1.le(c2+tol)&o.ge(o1-tol)&o.le(c1+tol))
            crow_open=continuous&(o1.le(o2+tol)&o1.ge(c2-tol)&o.le(o1+tol)&o.ge(c1-tol))
        morning=(down&first_strong&c2.lt(o2)&mid_small&morning_gap
                 &last_strong&c.gt(o)&c.gt(midpoint))
        evening=(up&first_strong&c2.gt(o2)&mid_small&evening_gap
                 &last_strong&c.lt(o)&c.lt(midpoint))
        strong=pd.Series(True,index=index)
        close_high=pd.Series(True,index=index)
        close_low=pd.Series(True,index=index)
        for n in (0,1,2):
            strong &= lag("body",n).ge(.6*a)&lag("body_ratio",n).ge(.6)
            close_high &= lag("upper_wick",n).le(.2*lag("price_range",n))
            close_low &= lag("lower_wick",n).le(.2*lag("price_range",n))
        soldiers=(down&strong&close_high&c2.gt(o2)&c1.gt(o1)&c.gt(o)&
                  c2.lt(c1)&c1.lt(c)&soldier_open)
        crows=(up&strong&close_low&c2.lt(o2)&c1.lt(o1)&c.lt(o)&
               c2.gt(c1)&c1.gt(c)&crow_open)
        return pd.DataFrame({"morning_star":morning,"three_white_soldiers":soldiers,
                             "evening_star":evening,"three_black_crows":crows},
                            index=index).fillna(False).astype(bool).mul(valid,axis=0).astype(bool)
