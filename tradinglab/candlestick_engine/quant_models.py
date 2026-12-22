"""Opt-in quantitative research filters [DOT], not a production trading rule."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import _wilder

EPSILON = 1e-9
_REQUIRED = {"open","high","low","close","price_range","close_lag1","segment","bar_end","session_vwap"}


def compute_quant_features(features: pd.DataFrame) -> pd.DataFrame:
    """Causal aligned indicators from the existing closed-bar feature frame.

    Kaufman ER10 and signed pressure use the just-closed candidate; VRR uses
    SMA-seeded Wilder ATR(5)/ATR(50) through the previous closed bar, preserving
    the base engine's ATR baseline timing. Gaps reset segmented histories.
    A flat ten-change path has ER=0; zero-range bar pressure is zero.
    Undefined ATR50/insufficient history stays NaN, never qualifies.
    """
    if not _REQUIRED <= set(features.columns):
        raise ValueError("compute_features output required")
    idx=features.index
    if (not isinstance(idx,pd.DatetimeIndex) or idx.tz is None or idx.hasnans
            or not idx.is_monotonic_increasing or idx.has_duplicates):
        raise ValueError("unique chronological aware feature index required")
    f=features;seg=f["segment"]
    group=f.groupby(seg,sort=False)
    c=f["close"]
    movement=(c-group["close"].shift(1)).abs()
    path=movement.groupby(seg,sort=False).transform(lambda s:s.rolling(10,min_periods=10).sum())
    displacement=(c-group["close"].shift(10)).abs()
    er=(displacement/(path+EPSILON)).clip(0,1)
    tr=pd.concat([f.price_range,(f.high-f.close_lag1).abs(),
                  (f.low-f.close_lag1).abs()],axis=1).max(axis=1)
    def atr(n):
        closed=tr.groupby(seg,sort=False).transform(lambda s:_wilder(s,n))
        return closed.groupby(seg,sort=False).shift(1)
    short=atr(5);long=atr(50)
    vrr=short/long.where(long>0)
    pressure=((c-f.open)/(f.price_range+EPSILON)).clip(-1,1)
    pressure=pressure.mask(f.price_range.eq(0),0)
    residual=c-f["session_vwap"]
    sigma=residual.groupby(seg,sort=False).transform(lambda x:x.shift(1).rolling(20,min_periods=20).std(ddof=0))
    zscore=residual/sigma.where(np.isfinite(sigma)&sigma.gt(EPSILON))
    out=pd.DataFrame({"vwap_zscore":zscore,"vwap_residual_std20_prior":sigma,"efficiency_ratio_10":er,"atr_5":short,"atr_50":long,
                      "volatility_regime_ratio":vrr,"signed_pressure":pressure},index=idx)
    out.attrs={**features.attrs,"research_only":True,"vrr_basis":"prior_closed_wilder_ATR"}
    return out


def evaluate_quant_filters(features: pd.DataFrame, direction, *, include_vwap_zscore=True) -> pd.DataFrame:
    """Apply literal ER>=0.25, 0.85<=VRR<=1.85, signed pressure >=+0.35
    (long) or <=-0.35 (short). Unknown values fail closed. Direction may be
    a scalar LONG/SHORT/NONE or an exactly index-aligned series. All failure
    flags and one stable reason are returned, not silently removed.

    Important hypothesis caveat: signed pressure's magnitude cannot exceed
    real body ratio. A 0.35 threshold is incompatible by construction with
    the existing hammer/shooting-star body-ratio maximum of 0.30. This filter
    does not silently exempt those patterns or claim a trading advantage.
    VWAP Z-score uses current residual and 20 prior closed residuals within
    the contiguous data segment; zero variance/missing windows fail closed.
    """
    q=compute_quant_features(features)
    if isinstance(direction,pd.Series):
        if not direction.index.equals(q.index):raise ValueError("direction index mismatch")
        d=direction
    else:
        d=pd.Series(direction,index=q.index)
    if not d.isin(["LONG","SHORT","NONE"]).all():
        raise ValueError("direction must be LONG, SHORT or NONE")
    er=q.efficiency_ratio_10;vrr=q.volatility_regime_ratio;pressure=q.signed_pressure
    er_known=np.isfinite(er);vrr_known=np.isfinite(vrr)
    pressure_known=np.isfinite(pressure)
    q["er_pass"]=er_known&er.ge(.25)
    q["vrr_pass"]=vrr_known&vrr.between(.85,1.85,inclusive="both")
    q["pressure_pass"]=pressure_known&((d.eq("LONG")&pressure.ge(.35))|(d.eq("SHORT")&pressure.le(-.35)))
    z=q.vwap_zscore; z_known=np.isfinite(z)
    q["zscore_pass"]=z_known&((d.eq("LONG")&z.le(-1.75))|(d.eq("SHORT")&z.ge(1.75)))
    q["quant_pass"]=q.er_pass&q.vrr_pass&q.pressure_pass
    if include_vwap_zscore:q["quant_pass"] &= q.zscore_pass
    q["quant_reason"]=np.select(
        [d.eq("NONE"),~er_known,~q.er_pass,~vrr_known,~q.vrr_pass,~pressure_known,~q.pressure_pass],
        ["NO_DIRECTION","ER_MISSING","ER_BELOW_MINIMUM","VRR_MISSING","VRR_OUTSIDE_RANGE",
         "PRESSURE_MISSING","PRESSURE_BELOW_DIRECTIONAL_THRESHOLD"],
        default="QUANT_FILTERS_PASSED")
    if include_vwap_zscore:
        remaining=q.quant_reason.eq("QUANT_FILTERS_PASSED")
        q.loc[remaining&~z_known,"quant_reason"]="VWAP_ZSCORE_MISSING_OR_ZERO_VARIANCE"
        q.loc[remaining&z_known&~q.zscore_pass,"quant_reason"]="VWAP_ZSCORE_THRESHOLD_NOT_MET"
    q["trading_enabled"]=False
    q["is_simulated_fill"]=False
    return q
