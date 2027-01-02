"""Synthetic causal filter tests [DOT]."""
import pandas as pd
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from tradinglab.candlestick_engine.features import compute_features
from tradinglab.candlestick_engine.quant_models import compute_quant_features,evaluate_quant_filters

def frame(n=150,flat=False):
    c=np.full(n,100.) if flat else 100+np.arange(n)*.10
    o=c if flat else c-.18
    h=c if flat else c+.04
    l=c if flat else o-.04
    return pd.DataFrame({"open":o,"high":h,"low":l,"close":c,"volume":100.},
                        index=pd.date_range("2025-01-01",periods=n,freq="5min",tz="UTC"))

def features(x):
    return compute_features(x,"CRYPTO","5m",x.index[-1]+pd.Timedelta("5m"))

def test_flat_er_zero_no_pressure_no_false_vrr():
    q=evaluate_quant_filters(features(frame(flat=True)),"LONG")
    assert q.efficiency_ratio_10.iloc[:10].isna().all()
    assert q.efficiency_ratio_10.iloc[10:].eq(0).all()
    assert q.signed_pressure.eq(0).all() and q.volatility_regime_ratio.isna().all()
    assert not q.quant_pass.any()

def test_monotonic_long_pressure_and_vrr():
    f=features(frame());q=evaluate_quant_filters(f,"LONG",include_vwap_zscore=False)
    assert q.efficiency_ratio_10.iloc[-1]==pytest.approx(1)
    assert q.volatility_regime_ratio.iloc[-1]==pytest.approx(1)
    assert q.signed_pressure.iloc[-1]==pytest.approx(.18/.26)
    assert q.quant_pass.iloc[-1]
    assert not q.quant_pass.iloc[:50].any()
    assert not evaluate_quant_filters(f,"SHORT").quant_pass.any()

def test_negative_pressure_matches_short_only():
    x=frame();y=x.copy();y["open"]=200-x.open;y["close"]=200-x.close
    y["high"]=200-x.low;y["low"]=200-x.high
    q=evaluate_quant_filters(features(y),"SHORT",include_vwap_zscore=False)
    assert q.quant_pass.iloc[-1]
    assert q.signed_pressure.iloc[-1]<-.35

def test_future_perturbation_prefix_and_prior_atr():
    x=frame();a=compute_quant_features(features(x))
    y=x.copy();y.iloc[-1,:4]=[200.,202.,199.,201.]
    b=compute_quant_features(features(y))
    assert_frame_equal(a.iloc[:-1],b.iloc[:-1])
    assert a.atr_5.iloc[-1]==b.atr_5.iloc[-1]
    assert a.atr_50.iloc[-1]==b.atr_50.iloc[-1]
    assert_frame_equal(a.iloc[:105],compute_quant_features(features(x.iloc[:105])))

def test_gap_resets_er_and_atr():
    x=frame();f=features(x.drop(index=x.index[90]))
    q=compute_quant_features(f)
    assert q.iloc[90:100].efficiency_ratio_10.isna().all()
    assert q.iloc[90:140].volatility_regime_ratio.isna().all()
    assert np.isfinite(q.iloc[140].volatility_regime_ratio)

def test_hammer_pressure_excluded_literal_not_exception():
    x=frame();x.iloc[-1,:4]=[100.1,100.22,99.22,100.20]
    f=features(x);q=evaluate_quant_filters(f,"LONG")
    assert f.body_ratio.iloc[-1]<=.30
    assert not q.pressure_pass.iloc[-1]

def test_direction_index_mismatch_and_flags():
    f=features(frame())
    with pytest.raises(ValueError):evaluate_quant_filters(f,pd.Series("LONG",index=f.index[::-1]))
    q=evaluate_quant_filters(f,"NONE")
    assert q.quant_reason.eq("NO_DIRECTION").all()
    assert not q.quant_pass.any() and not q.trading_enabled.any() and not q.is_simulated_fill.any()

def test_vwap_zscore_uses_prior_20_and_fail_closed_on_zero_variance():
    f=features(frame())
    r=np.linspace(-.1,.1,len(f));r[-21:-1]=np.tile([-.1,.1],10);r[-1]=-.2
    f["session_vwap"]=f.close-r
    q=evaluate_quant_filters(f,"LONG")
    assert q.vwap_zscore.iloc[-1]==pytest.approx(-2.)
    assert q.zscore_pass.iloc[-1] and q.quant_pass.iloc[-1]
    altered=f.copy();altered["session_vwap"]=altered.close
    assert not evaluate_quant_filters(altered,"LONG").quant_pass.any()
    assert np.isnan(compute_quant_features(altered).vwap_zscore.iloc[-1])
    changed=f.copy();changed.loc[changed.index[-1],"session_vwap"]+=.3
    assert compute_quant_features(changed).vwap_residual_std20_prior.iloc[-1]==pytest.approx(q.vwap_residual_std20_prior.iloc[-1])
