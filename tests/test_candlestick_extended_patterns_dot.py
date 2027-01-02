"""Synthetic pattern and prefix-invariance tests [DOT]."""
from datetime import date

import pandas as pd
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from tradinglab.core import calendar
from tradinglab.candlestick_engine.features import compute_features
from tradinglab.candlestick_engine.extended_patterns import ExtendedPatternDetector, EXTENDED_PATTERN_NAMES
from tradinglab.candlestick_engine.confluence import evaluate_confluence

def fixture(asset,pattern):
    if asset=="CRYPTO":
        idx=pd.date_range("2025-01-01",periods=123,freq="5min",tz="UTC")
    else:
        days=[*calendar.trading_days(date(2025,1,2),date(2025,1,3))]
        idx=pd.DatetimeIndex([s for d in days for s in pd.date_range(
            pd.Timestamp(calendar.session(d)[0]).tz_convert("UTC"),periods=78,freq="5min")])[:123]
    # Build bullish orientation, then reflect for bearish patterns.
    base=np.arange(123)*-.10+100
    x=pd.DataFrame({"open":base+.04,"high":base+.2,"low":base-.2,
                    "close":base,"volume":100.},index=idx)
    p=base[-4]
    if pattern in ("morning_star","evening_star"):
        mid_open=p-1.02 if asset=="EQUITY" else p-1
        mid_close=p-1.05
        last_open=p-.98 if asset=="EQUITY" else mid_close
        candles=[(p,p-1),(mid_open,mid_close),(last_open,p-.18)]
    else:
        # Exact continuous opening at previous close for crypto;
        # equity opens inside preceding real body.
        second_open=p+.50 if asset=="CRYPTO" else p+.40
        third_open=second_open+.50 if asset=="CRYPTO" else second_open+.40
        candles=[(p,p+.5),(second_open,second_open+.5),(third_open,third_open+.5)]
    for i,(o,c) in enumerate(candles,-3):
        wick=.08 if i==-2 and pattern in ("morning_star","evening_star") else .02
        x.iloc[i]=[o,max(o,c)+wick,min(o,c)-wick,c,150.]
    if pattern in ("evening_star","three_black_crows"):
        y=x.copy();y["open"]=200-x.open;y["close"]=200-x.close
        y["high"]=200-x.low;y["low"]=200-x.high
        x=y
    return x

def features(x,asset):
    return compute_features(x,asset,"5m",x.index[-1]+pd.Timedelta("5m"))

@pytest.mark.parametrize("asset",["EQUITY","CRYPTO"])
@pytest.mark.parametrize("pattern",EXTENDED_PATTERN_NAMES)
def test_each_pattern(asset,pattern):
    f=features(fixture(asset,pattern),asset)
    p=ExtendedPatternDetector(asset).detect(f)
    assert p.index.equals(f.index)
    assert p[pattern].iloc[-1], f.iloc[-3:][["open","close","body","atr_14","body_ratio"]]
    assert not p[pattern].iloc[-2]

def test_missing_middle_breaks_contiguity_and_trend():
    x=fixture("CRYPTO","morning_star")
    y=x.drop(x.index[-2]);f=features(y,"CRYPTO")
    assert not ExtendedPatternDetector("CRYPTO").detect(f).iloc[-1].any()

def test_crypto_gap_rejects_later_price_jump_without_future():
    x=fixture("CRYPTO","three_white_soldiers")
    # Third candle gaps up > tolerance while otherwise remaining bullish.
    x.iloc[-1,:4]+=1
    f=features(x,"CRYPTO")
    assert not ExtendedPatternDetector("CRYPTO").detect(f).iloc[-1]["three_white_soldiers"]

def test_equity_morning_requires_literal_body_gap():
    x=fixture("EQUITY","morning_star")
    # Remove first real body gap with same middle dimensions.
    x.iloc[-2,:4]+=.04
    f=features(x,"EQUITY")
    assert not ExtendedPatternDetector("EQUITY").detect(f).iloc[-1]["morning_star"]

def test_opt_in_preserves_base_masks_and_causal_prefix():
    x=fixture("CRYPTO","morning_star")
    more=x.iloc[-1:].copy();more.index=more.index+pd.Timedelta("5m")
    y=pd.concat([x,more])
    p,q=features(x,"CRYPTO"),features(y,"CRYPTO")
    det=ExtendedPatternDetector("CRYPTO")
    assert_frame_equal(det.detect(p),det.detect(q).iloc[:-1])
    base=evaluate_confluence(p,"CRYPTO","BTC/USD","5m")
    ext=evaluate_confluence(p,"CRYPTO","BTC/USD","5m",include_extended_patterns=True)
    assert set(EXTENDED_PATTERN_NAMES).isdisjoint(base.columns)
    assert ext.loc[ext.index[-1],"morning_star"]
    assert "morning_star" in ext.loc[ext.index[-1],"pattern_names"]
    assert not ext.trading_enabled.any() and not ext.is_simulated_fill.any()
    for c in ["bullish_hammer","bearish_shooting_star","bullish_engulfing","bearish_engulfing","high_volatility_doji"]:
        assert ext[c].equals(base[c])

def test_scaled_prices_preserve_pattern_geometry():
    x=fixture("CRYPTO","morning_star")
    det=ExtendedPatternDetector("CRYPTO")
    assert_frame_equal(det.detect(features(x,"CRYPTO")),det.detect(features(x*10,"CRYPTO")))

def test_bearish_crypto_extended_is_never_spot_short():
    x=fixture("CRYPTO","three_black_crows")
    f=features(x,"CRYPTO")
    out=evaluate_confluence(f,"CRYPTO","BTC/USD","5m",include_extended_patterns=True)
    row=out.iloc[-1]
    assert row.three_black_crows and row.status=="WATCH_ONLY"
    assert row.direction=="SHORT" and row.is_simulated_fill==False
