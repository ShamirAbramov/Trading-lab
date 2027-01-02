from datetime import datetime,timedelta,timezone
from dataclasses import replace
from decimal import Decimal as D
import pytest
from tradinglab.candlestick_engine.kelly_sizer import ClosedTradeR,kelly_size

T=datetime(2026,12,22,16,tzinfo=timezone.utc)
def seq(vals):
    return [ClosedTradeR(f"t{i}",T+timedelta(minutes=i),i,D(str(r))) for i,r in enumerate(vals)]
def size(vals):
    return kelly_size(seq(vals),decision_time=T+timedelta(days=1))
def test_minimum_and_fixed_prior():
    for n in (0,1,19):
        out=size([-1]*n)
        assert out.samples==n and out.risk_fraction==D(".0075") and out.status=="WARMUP_DEFAULT"
    assert size([-1]*20).risk_fraction==0
def test_nonpositive_flat_and_degenerate():
    for vals in ([0]*30,[-1]*30,[1,-1]*15):
        out=size(vals)
        assert out.risk_fraction==0 and out.reason=="NONPOSITIVE_NET_EXPECTANCY"
    assert size([1]*20).reason=="DEGENERATE_WIN_LOSS_PAYOFF"
    # Positive raw expectancy but many zero outcomes cause the specified
    # conservative 1-W term to produce nonpositive Kelly.
    out=size([5]*3+[-1]*4+[0]*23)
    assert out.expectancy_r>0 and out.risk_fraction==0 and out.reason=="NONPOSITIVE_KELLY"
def test_upper_lower_clamp_and_exact_formula():
    out=size([2]*18+[-1]*12)
    assert out.win_rate==D(".6") and out.payoff_ratio==2 and out.quarter_kelly==D(".1")
    assert out.risk_fraction==D(".011")
    out=size([D("1.01")]*10+[-1]*10)
    assert 0<out.quarter_kelly<D(".004") and out.risk_fraction==D(".004")
    out=size([D("1.05")]*10+[-1]*10)
    assert D(".004")<out.quarter_kelly<D(".011")
    assert out.risk_fraction==out.quarter_kelly
def test_rolling_window_and_future_perturbation():
    history=seq([-100]*10+[2]*15+[-1]*15)
    # cutoff excludes later 20 rows; first 20 include 10 losing and 10 winning.
    at=T+timedelta(minutes=20)
    original=kelly_size(history,decision_time=at)
    changed=[replace(e,net_r=D("NaN")) if e.closed_at>=at else e for e in history]
    assert kelly_size(changed,decision_time=at)==original
    full=kelly_size(history,decision_time=T+timedelta(days=1))
    assert full.samples==30 and full.expectancy_r==D(".5")
def test_ties_require_sequence_and_ordered_unique_trades():
    hist=seq([1,-1]*10)
    stamp=hist[-1].closed_at
    hist.append(ClosedTradeR("tie",stamp,20,D(2)))
    assert kelly_size(hist,decision_time=stamp).samples==19
    assert kelly_size(hist,decision_time=stamp,decision_sequence=20).samples==20
    assert kelly_size(hist,decision_time=stamp,decision_sequence=21).samples==21
    with pytest.raises(ValueError):kelly_size(list(reversed(hist)),decision_time=T+timedelta(days=1))
    with pytest.raises(ValueError):kelly_size(hist+[replace(hist[-1],sequence=21)],decision_time=T+timedelta(days=1))
    with pytest.raises(ValueError):kelly_size(hist,decision_time=T.replace(tzinfo=None))
def test_nan_visible_abstains_even_warmup():
    assert size([1,"NaN"]).status=="ABSTAIN"
    assert size([1]*20+["Infinity"]).risk_fraction==0
