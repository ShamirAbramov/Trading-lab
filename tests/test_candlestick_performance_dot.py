from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from tradinglab.candlestick_engine.backtest.performance import (
    EQUITY_COSTS, crypto_cost_fraction, metrics, select_variant, walk_forward_folds,
)
from tradinglab.candlestick_engine.replay import Candidate, run_portfolio

def test_months_include_first_but_not_missing_or_partial_months():
    r=metrics([("2025-01-31",110),("2025-02-28",99),("2025-04-30",90),
               ("2025-05-31",100),("2025-06-18",300)],
              [(10,10),(-5,10)],100,start="2025-01-01",end="2025-06-18",
              covered_months=("2025-01","2025-02","2025-04","2025-05","2025-06"))
    assert [x["return_pct"] is None for x in r["monthly"]] == [False,False,True,True,False,True]
    assert r["net_expectancy_R"] == .25 and r["profit_factor"] == 2
    assert r["median_month_pct"] == pytest.approx(10)
    assert r["worst_month_pct"] == pytest.approx(-10)
    assert r["max_session_end_drawdown_pct"] == pytest.approx(100*(1-90/110))
    assert not r["promotion_eligible"] and not r["thresholds_met"]

def test_folds_strictly_chronological_and_validation_abstains():
    folds=walk_forward_folds()
    for f in folds:
        assert f["train"][1]<f["validation"][0]<f["validation"][1]<f["test"][0]
    assert folds[0]["test"][1]<folds[1]["test"][0]
    fit={"return_months":6,"trades":25,"net_expectancy_R":.4,"profit_factor":1.6,"thresholds_met":True}
    assert select_variant({"good":fit,"incomplete":dict(fit,return_months=5),"threshold_fail":dict(fit,thresholds_met=False)})=="good"
    assert select_variant({"insufficient":dict(fit,trades=19)}) is None

def test_fees():
    assert EQUITY_COSTS[0].fees(100,100,"BUY")==.01
    assert EQUITY_COSTS[0].fees(100,100,"SELL")==pytest.approx(.21+.02+.01)
    assert crypto_cost_fraction()==pytest.approx(.003)
    assert crypto_cost_fraction(maker_proven=True)==pytest.approx(.002)

def test_replay_costs_and_rvol_are_applied():
    t=datetime(2025,1,31,15,tzinfo=timezone.utc)
    path=((1.,105.,t+timedelta(minutes=5),"target"),)
    c=Candidate("A","2025-01-31","X","hammer",t,100.,99.,True,path,path,1.6)
    def run(cost,rv=1.5):
        return run_portfolio([c],["2025-01-31"],"fixed",False,cost.slip_bps,
                             costs=cost,risk_fraction=.0075,min_rvol=rv,
                             performance_range=("2025-01-01","2025-01-31"),covered_months=("2025-01",))
    a=run(EQUITY_COSTS[0]);b=run(EQUITY_COSTS[-1])
    assert a["end_usd"]>b["end_usd"]>6000
    assert run(EQUITY_COSTS[0],1.8)["trades"]==0
    assert a["performance"]["net_expectancy_R"]>0

def test_higher_timeframe_buckets_anchored_to_session_open():
    import pandas as pd
    from tradinglab.core import calendar
    from tradinglab.core.bars import Bar
    from tradinglab.vwap_pullback_data import SessionData
    from tradinglab.candlestick_engine.replay import prepare_symbol
    from datetime import date
    d=date(2025,1,31)
    opening,closing=calendar.session(d)
    opening=opening.astimezone(timezone.utc);closing=closing.astimezone(timezone.utc)
    n=int((closing-opening).total_seconds()/60)
    bars=tuple(Bar(opening+timedelta(minutes=i),100,101,99,100.1,1000) for i in range(n))
    ss=[SessionData("SPY",d,opening,closing,bars,"complete",n,n,0,0,0,0)]
    for tf,count in ((15,26),(60,6)):
        candidates,counts=prepare_symbol(ss,tf)
        assert counts["closed_bars"]==count
        assert not candidates
