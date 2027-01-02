"""Paired alpha/quant risk ledger integration, no future settlement [DOT]."""
from datetime import datetime,timedelta,timezone
from dataclasses import replace
from types import SimpleNamespace
from tradinglab.candlestick_engine.replay import Candidate,run_portfolio
from tradinglab.candlestick_engine.backtest.performance import EQUITY_COSTS,metrics
from tradinglab.candlestick_engine.backtest.alpha_pipeline import grade_candidates
from tradinglab.candlestick_engine import alpha_enhancements

def stub(s, d='2025-01-06', price=102., offset=0, tier='B', risk=.005):
    t=datetime.fromisoformat(d).replace(tzinfo=timezone.utc)+timedelta(hours=15,minutes=offset)
    path=((1.,price,t+timedelta(minutes=10),"target"),)
    return Candidate(s,d,s,"engulfing",t,100.,99.,True,path,path,1.7,30.,t,True,risk,tier,True)

def test_fixed_and_variable_confidence_risk_and_quant_gate():
    a=stub("A",tier="B",risk=.005)
    b=replace(a,alpha_tier="A+",alpha_risk_fraction=.01)
    # choose price/distance such that risk rather than capital determines sizing
    a=replace(a,stop=95.,entry=100.);b=replace(b,stop=95.,entry=100.)
    def run(c,**kw):return run_portfolio([c],[c.day],"fixed",False,3,
        costs=EQUITY_COSTS[0],risk_fraction=.0075,**kw)
    assert run(b,alpha_mode=True)["return_pct"]>run(a,alpha_mode=True)["return_pct"]
    assert run(replace(a,quant_pass=False),alpha_mode=True,quant_mode=True)["trades"]==0
    assert run(a,alpha_mode=True,quant_mode=True,kelly_mode=True)["kelly_decisions"]=={"WARMUP_DEFAULT":1}
    assert run(a,alpha_mode=True,quant_mode=True,kelly_mode=True)["trades"]==1

def test_kelly_abstains_only_after_20_completed_round_trips():
    # Twenty losing trades are settled across consecutive days, avoiding kill
    # limits in this isolated test. Next entry abstains rather than using .4%.
    import pandas as pd
    days=[str(d.date()) for d in pd.date_range("2025-01-01",periods=21)]
    cs=[stub(str(i),d,price=95.) for i,d in enumerate(days)]
    result=run_portfolio(cs,days,"fixed",False,3,costs=EQUITY_COSTS[0],
                         risk_fraction=.0075,alpha_mode=True,quant_mode=True,kelly_mode=True)
    assert result["trades"]==20
    assert result["kelly_decisions"]=={"WARMUP_DEFAULT":20,"ABSTAIN":1}
    assert result["rejected"]["kelly_abstain"]==1

def test_alpha_rank_and_time_gate(monkeypatch):
    from tradinglab.candlestick_engine.backtest import alpha_pipeline as ap
    c=stub("A")
    rs=SimpleNamespace(own_return_pct=3.,benchmark_return_pct=1.,status="ok")
    rank=SimpleNamespace(top15=("A",),strengths={"A":rs},status="partial_coverage",valid_count=31)
    monkeypatch.setattr(ap,"entry_window_allowed",lambda *a:True)
    monkeypatch.setattr(ap,"higher_timeframe_trend",lambda *a:SimpleNamespace(status="ok",direction="bullish"))
    monkeypatch.setattr(ap,"rank_relative_strength",lambda *a:rank)
    a,counts,_=grade_candidates([replace(c,rvol=2.3)],{"A":None,"SPY":None})
    assert a[0].alpha_tier=="A+" and counts["qualified_A+"]==1
    assert grade_candidates([c],{"A":None,"SPY":None},require_full_universe=True)[0]==[]
    monkeypatch.setattr(ap,"entry_window_allowed",lambda *a:False)
    assert grade_candidates([c],{"A":None,"SPY":None})[1]["session_window"]==1

def test_sharpe_sortino_use_covered_months():
    m=metrics([("2025-01-31",110),("2025-02-28",105),("2025-03-31",115)],
              [(1.,1.),(-.5,1.)],100.,start="2025-01-01",end="2025-03-31",
              covered_months=("2025-01","2025-02","2025-03"))
    assert m["annualized_monthly_sharpe_zero_rf"]>0 and m["annualized_monthly_sortino_zero_target"]>0
