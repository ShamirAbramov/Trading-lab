"""Portfolio risk admission in the causal replay [DOT]."""
from datetime import datetime,timedelta,timezone
from types import SimpleNamespace
from tradinglab.candlestick_engine.replay import Candidate,run_portfolio
from tradinglab.candlestick_engine.backtest.performance import EQUITY_COSTS

RULES=SimpleNamespace(daily_kill_switch=-.02,weekly_kill_switch=-.045,
                      max_portfolio_heat=.03,max_entries_per_day=2)
def candidate(symbol,day,start=0,exit_price=80):
    t=datetime.fromisoformat(day).replace(tzinfo=timezone.utc)+timedelta(hours=15,minutes=start)
    legs=((1.,exit_price,t+timedelta(minutes=1),"stop"),)
    return Candidate(symbol,day,symbol,"hammer",t,100.,99.,True,legs,legs)
def run(candidates,days,limits=RULES):
    return run_portfolio(candidates,days,"fixed",False,3,initial=6000,
                         risk_fraction=.0075,costs=EQUITY_COSTS[0],risk_limits=limits)

def test_gap_loss_trips_day_and_week_and_protective_exit_remains():
    days=["2025-01-06","2025-01-07","2025-01-13"]
    result=run([candidate("A",days[0]),candidate("B",days[0],5,110),
                candidate("C",days[1],0,110),candidate("D",days[2],0,105)],days)
    assert result["trades"]==2
    assert result["risk_guard"]["rejected"]=={"daily_kill_switch":1,"weekly_kill_switch":1}
    assert result["risk_guard"]["protective_exits_never_blocked"]

def test_heat_reserves_open_stop_risk_and_prevents_concurrent_addition():
    strict=SimpleNamespace(**{**vars(RULES),"max_portfolio_heat":.004})
    d="2025-01-06"
    result=run([candidate("A",d),candidate("B",d)],[d],strict)
    assert result["trades"]==1 and result["risk_guard"]["rejected"]=={"portfolio_heat":1}
    # Higher stop distance uses the full risk budget, so a 0.4% heat cap rejects.
    c=candidate("C",d)
    from dataclasses import replace
    result=run([replace(c,stop=95.)],[d],strict)
    assert result["trades"]==0 and result["risk_guard"]["rejected"]=={"portfolio_heat":1}

def test_original_baseline_without_guard_is_retained():
    d="2025-01-06"
    result=run([candidate("A",d),candidate("B",d,5,110)],[d],None)
    assert result["trades"]==2 and "risk_guard" not in result

def test_strict_adx_filter_does_not_accept_falling_adx_above_40():
    from dataclasses import replace
    d="2025-01-06"
    a=replace(candidate("A",d,0,105),adx=40.)
    b=replace(candidate("B",d,0,105),adx=39.)
    r=run_portfolio([a,b],[d],"fixed",False,3,risk_fraction=.0075,
                    costs=EQUITY_COSTS[0],risk_limits=RULES,max_adx=40)
    assert r["trades"]==1 and r["rejected"]["adx_strict"]==1
