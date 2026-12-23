"""Strict RSI2 limit research only — allocation, execution, and causality fixtures."""
import json
from datetime import date, timedelta
from types import SimpleNamespace as NS
import pandas as pd
import pytest

from tradinglab.core.calendar import trading_days
from tradinglab.daily_mean_data import from_frame
from tradinglab.daily_mean_reversion import run_replay

DAYS = tuple(trading_days(date(2024, 1, 30), date(2024, 2, 19)))

def b(o=100, l=97, h=103, c=100, sma=101, v=10000):
    return NS(open=o,low=l,high=h,close=c,sma5=sma,volume=v)

def s(symbol="AAA", score=99, day=DAYS[0], close=100, atr=2.):
    return NS(symbol=symbol, score=score,signal_date=day,close=close,atr14=atr,trigger="A")

def fixture(symbols=("AAA",), rows=None):
    return NS(sessions=DAYS, price_basis="synthetic", market_by_date=dict.fromkeys(DAYS,True),
              corp_actions_by_symbol={}, bars_by_symbol={sym:dict.fromkeys(DAYS,b()) for sym in symbols},
              signals_by_date={DAYS[0]:tuple(rows if rows is not None else [s()])})

def arm(ds,name="limit_no_dca"):
    return run_replay(ds,rsi2_limit=True)["variants"][name]


def test_limit_intraday_and_four_day_cap():
    ds=fixture()
    t,=arm(ds)["trades"]
    assert t["entry_date"]==DAYS[1].isoformat()
    assert t["entry_phase"]=="intraday_limit"
    assert t["entry_price"]==98.5
    assert t["initial_stop"]==95.5
    assert t["exit_date"]==DAYS[4].isoformat()
    assert t["exit_reason"]=="time_cap"
    assert t["planned_risk"]<=.015*t["equity_at_entry"]
    assert t["is_simulated_fill"] is True

def test_gap_price_improvement_and_limit_clamp():
    ds=fixture()
    ds.bars_by_symbol["AAA"][DAYS[1]]=b(o=98.49,l=97,c=100)
    t,=arm(ds)["trades"]
    assert t["entry_phase"]=="open"
    assert t["entry_raw"]==98.49
    assert t["entry_price"]==98.5
    ds.bars_by_symbol["AAA"][DAYS[1]]=b(o=97,l=96,c=99)
    t2,=arm(ds)["trades"]
    assert t2["entry_raw"]==97
    assert t2["entry_price"]==pytest.approx(97*1.0008)
    assert t["qty"]==t2["qty"], "opening price improvement cannot inflate size"

def test_stop_after_intraday_limit_priority_and_open_baseline():
    ds=fixture()
    ds.bars_by_symbol["AAA"][DAYS[1]]=b(o=100,l=94,c=102,sma=101)
    t,=arm(ds)["trades"]
    assert t["entry_phase"]=="intraday_limit"
    assert t["entry_date"]==t["exit_date"]
    assert t["exit_reason"]=="stop"
    assert t["exit_legs"][0]["raw_price"]==95.5
    u,=arm(ds,"open_no_dca")["trades"]
    assert u["entry_price"]==pytest.approx(100*1.0008)
    assert u["initial_stop"]==pytest.approx(100*1.0008-3)
    assert u["exit_reason"]=="stop"

def test_limit_day_only_not_touched_and_missing_distinct():
    ds=fixture()
    ds.bars_by_symbol["AAA"][DAYS[1]]=b(l=99)
    r=arm(ds)
    assert not r["trades"] and not r["open_positions"]
    assert r["rejections"]["limit_not_touched"]==1
    del ds.bars_by_symbol["AAA"][DAYS[1]]
    r=arm(ds)
    assert not r["trades"] and r["rejections"]["limit_missing_or_invalid_entry_bar"]==1
    assert r["rejections"].get("limit_not_touched",0)==0

def test_slots_and_cash_reserved_before_daily_low():
    names=("AAA","BBB","CCC","DDD","EEE")
    ds=fixture(names,[s(sym,100-i,atr=10.) for i,sym in enumerate(names)])
    # Highest-ranked four never touch; fifth does. No choosing fill candidates with hindsight.
    for sym in names[:4]:
        ds.bars_by_symbol[sym][DAYS[1]]=b(l=99)
    r=arm(ds)
    assert not r["trades"]
    assert r["rejections"]["limit_orders_submitted"]==4
    assert r["rejections"]["limit_not_touched"]==4
    assert r["rejections"]["position_cap"]==1
    # Cash ledger never spends more than available.
    for row in r["equity_curve"]:
        assert row["cash"]>=0

def test_strict_screen_causality_and_crash_floor():
    days=tuple(trading_days(date(2023,1,2),date(2024,3,1)))[:224]
    rows=[]
    for sym in ("AAA","SPY"):
        for i,d in enumerate(days):
            c=10+.05*i
            if sym=="AAA": c={217:20.6,218:20.25,219:19.4}.get(i,c)
            rows.append(dict(symbol=sym,date=d,open=c+.02,high=c+.1,low=c-.15,close=c,volume=2_000_000))
    f=pd.DataFrame(rows); day=days[219]
    ds=from_frame(f,strict_rsi2=True)
    row,=ds.signals_by_date[day]
    assert row.trigger=="A" and row.rsi2<5
    mask=(f.symbol=="AAA")&(f.date==days[220])
    f.loc[mask,["open","high","low","close"]]=[100,101,99,100]
    assert from_frame(f,strict_rsi2=True).signals_by_date[day]==(row,)
    # At exactly -10%, strict crash gate rejects while unfiltered PR28 still sees an RSI signal.
    mask=(f.symbol=="AAA")&(f.date==day); crash=20.25*.9
    f.loc[mask,["open","high","low","close"]]=[crash+.02,crash+.1,crash-.15,crash]
    assert day not in from_frame(f,strict_rsi2=True).signals_by_date
    assert day in from_frame(f).signals_by_date

def test_four_portfolios_dca_and_limit_scope():
    ds=fixture()
    r=run_replay(ds,rsi2_limit=True)
    assert r["trading_enabled"] is False
    assert set(r["variants"])=={"open_no_dca","open_dca","limit_no_dca","limit_dca"}
    for name,v in r["variants"].items():
        assert v["contributed_capital"]==(0 if name.endswith("no_dca") else 550)
        assert v["final_equity"]==pytest.approx(v["invested_capital"]+v["net_pnl"])
