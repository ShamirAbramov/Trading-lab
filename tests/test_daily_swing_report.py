from datetime import date

import pytest

from tradinglab.core.calendar import trading_days
from tradinglab.research_daily_swing import analyze_equity, monthly_block_interval, trade_stats


def test_cash_flows_do_not_create_profit():
    nav=analyze_equity([{"date":"2025-01-31","equity":6000,"flow":0},
        {"date":"2025-02-03","equity_open_pre_flow":6000,"equity":6550,"flow":550}],6000)
    assert nav["time_weighted_return_pct"]==0
    assert nav["external_deposits_usd"]==550
    assert nav["net_pnl_less_contributions_usd"]==0


def test_overnight_gain_before_open_contribution_not_diluted():
    rows=[{"date":"2025-01-31","equity":6000,"flow":0},
          {"date":"2025-02-03","equity_open_pre_flow":6600,"equity":7150,"flow":550}]
    assert analyze_equity(rows,6000)["time_weighted_return_pct"]==pytest.approx(10)
    rows[1]["equity"]=7200
    assert analyze_equity(rows,6000)["time_weighted_return_pct"]==pytest.approx((1.1*7200/7150-1)*100)


def test_excludes_partial_month_and_no_trade_distinction():
    d=list(trading_days(date(2026,1,1),date(2026,2,15)))
    r=analyze_equity([{"date":x.isoformat(),"equity":6000,"flow":0} for x in d],6000)
    assert r["complete_month_count"]==1
    assert r["mean_monthly_return_pct"]==0
    assert r["monthly_time_weighted_returns"]["2026-02"]["complete"] is False
    no=trade_stats([],1)
    assert no["profit_factor"] is None and no["wins_pct"] is None


def test_extremes_rank_by_percentage_not_capital():
    trades=[{"symbol":"BIG","entry_price":50,"qty":100,"entry_date":"2025-01-02","net_pnl":100},
            {"symbol":"SMALL","entry_price":10,"qty":1,"entry_date":"2025-01-02","net_pnl":1}]
    s=trade_stats(trades,1,{"2025-01":{"complete":True}})
    assert s["best_10_by_net_pct"][0]["symbol"]=="SMALL"
    assert s["avg_closed_trades_per_full_month"]==2
    assert monthly_block_interval([2.]*24)==[2.,2.]


def test_no_profit_exit_until_second_session():
    from test_daily_swing_engine import ds, bar, DAYS
    from tradinglab.daily_swing import run_replay
    x=ds()
    x.bars_by_symbol["AAA"][DAYS[1]]=bar(101,120,100,105)
    v=run_replay(x)["variants"]["fixed_spy_no_dca"]
    assert v["trades"][0]["exit_reason"]=="time_cap"


def test_verified_conversion_sensitivity_does_not_zero_out_or_claim_real_fills():
    from test_daily_swing_engine import ds, DAYS
    from tradinglab.daily_swing import run_replay
    x=ds()
    del x.bars_by_symbol["AAA"][DAYS[2]]
    del x.bars_by_symbol["AAA"][DAYS[3]]
    x.research_settlements={"AAA":{"effective":DAYS[2],"sale_date":DAYS[3],
                                   "ratio":1.025,"successor":"BBB","value_per_share_at_open":102.}}
    v=run_replay(x)["variants"]["trail_spy_no_dca"]
    assert v["equity_curve"][2]["quarantined_positions"] == 0
    assert v["trades"][0]["exit_reason"] == "corporate_conversion_sensitivity"
    assert v["trades"][0]["exit_date"] == DAYS[3].isoformat()
    assert v["trades"][0]["is_simulated_fill"] and v["metrics_are_sensitivity"]
    assert not v["unresolved"] and len(v["modeled_conversions"]) == 1
