"""Causal and fill-model regression tests; no data download or broker."""
import ast
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from tradinglab.core.bars import Bar
from tradinglab.research_vwap_pullback import make_report, markdown
from tradinglab.vwap_pullback import prepare, run_replay

T0 = datetime(2025, 1, 7, 14, 30, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


def setup(symbol="TEST"):
    prior = tuple(Bar(T0-timedelta(days=1)+i*MIN,100,100.2,99.8,100,10_000) for i in range(390))
    raw = [(100,100.2,99.8,100,10_000)] * 4 + [
        (100,102.2,100,102,10_000), (102,102,100.40,100.7,10_000),
        (101,102.4,101,102.3,20_000), (102.4,102.6,102.2,102.5,10_000),
        (102.5,107,100,102.5,10_000)]
    raw += [(102.5,102.6,102.4,102.5,10_000)] * (390-len(raw))
    return SimpleNamespace(symbol=symbol, start=T0, close=T0+390*MIN, session_date=T0.date(),
                           prior_close=100., prior_bars=prior, atr14=4., status="complete",
                           bars=tuple(Bar(T0+i*MIN,*o) for i,o in enumerate(raw)))


def test_vwap_and_morning_high_never_look_forward():
    a = setup()
    b = setup()
    shock = replace(b.bars[-3], high=3000., low=97., close=400., volume=20_000_000)
    b.bars = b.bars[:-3]+(shock,)+b.bars[-2:]
    ra, rb = run_replay([a]), run_replay([b])
    assert ra["signals"] == rb["signals"]
    s = ra["signals"][0]
    assert s["signal_time"] == s["entry_time"] == "2025-01-07T14:37:00Z"
    bars = a.bars[:7]
    want = sum((bar.high+bar.low+bar.close)*bar.volume/3 for bar in bars) / sum(bar.volume for bar in bars)
    assert s["confirmation_vwap"] == pytest.approx(want)
    assert s["morning_high"] == pytest.approx(max(bar.high for bar in bars))


@pytest.mark.parametrize("opening,reason", [(102.5, "stop"), (99.6, "stop_open"), (106.0, "stop")])
@pytest.mark.parametrize("bps", [10,15])
def test_stop_beats_target_in_same_minute_and_adverse_gap(opening, reason, bps):
    a = setup()
    bar = replace(a.bars[8], open=opening, low=99., high=110.)
    a.bars = a.bars[:8]+(bar,)+a.bars[9:]
    r = run_replay([a], slippage_bps=bps)
    for ex in ("1.5R","2R","EOD"):
        trade = r["variants"][ex]["trades"][0]
        assert trade["exit_reason"] == reason
        reference = opening if reason == "stop_open" else trade["stop"]
        assert trade["exit_price"] == pytest.approx(reference*(1-bps/10_000))
        assert trade["commission"] == pytest.approx(2*max(.35,.0035*trade["qty"]))
        assert trade["net_pnl"] < 0
        assert trade["risk_usd"] <= 100
        assert trade["entry_price"] == pytest.approx(a.bars[7].open*(1+bps/10_000))


def test_global_daily_cap_and_report_missing_vs_no_signal():
    missing = setup("M")
    missing.status = "missing"
    none = setup("N")
    none.prior_close = 95.
    r = run_replay(prepare([setup("A"),setup("B"),setup("C"),missing,none]))
    assert r["variants"]["2R"]["entry_rejections"]["daily_entry_cap"] == 1
    report = make_report({"out_of_sample": {10:r}}, {"A":"stock","B":"etf","C":"stock","M":"stock","N":"etf"},
                         metadata={}, initial_equity=10_000)
    period = report["periods"]["out_of_sample"]["slippage_bps_per_fill"]["10"]
    assert period["coverage"]["symbol_sessions"] == {"missing":1,"valid_no_signal":1,"valid_with_signal":3}
    assert period["coverage"]["market_sessions"] == {"partial_with_signal":1}
    assert period["variants"]["EOD"]["trade_count"] == 2
    assert period["variants"]["EOD"]["cohorts"]["stock"]["trade_count"] == 1
    assert "No losses" not in markdown(report)


def test_no_live_network_or_production_toggle(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("research attempted a network operation")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    assert run_replay([setup()])["trading_enabled"] is False
    source = Path(__file__).resolve().parents[1] / "tradinglab" / "robot.py"
    ass = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.Assign)
           and any(isinstance(t, ast.Name) and t.id == "US_TRADING" for t in n.targets)]
    assert len(ass) == 1 and ast.literal_eval(ass[0].value) is False


def test_pullback_confirmation_does_not_need_repeat_of_momentum_threshold():
    a = setup()
    # First momentum bar reached +2%; the following reversal should qualify
    # without having to retake +1.5% on the confirmation close.
    a.bars = a.bars[:6] + (replace(a.bars[6], open=100.56, low=100.53,
                                  high=101.10, close=101.04),) + a.bars[7:]
    r = run_replay([a])
    assert len(r["signals"]) == 1
    assert r["signals"][0]["signal_time"] == "2025-01-07T14:37:00Z"


def test_drawdown_counts_marked_minute_losses_that_recover_by_close():
    a = setup()
    a.bars = a.bars[:8] + (replace(a.bars[8], high=102.6, low=101.0, close=101.1),) + tuple(
        replace(b, open=103., high=103.4, low=103., close=103.2) for b in a.bars[9:])
    r = run_replay([a])["variants"]["EOD"]
    assert r["return_pct"] > 0
    assert r["max_drawdown_pct"] > 0
    assert r["drawdown_basis"] == "one_minute_close_mark_to_market"
