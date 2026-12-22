"""Prospective paper-only regressions for the owner's shared account [DOT]."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from tradinglab import robot, tase
from tradinglab.core.bars import Bar

UTC = timezone.utc
DAY = '2026-12-23'
MORNING = datetime(2026, 12, 23, 8, 6, tzinfo=UTC)
US_OPEN = datetime(2026, 12, 23, 14, 35, tzinfo=UTC)


def ev(symbol):
    return dict(symbol=symbol, price=50.0, stop=49.0, target=52.0, grade='A')


def ta(symbol, pnl=25.0, size=3000):
    return dict(symbol=symbol, name=symbol, side='קנייה', open=100.0, close=101.0,
                ret_pct=1.0, size_ils=size, pnl_ils=pnl)


def test_two_slots_per_exchange_count_before_booking_and_survive_reload(tmp_path, monkeypatch):
    """Owner 22.12 "שתיים בכל בורסה": two entries a day in Tel Aviv and two in New York, not shared."""
    monkeypatch.setattr(robot, 'US_TRADING', True)
    b = robot.Robot(str(tmp_path))
    b.reserve_tase(DAY, now=MORNING)
    assert b.admit_tase(DAY, {'TEVA': {'gap_diff': 1.2, 'size_ils': 3000}}, MORNING) == {'TEVA': 3000}
    b.save(MORNING)
    b = robot.Robot(str(tmp_path))
    assert b.remaining_entries(DAY, 'tase') == 1
    assert b.remaining_entries(DAY, 'us') == 2       # a Tel Aviv admission does not use a New York slot
    assert b.free_cash(US_OPEN) == 17000  # release only unused TASE cash, not an admitted allocation
    assert not b.enter(ev('TEVA'), 3.333, US_OPEN)['ok']
    assert b.enter(ev('A'), 3.333, US_OPEN)['ok']
    assert b.enter(ev('B'), 3.333, US_OPEN + timedelta(minutes=1))['ok']
    assert not b.enter(ev('C'), 3.333, US_OPEN + timedelta(minutes=2))['ok']
    b.manage({'A': 52.5}, US_OPEN + timedelta(minutes=3))
    assert b.remaining_entries(DAY, 'us') == 0  # closing a trade cannot free a daily slot
    assert not b.enter(ev('D'), 3.333, US_OPEN + timedelta(minutes=4))['ok']
    assert b.admit_tase(DAY, {'MORE': {'gap_diff': 5, 'size_ils': 3000}}, US_OPEN) == {'TEVA': 3000}
    assert b.book_tase(DAY, [ta('TEVA'), ta('TEVA'), ta('MORE')], US_OPEN) == 25
    b.save(US_OPEN)
    b2 = robot.Robot(str(tmp_path))
    before = b2.s['cash_ils']
    assert b2.book_tase(DAY, [ta('TEVA')], US_OPEN) == 0
    assert b2.s['cash_ils'] == before
    assert len([t for t in b2.s['trades'] if t['symbol'] == 'TEVA']) == 1
    assert b2.remaining_entries('2026-12-24', 'us') == 2
    assert b2.remaining_entries('2026-12-24', 'tase') == 2


def test_two_us_entries_leave_tel_aviv_slots_and_historical_book_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(robot, 'US_TRADING', True)
    b = robot.Robot(str(tmp_path))
    assert b.enter(ev('A'), 3.333, US_OPEN)['ok']
    assert b.enter(ev('B'), 3.333, US_OPEN)['ok']
    assert not b.enter(ev('C'), 3.333, US_OPEN)['ok']
    assert b.remaining_entries(DAY, 'us') == 0
    assert b.remaining_entries(DAY, 'tase') == 2
    assert b.remaining_entries('2026-12-22') is None
    rows = {s: {'gap_diff': g, 'size_ils': 3000} for s, g in (('TEVA', 3), ('NICE', 2), ('ELAL', 1))}
    assert b.admit_tase(DAY, rows, MORNING) == {'TEVA': 3000, 'NICE': 3000}   # two, by the opening gap


def test_no_retrospective_tase_booking(tmp_path):
    b = robot.Robot(str(tmp_path))
    assert b.book_tase(DAY, [ta('X')], US_OPEN) == 0
    assert not b.s['trades']
    assert b.s['cash_ils'] == 20000


def test_observed_fx_drives_drawdown_lock(tmp_path):
    b = robot.Robot(str(tmp_path))
    b.s['cash_ils'] = 12450
    b.s['positions'] = {'A': dict(shares=160, last=10, fx=3.6, opened=MORNING.isoformat())}
    b.s['guard'] = {'peak_ils': 20000}
    assert b.equity({}, 3.6) > 18000
    assert b.set_fx_mark(3.333, MORNING, 'yahoo USD/ILS quote')
    assert b.equity({}) < 18000
    assert not b.set_fx_mark(3.7, MORNING - timedelta(days=1), 'older quote')
    assert not b.set_fx_mark(float('nan'), US_OPEN, 'invalid quote')
    assert b.fresh_fx_mark(US_OPEN)
    assert not b.fresh_fx_mark(US_OPEN + timedelta(days=4))
    assert b.check_guards(DAY, US_OPEN)
    assert b.s['guard']['locked']
    b.save(US_OPEN)
    b2 = robot.Robot(str(tmp_path))
    assert b2.valuation_fx() == 3.333
    assert b2.s['guard']['locked']


def test_tase_selection_uses_opening_gap_and_fixed_size_only():
    opens = {'AAA.TA': 9800, 'BBB.TA': 9700, 'CCC.TA': 9750}
    at = MORNING - timedelta(minutes=6)
    class P:
        def intraday(self, symbol, interval, days):
            o = opens[symbol]
            return SimpleNamespace(bars=[Bar(at, o, o + 10, o - 10, o, 1000)])
        def daily(self, symbol, start, end):
            o = opens[symbol]
            return SimpleNamespace(bars=[Bar(at, o, o + 10, o - 10, o, 1000)])
    plan = [dict(symbol=s[:3], ta=s, name=s, implied=100., implied_raw=10000., unit=100., vol20=1.0) for s in opens]
    live = tase.live_rows(P(), DAY, plan, 20000, 6666, equity=20000, max_entries=2)
    assert set(live) == {'BBB', 'CCC'}
    fixed = {s: row['size_ils'] for s,row in live.items()}
    replay = tase.live_rows(P(), DAY, plan, 1000, 1000, equity=1000, fixed_sizes=fixed)
    assert {s: row['size_ils'] for s,row in replay.items()} == fixed
    final = tase.evaluate(P(), DAY, plan, budget=1000, cap=1000, equity=1000, live=replay, fixed_sizes=fixed)
    assert {r['symbol']: r['size_ils'] for r in final} == fixed
    assert tase.evaluate(P(), DAY, plan, fixed_sizes={}) == []


def test_cloud_admission_and_crash_safe_settlement(tmp_path, monkeypatch):
    import pytest
    from tradinglab.cloud import Cloud
    from tradinglab import authority, desk, entry, ta_index
    from tradinglab.core.io import read_json
    from tradinglab.data.providers import YahooProvider
    from tradinglab.data.http import HttpClient
    import os

    opens = {'AAA.TA': 9800, 'BBB.TA': 9700, 'CCC.TA': 9750}
    at = MORNING - timedelta(minutes=6)
    class P(YahooProvider):
        def __init__(self):
            pass
        def spark(self, syms, interval='1m'):
            return {'ILS=X': dict(price=3.333, time=MORNING)} if 'ILS=X' in syms else {}
        def intraday(self, symbol, interval, days):
            o = opens[symbol]
            return SimpleNamespace(bars=[Bar(at, o, o+10, o-10, o, 1000)])
        def daily(self, symbol, start, end):
            o = opens[symbol]
            return SimpleNamespace(bars=[Bar(at, o, o+10, o-10, o, 1000)])
    monkeypatch.setattr(desk, 'run_live', lambda *a, **kw: None)
    monkeypatch.setattr(desk, 'run_evening', lambda *a, **kw: None)
    monkeypatch.setattr(entry, 'archive', lambda *a, **kw: None)
    monkeypatch.setattr(ta_index, 'snapshot', lambda *a, **kw: {})
    monkeypatch.setattr(authority, 'update', lambda *a, **kw: [])
    class Hub:
        def notify(self, *a, **k):
            return True
    monkeypatch.setattr(Cloud, 'alerts', lambda s: Hub())
    home = str(tmp_path / 'lab')
    plan = [dict(symbol=s[:3], ta=s, name=s, implied=100., implied_raw=10000., unit=100., vol20=1.0) for s in opens]
    c = Cloud(home, now=MORNING, provider=P(), http=HttpClient())
    tase.save_plan(home, DAY, plan, MORNING)
    b = robot.Robot(home)
    b.reserve_tase(DAY, now=MORNING)
    b.save(MORNING)
    c.tase_live()
    b = robot.Robot(home)
    fixed = b.tase_admissions(DAY)
    assert set(fixed) == {'BBB', 'CCC'}
    assert b.remaining_entries(DAY, 'tase') == 0
    assert b.remaining_entries(DAY, 'us') == 2
    c2 = Cloud(home, now=MORNING+timedelta(minutes=2), provider=P(), http=HttpClient())
    assert c2.tase_live()['new_alerts'] == 0
    assert robot.Robot(home).tase_admissions(DAY) == fixed
    # Simulate failure between saving account state and saving the separate daily report.
    close = datetime(2026, 12, 23, 15, 41, tzinfo=UTC)
    c3 = Cloud(home, now=close, provider=P(), http=HttpClient())
    real_save = tase.save_trades
    def fail_once(*a, **kw):
        raise RuntimeError('interruption before report write')
    monkeypatch.setattr(tase, 'save_trades', fail_once)
    with pytest.raises(RuntimeError, match='interruption'):
        c3.tase_evening()
    state = robot.Robot(home).s
    assert len(state['trades']) == 2
    monkeypatch.setattr(tase, 'save_trades', real_save)
    c3.tase_evening()
    state2 = robot.Robot(home).s
    assert len(state2['trades']) == 2
    assert state2['cash_ils'] == state['cash_ils']
    assert 'evaluated_at' in read_json(os.path.join(home, 'tase.json'))['days'][DAY]
