"""28.12: Yahoo's forming 5-minute bar (timestamped at its last trade) must not be a fill or an exit; from
COMPLETE_BARS_SINCE only ended bars on 5-minute marks count, so a shown decision is not redone later."""
from datetime import datetime, timezone
from types import SimpleNamespace as S

from tradinglab import tase
from tradinglab.core.bars import Bar

DAY = "2026-12-29"
T0 = datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc)      # 10:00 Israel
PLAN = [dict(symbol="AAA", ta="AAA.TA", name="אאא", implied=100.0, implied_raw=10000.0, unit=100.0)]


def _at(m, s=0):
    return T0.replace(minute=m, second=s)


class P:
    def __init__(self, bars):
        self.bars = bars

    def intraday(self, sym, i, d):
        return S(bars=self.bars)

    def daily(self, sym, start, end):
        raise RuntimeError("no daily bars in this test")


BASE = [Bar(_at(0), 9700, 9720, 9690, 9710, 50), Bar(_at(5), 9710, 9730, 9700, 9720, 50),
        Bar(_at(10), 9720, 9740, 9710, 9730, 50), Bar(_at(15), 9730, 9750, 9725, 9745, 50)]


def test_complete_bars_drops_forming_and_unended():
    forming = Bar(_at(17, 30), 9745, 9746, 9600, 9600, 5)          # Yahoo's live bar, 10:17:30
    got = tase.complete_bars(BASE + [forming], _at(18))
    assert [b.time for b in got] == [b.time for b in BASE[:3]]   # 10:15 has not ended at 10:18


def test_forming_bar_is_not_the_late_fill(monkeypatch):
    monkeypatch.setattr(tase, "_now", lambda: _at(18))
    forming = Bar(_at(17, 30), 9745, 9746, 9600, 9600, 5)
    row = tase.live_rows(P(BASE + [forming]), DAY, PLAN, budget=10000, cap=6667,
                         entries={"AAA": _at(17, 18).isoformat()})["AAA"]
    assert row["entry_pending"] and row["entry"] is None          # waits for the 10:20 bar, as it will later


def test_forming_bar_cannot_trigger_a_vwap_exit(monkeypatch):
    monkeypatch.setattr(tase, "_now", lambda: _at(22))
    bars = BASE + [Bar(_at(20), 9750, 9760, 9745, 9755, 50), Bar(_at(22, 10), 9755, 9755, 9500, 9500, 5)]
    row = tase.live_rows(P(bars), DAY, PLAN, budget=10000, cap=6667, entries={"AAA": _at(18).isoformat()})["AAA"]
    assert row["exit_reason"] is None and row["entry_pending"]    # the 10:20 bar has not ended: nothing decided yet


def test_older_days_unchanged(monkeypatch):
    monkeypatch.setattr(tase, "_now", lambda: _at(18))
    assert tase.COMPLETE_BARS_SINCE > "2026-12-28"
