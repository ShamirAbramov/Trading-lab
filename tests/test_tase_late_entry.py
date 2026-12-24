"""Owner 24.12 15:08 "תל אביב תסחר": from 25.12 Tel Aviv trades with a late, honest paper fill."""
import os
import tempfile
from datetime import date, datetime, timezone
from types import SimpleNamespace as S

from tradinglab import robot as R
from tradinglab import tase
from tradinglab.core.bars import Bar

DAY = "2026-12-25"
T0 = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)      # 10:00 Israel


def _at(m):
    return T0.replace(minute=m)


class P:
    """Opens 9700 (gap +3.1% below the implied 10000), dips hard at 10:05, then trades 9750 -> 9800."""
    def intraday(self, sym, i, d):
        return S(bars=[Bar(_at(0), 9700, 9720, 9690, 9710, 50), Bar(_at(5), 9710, 9715, 9000, 9700, 50),
                       Bar(_at(10), 9700, 9740, 9695, 9730, 50), Bar(_at(15), 9730, 9750, 9725, 9745, 50),
                       Bar(_at(20), 9750, 9800, 9745, 9790, 50), Bar(_at(25), 9790, 9810, 9780, 9800, 50)])

    def daily(self, sym, start, end):
        raise RuntimeError("no daily bars in this test")


PLAN = [dict(symbol="AAA", ta="AAA.TA", name="אאא", implied=100.0, implied_raw=10000.0, unit=100.0)]


def test_late_fill_is_the_first_bar_from_the_decision():
    row = tase.live_rows(P(), DAY, PLAN, budget=10000, cap=6667, entries={"AAA": _at(18).isoformat()})["AAA"]
    assert row["open"] == 97.0                      # the gap is still judged at the 10:00 open
    assert row["entry"] == 97.5 and row["entry_at"] == _at(20).isoformat() and not row["entry_pending"]
    assert abs(row["ret_pct"] - 100 * (9800 / 9750 - 1)) < 1e-3   # measured from the late fill, not from 9700


def test_bars_before_the_fill_cannot_stop_the_trade():
    row = tase.live_rows(P(), DAY, PLAN, budget=10000, cap=6667, entries={"AAA": _at(18).isoformat()})["AAA"]
    assert row["exit_reason"] != "stop"            # the 10:05 dip came before the robot was in


def test_no_bar_yet_after_the_decision_is_pending():
    row = tase.live_rows(P(), DAY, PLAN, budget=10000, cap=6667, entries={"AAA": _at(40).isoformat()})["AAA"]
    assert row["entry_pending"] and row["entry"] is None and row["ret_pct"] == 0.0


def test_admission_records_the_decision_time_and_trades_again():
    with tempfile.TemporaryDirectory() as h:
        b = R.Robot(h, os.path.join(h, "KILL"))
        now = datetime(2026, 12, 25, 8, 18, tzinfo=timezone.utc)
        assert "מעקב" not in str((b.s.get("tase_reserved") or {}).get("blocked"))
        b.reserve_tase(DAY, now=now)
        assert "מעקב" not in str(b.s["tase_reserved"].get("blocked"))
        rows = {"AAA": dict(size_ils=5000, gap_diff=3.1, open=97.0, opened=_at(0).isoformat(), side="קנייה")}
        assert b.admit_tase(DAY, rows, now) == {"AAA": 5000}
        assert b.s["days"][DAY]["tase_admission_refs"]["AAA"]["entry_after"] == now.isoformat()


def test_evening_scores_a_late_entry_from_its_fill():
    live = {"AAA": dict(entry_after=_at(18).isoformat(), entry=97.5, entry_at=_at(20).isoformat(),
                        entry_pending=False, ret_pct=0.5, exit_reason=None)}

    class D(P):
        def daily(self, sym, start, end):
            return S(bars=[Bar(datetime(2026, 12, 25, tzinfo=timezone.utc), 9700, 9900, 9000, 9850, 10 ** 6)])

    t = tase.evaluate(D(), DAY, PLAN, live=live, fixed_sizes={"AAA": 5000})[0]
    assert t["ret_pct"] == round(0.5 - tase.COST, 3) and t["exit"] == "close" and t["entry"] == 97.5
    assert t["pnl_ils"] == round(5000 * t["ret_pct"] / 100, 2)
    live["AAA"].update(entry_pending=True, entry=None, ret_pct=0.0)
    t = tase.evaluate(D(), DAY, PLAN, live=live, fixed_sizes={"AAA": 5000})[0]
    assert t["ret_pct"] == 0.0 and t["exit"] == "no_fill"
