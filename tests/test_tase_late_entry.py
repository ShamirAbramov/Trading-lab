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
    live = {"AAA": dict(entry_after=_at(18).isoformat(), entry=97.5, entry_at=_at(20).isoformat(), side="קנייה", open=97.0,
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


def test_evening_keeps_a_late_trade_when_the_daily_bar_disagrees():
    # 25.12: Yahoo's daily ICL bar said open=close=1481 while the 10:00 bar opened 1502; the evening check dropped the
    # admitted trades and never booked the day. A late row is booked from what the robot traded on.
    live = {"AAA": dict(entry_after=_at(18).isoformat(), entry=97.5, entry_at=_at(20).isoformat(), side="קנייה",
                        open=97.0, last=98.0, gap_diff=3.1, entry_pending=False, ret_pct=0.5, exit_reason="vwap",
                        exited_at=_at(35).isoformat(), opened=_at(0).isoformat())}

    class Odd(P):
        def daily(self, sym, start, end):
            return S(bars=[Bar(datetime(2026, 12, 25, tzinfo=timezone.utc), 9300, 9300, 9300, 9300, 1)])

    t = tase.evaluate(Odd(), DAY, PLAN, live=live, fixed_sizes={"AAA": 5000})[0]
    assert t["open"] == 97.0 and t["side"] == "קנייה" and t["exit"] == "vwap"
    assert t["ret_pct"] == round(0.5 - tase.COST, 3) and t["size_ils"] == 5000


def test_an_unbooked_past_day_is_found_for_settlement():
    import json
    from tradinglab.cloud import Cloud
    with tempfile.TemporaryDirectory() as h:
        b = R.Robot(h, os.path.join(h, "KILL"))
        b.s["days"][DAY] = dict(entries=0, pnl_ils=0.0, halted=None, tase_admissions={"AAA": 5000})
        b.save(datetime(2026, 12, 25, 9, tzinfo=timezone.utc))
        json.dump(dict(days={DAY: dict(plan=PLAN)}), open(os.path.join(h, "tase.json"), "w"))
        c = Cloud(home=h, now=datetime(2026, 12, 28, 6, tzinfo=timezone.utc))
        assert c._tase_unsettled(date(2026, 12, 28)) == DAY
        json.dump(dict(days={DAY: dict(plan=PLAN, evaluated_at="x")}), open(os.path.join(h, "tase.json"), "w"))
        assert c._tase_unsettled(date(2026, 12, 28)) is None


# ---- Dot #50: alerts and ledger follow the modeled late fill
def _late_row(**kw):
    r = dict(symbol="AAA", name="אאא", side="קנייה", open=97.0, last=98.0, implied=100.0, gap_diff=3.1, size_ils=5000,
             ret_pct=0.5, stop_pct=3.0, entry_after=_at(18).isoformat(), entry_pending=False, entry=97.5,
             entry_at=_at(20).isoformat(), exited_at=None, exit_reason=None)
    r.update(kw)
    return r


def test_no_bought_alert_while_the_fill_is_pending():
    assert tase.live_alerts(DAY, {"AAA": _late_row(entry_pending=True, entry=None, entry_at=None)}, {}) == []


def test_one_paper_alert_at_the_fill_with_entry_price_and_time():
    out = tase.live_alerts(DAY, {"AAA": _late_row()}, {"AAA": _late_row(entry_pending=True, entry=None)})
    assert len(out) == 1 and out[0][0] == f"tase-live-{DAY}-AAA"
    assert "97.50" in out[0][2] and "10:20" in out[0][2] and "לא בוצעה פקודה אמיתית" in out[0][2]
    assert tase.live_alerts(DAY, {"AAA": _late_row()}, {"AAA": _late_row()}) == []          # repeat poll: nothing new
    ex = tase.live_alerts(DAY, {"AAA": _late_row(exited_at=_at(35).isoformat(), exit_reason="vwap")}, {"AAA": _late_row()})
    assert len(ex) == 1 and ex[0][0].startswith("tase-exit-") and "97.50" in ex[0][2]
    assert "13:50" in out[0][2]                                                               # 25.12 is a Friday


def test_bar_without_open_is_not_a_fill():
    class NoOpen(P):
        def intraday(self, sym, i, d):
            bars = P().intraday(sym, i, d).bars
            bars[4] = S(time=_at(20), open=None, high=9800, low=9745, close=9790, volume=50)   # a feed row with no open
            return S(bars=bars)
    row = tase.live_rows(NoOpen(), DAY, PLAN, budget=10000, cap=6667, entries={"AAA": _at(18).isoformat()})["AAA"]
    assert row["entry_pending"] and row["entry"] is None


def test_ledger_books_the_fill_and_skips_no_fill():
    with tempfile.TemporaryDirectory() as h:
        b = R.Robot(h, os.path.join(h, "KILL"))
        b.s["days"][DAY] = dict(entries=0, pnl_ils=0.0, halted=None, tase_admissions={"AAA": 5000, "BBB": 5000})
        cash = b.s["cash_ils"]
        filled = dict(symbol="AAA", name="אאא", side="קנייה", open=97.0, close=98.0, entry=97.5, entry_at=_at(20).isoformat(),
                      entry_after=_at(18).isoformat(), ret_pct=0.3, exit="close", size_ils=5000, pnl_ils=15.0)
        nofill = dict(filled, symbol="BBB", entry=None, entry_at=None, exit="no_fill", ret_pct=0.0, pnl_ils=0.0)
        b.book_tase(DAY, [filled, nofill], datetime(2026, 12, 25, 16, tzinfo=timezone.utc))
        assert [t["symbol"] for t in b.s["trades"]] == ["AAA"] and len(b.s["orders"]) == 1
        t = b.s["trades"][0]
        assert t["entry"] == 97.5 and t["opened"] == _at(20).isoformat() and t["shares"] == round(5000 / 97.5)
        assert b.s["orders"][0]["price"] == 97.5 and round(b.s["cash_ils"] - cash, 2) == 15.0


def test_tel_aviv_trade_is_at_most_3000_from_28_12():
    assert tase.day_size("2026-12-28", 19365, 2, None, 19365) == 3000.0
    assert tase.day_size("2026-12-25", 19365, 2, None, 19365) > 9000          # the old days stay as they were
    assert tase.day_size("2026-12-28", 4000, 2, None, 19365) == 2000.0        # less cash than that: the cash
