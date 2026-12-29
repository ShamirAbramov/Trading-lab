"""29.12: once a Tel Aviv trade has exited, a later Yahoo revision of a bar must not change its exit or result."""
from tradinglab import tase

OLD = {"ICL": dict(symbol="ICL", side="קנייה", entry_at="2026-12-30T08:20:00+00:00", exited_at="2026-12-30T08:30:00+00:00",
                   exit_reason="vwap", ret_pct=-0.39, pnl_ils=-8.07, size_ils=2070)}


def test_exited_row_keeps_first_exit():
    new = {"ICL": dict(OLD["ICL"], ret_pct=-0.327, pnl_ils=-6.77, exited_at="2026-12-30T08:35:00+00:00")}
    got = tase.freeze_exits("2026-12-30", new, OLD)
    assert got["ICL"]["ret_pct"] == -0.39 and got["ICL"]["exited_at"] == "2026-12-30T08:30:00+00:00"


def test_open_rows_and_new_rows_still_update():
    old = {"ESLT": dict(symbol="ESLT", side="קנייה", entry_at="x", exited_at=None, ret_pct=0.1)}
    new = {"ESLT": dict(old["ESLT"], ret_pct=0.2), "ICL": dict(OLD["ICL"])}
    got = tase.freeze_exits("2026-12-30", new, old)
    assert got["ESLT"]["ret_pct"] == 0.2 and got["ICL"]["ret_pct"] == -0.39


def test_different_fill_is_not_frozen():
    new = {"ICL": dict(OLD["ICL"], entry_at="2026-12-30T08:25:00+00:00", ret_pct=0.5)}
    assert tase.freeze_exits("2026-12-30", new, OLD)["ICL"]["ret_pct"] == 0.5


def test_days_before_are_unchanged():
    new = {"ICL": dict(OLD["ICL"], ret_pct=-0.327)}
    assert tase.freeze_exits("2026-12-29", new, OLD)["ICL"]["ret_pct"] == -0.327
