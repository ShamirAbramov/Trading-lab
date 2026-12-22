"""Offline unit fixtures for capped swing recovery, without provider/network calls."""
from datetime import datetime, date, timezone

from tradinglab.core.bars import Bar, Series
from tradinglab.swing_fetch import cache_context, completed_session, load_resume, save_resume


def test_same_session_resume_only_real_fresh_series(tmp_path):
    expected = date(2025, 10, 1)
    old = datetime(2025, 9, 30, 13, 30, tzinfo=timezone.utc)
    now = datetime(2025, 10, 1, 13, 30, tzinfo=timezone.utc)
    path = tmp_path / "resume.json"
    def series(sym, time, synthetic=False):
        return Series(sym, "1d", [Bar(time, 1, 2, 1, 2, 50)], "fixture", synthetic)
    symbols = ["FRESH", "STALE", "MOCK"]
    context = cache_context(symbols, ["yahoo", "stooq"], object())
    save_resume(path, {"FRESH": series("FRESH", now), "STALE": series("STALE", old),
                      "MOCK": series("MOCK", now, True)}, expected, context)
    assert list(load_resume(path, ["FRESH", "STALE", "MOCK"], expected, context)) == ["FRESH"]
    assert not load_resume(path, ["FRESH"], date(2025, 10, 2), context)
    assert not load_resume(path, ["FRESH"], expected, cache_context(symbols, ["stooq", "yahoo"], object()))
    assert not load_resume(path, ["FRESH"], expected, cache_context(["FRESH"], ["yahoo", "stooq"], object()))
    assert not load_resume(path, ["FRESH"], expected, cache_context(symbols, ["yahoo", "stooq"], object(), days=421))


def test_latest_completed_session_waits_for_close():
    assert completed_session(datetime(2025, 10, 1, 20, 19, tzinfo=timezone.utc)) == date(2025, 9, 30)
    assert completed_session(datetime(2025, 10, 1, 20, 20, tzinfo=timezone.utc)) == date(2025, 10, 1)
    assert completed_session(datetime(2025, 10, 4, 20, 20, tzinfo=timezone.utc)) == date(2025, 10, 3)
