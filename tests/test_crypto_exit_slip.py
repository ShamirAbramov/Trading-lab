"""Review 30.12: optional 0.1% slippage on market exits of the crypto paper book (off by default)."""
from datetime import datetime, timedelta, timezone

from tradinglab import crypto_paper as CP


def _run(since):
    CP.EXIT_SLIP_SINCE = since
    try:
        ent = datetime(2026, 12, 31, 10, 0, tzinfo=timezone.utc)
        book = dict(open=[dict(coin="X", entry=100.0, entered_at=ent.isoformat(), size_ils=1000.0, day="2026-12-31",
                               limit=97.0, stop=0.04, target=0.05, hold_min=30)], closed=[], seen={})
        bars = [dict(time=(ent + timedelta(minutes=5 * i)).isoformat(), open=100.0, high=100.5, low=99.5, close=100.0)
                for i in range(6)]
        CP.manage(book, "X", bars, ent + timedelta(minutes=40))
        return book["closed"][0]["ret_pct"]
    finally:
        CP.EXIT_SLIP_SINCE = None


def test_off_by_default_and_on_when_set():
    off, on = _run(None), _run("2026-12-31")
    assert abs((off - on) - 0.1) < 1e-6
