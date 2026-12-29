"""Owner 29.12 "כן, למעקב בלבד": Tel Aviv records signals only from 30.12."""
from datetime import datetime, timezone
import os
import tempfile

from tradinglab import robot as R


def _bot(home):
    os.makedirs(home, exist_ok=True)
    return R.Robot(home, os.path.join(home, "KILL"))


def test_window():
    assert not R.tase_track_only("2026-12-29")
    assert R.tase_track_only("2026-12-24")
    assert R.tase_track_only("2026-12-30") and R.tase_track_only("2027-03-01")


def test_watch_only_reserves_and_admits_nothing():
    with tempfile.TemporaryDirectory() as h:
        b = _bot(h)
        now = datetime(2026, 12, 30, 8, 10, tzinfo=timezone.utc)
        assert b.reserve_tase("2026-12-30", now=now) == 0.0
        assert "29.12" in b.s["tase_reserved"]["blocked"]
        rows = {"ICL": dict(size_ils=3000, gap_diff=2.4, open=1507.0, opened="2026-12-30T08:00:00+00:00", side="קנייה")}
        assert b.admit_tase("2026-12-30", rows, now) == {}
