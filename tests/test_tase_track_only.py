from datetime import datetime, timezone
import tempfile

from tradinglab import robot as R
from tradinglab import tase


def _bot(home):
    import os
    os.makedirs(home, exist_ok=True)
    return R.Robot(home, os.path.join(home, "KILL"))


def test_track_only_reserves_nothing_and_admits_nothing():
    with tempfile.TemporaryDirectory() as h:
        b = _bot(h)
        now = datetime(2026, 12, 28, 8, 10, tzinfo=timezone.utc)
        assert b.reserve_tase("2026-12-28", now=now) == 0.0
        assert "מעקב" in b.s["tase_reserved"]["blocked"]
        rows = {"ICL": dict(size_ils=5000, gap_diff=2.4, open=1507.0, opened="2026-12-28T08:00:00+00:00", side="קנייה")}
        assert b.admit_tase("2026-12-28", rows, now) == {}
        assert b.remaining_entries("2026-12-28", "tase") == R.DAILY_ENTRY_CAP


def test_save_watch_keeps_first_seen():
    with tempfile.TemporaryDirectory() as h:
        t1 = datetime(2026, 12, 28, 8, 20, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 28, 8, 40, tzinfo=timezone.utc)
        tase.save_watch(h, "2026-12-28", {"ICL": dict(side="קנייה", open=1507.0, last=1509.0, gap_diff=2.4)}, t1)
        tase.save_watch(h, "2026-12-28", {"ICL": dict(side="קנייה", open=1507.0, last=1512.0, gap_diff=2.4)}, t2)
        from tradinglab.core.io import read_json
        import os
        w = read_json(os.path.join(h, "tase.json"))["days"]["2026-12-28"]["watch"]["ICL"]
        assert w["first_seen"] == t1.isoformat() and w["last"] == 1512.0
