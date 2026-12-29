"""26.12: a live run waited 5h23m for a runner (created 12:44, job 18:07); the watchdog called it stuck at 473 min."""
from datetime import datetime, timezone

from tradinglab import watchdog

NOW = datetime(2026, 12, 26, 20, 37, tzinfo=timezone.utc)
RUN = dict(id=1, status="in_progress", created_at="2026-12-26T12:44:35Z", run_started_at="2026-12-26T12:44:35Z")


def _codes(runs):
    return {f["code"] for f in watchdog.assess(NOW, runs, {})}


def test_queue_time_is_not_stuck_time():
    assert "run_stuck" not in _codes([dict(RUN, job_started_at="2026-12-26T18:07:45Z")])


def test_a_job_running_too_long_is_still_stuck():
    assert "run_stuck" in _codes([dict(RUN, job_started_at="2026-12-26T12:45:00Z")])


def test_without_job_time_the_run_start_counts_as_before():
    assert "run_stuck" in _codes([RUN])
