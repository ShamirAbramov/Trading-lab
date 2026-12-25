"""Read-only watchdog validation; no issue, dispatch or notification calls."""
from datetime import datetime, timedelta, timezone

from tradinglab.watchdog import assess, SWING_SCAN_MAX_AGE

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)  # closed session


def codes(scan=None, *, health_time=NOW, include=True):
    site = {
        "overview": {"built": NOW.isoformat(), "health": {"swing": {"last_ok": health_time.isoformat()}}},
        "settings": {"alerts": {"channels": ["fixture"]}},
    }
    if include:
        site["scan_swing"] = scan
    findings = assess(NOW, [{"status": "in_progress", "run_started_at": NOW.isoformat()}], site)
    return {item["code"] for item in findings}


def test_fresh_heartbeat_never_hides_stale_publication():
    old = NOW - timedelta(minutes=SWING_SCAN_MAX_AGE + 1)
    assert codes({"created": old.isoformat(), "universe": 1525, "fetched": 1524}) == {"swing_publication_stale"}
    assert "swing_scan_stale" in codes({"created": NOW.isoformat(), "universe": 1525, "fetched": 1524},
                                      health_time=old)


def test_partial_coverage_warns_without_perpetual_single_ticker_incident():
    assert codes({"created": NOW.isoformat(), "coverage_status": "partial", "universe": 1525, "fetched": 1068}) == {
        "swing_publication_partial"
    }
    assert codes({"created": NOW.isoformat(), "coverage_status": "partial", "universe": 1525, "fetched": 1524}) == set()
    assert codes({"created": NOW.isoformat(), "coverage_status": "partial", "universe": 10, "fetched": 7}) == {
        "swing_publication_partial"
    }
    assert codes({"created": NOW.isoformat(), "coverage_status": "partial"}) == {"swing_publication_partial"}


def test_explicit_missing_publication_is_not_stale_or_healthy():
    assert codes(None) == {"swing_publication_missing"}
    assert codes(include=False) == set()
