"""Review 30.12: a position without a stored FX rate is valued at the robot's FX mark, not a fixed 3.6."""
import os
import tempfile
from datetime import datetime, timezone

from tradinglab import robot as R


def test_sell_without_fx_uses_valuation_fx():
    with tempfile.TemporaryDirectory() as h:
        b = R.Robot(h, os.path.join(h, "KILL"))
        b.s["fx_mark"] = dict(rate=3.2)
        b.s["positions"]["XYZ"] = dict(shares=10, entry=100.0, day="2026-12-30", opened="2026-12-30T15:00:00+00:00",
                                       risk_ils=100.0, last=100.0)
        cash0 = b.s["cash_ils"]
        b._sell("XYZ", b.s["positions"]["XYZ"], 100.0, "time", datetime(2026, 12, 30, 20, 0, tzinfo=timezone.utc))
        got = b.s["cash_ils"] - cash0
        assert 3000 < got < 3200          # 10 x ~$100 x 3.2, not x 3.6 (= 3600)


def test_daily_stop_fires_before_weekly():
    assert R.DAILY_LOSS_ILS < R.WEEKLY_LOSS_ILS
