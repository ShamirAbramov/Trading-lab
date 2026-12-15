import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.brain import memory, report

NOW = datetime(2026, 12, 15, 18, tzinfo=timezone.utc)     # Tuesday, 20:00 in Israel


class Report(unittest.TestCase):
    def test_day_and_week_counts_and_point_in_time(self):
        with tempfile.TemporaryDirectory() as h:
            t = (NOW - timedelta(hours=3)).isoformat()
            old = (NOW - timedelta(days=2)).isoformat()            # Sunday: in the Israeli week, not the day
            recs = [dict(kind="review", key="a", t_event=t, market="us", symbol="A", agents=dict(judge=dict(stance="bull")),
                         decision=dict(action="wait")),
                    dict(kind="outcome", key="a", t_event=t, t_known=(NOW - timedelta(hours=1)).isoformat(), market="us",
                         result=dict(ret_pct=1.5)),
                    dict(kind="signal", key="b", t_event=old, market="tase", symbol="B"),
                    dict(kind="outcome", key="c", t_event=t, t_known=(NOW + timedelta(hours=1)).isoformat(), market="us",
                         result=dict(ret_pct=-9.0))]                # known only later: must not appear
            memory.append(h, recs)
            d = report.write(h, "day", NOW)
            self.assertEqual((d["signals"], d["reviewed"], d["closed"], d["closed_avg_pct"]), (1, 1, 1, 1.5))
            self.assertEqual(d["actions"], {"wait": 1})
            w = report.write(h, "week", NOW)
            self.assertEqual(w["signals"], 2)
            self.assertTrue(os.path.exists(os.path.join(h, "reports", "ai-week-latest.md")))
            self.assertIn("כסף וירטואלי בלבד", w["text_he"])


if __name__ == "__main__":
    unittest.main()
