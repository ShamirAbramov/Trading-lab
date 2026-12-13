"""New York ML (shadow): the radar replay uses the live rules and only bars up to the break, the archive grows without
duplicates, and the walk-forward test finds a real pattern but not noise."""
import random
import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import ml_us
from tradinglab.core.bars import Bar

UTC = timezone.utc
OPEN = datetime(2026, 12, 8, 14, 30, tzinfo=UTC)          # Tuesday 9:30 New York


def session(drift=0.002, n=78):
    bars, p = [], 100.0
    for i in range(n):
        o = p
        p = p * (1 + drift)
        bars.append(Bar(OPEN + timedelta(minutes=5 * i), o, p * 1.001, o * 0.999, p, 300_000))
    return bars


DF = dict(prev_close=97.0, prev_ret=1.0, vol20=2.0, log_dollar_vol=8.0, adv=2_000_000)


class MlUsTest(unittest.TestCase):
    def test_replay_finds_breakouts_with_live_rules(self):
        rows = ml_us.replay_day(session(), DF, {})
        self.assertTrue(rows)
        r = rows[0]
        self.assertEqual(set(r["x"]), set(ml_us.FEATS))
        self.assertGreaterEqual(r["x"]["change_pct"], 2.0)            # radar.MIN_UP_PCT
        self.assertGreaterEqual(r["x"]["rvol"], 1.5)                  # radar.MIN_RVOL
        self.assertEqual(r["y"], 1 if r["R"] > 0 else 0)

    def test_features_ignore_bars_after_the_break(self):
        a = ml_us.replay_day(session(), DF, {})
        b = session()
        k = next(i for i, x in enumerate(b) if x.time.isoformat() == a[0]["t"])
        crash = b[:k + 1] + [Bar(x.time, x.open * 0.5, x.open * 0.5, x.open * 0.4, x.open * 0.45, x.volume) for x in b[k + 1:]]
        c = ml_us.replay_day(crash, DF, {})
        self.assertEqual(a[0]["x"], c[0]["x"])                        # same features
        self.assertLess(c[0]["R"], a[0]["R"])                         # only the outcome changed

    def test_merge_no_duplicates(self):
        r1 = dict(symbol="A", t="2026-12-08T15:00:00+00:00", day="2026-12-08")
        r2 = dict(symbol="A", t="2026-12-09T15:00:00+00:00", day="2026-12-09")
        self.assertEqual(len(ml_us.merge([r1, r2], [dict(r2)])), 2)

    def _rows(self, pattern, seed):
        rnd = random.Random(seed)
        rows, d0 = [], datetime(2026, 1, 5, tzinfo=UTC)
        for i in range(2400):
            day = (d0 + timedelta(days=i // 30)).date().isoformat()
            x = {k: rnd.gauss(0, 1) for k in ml_us.FEATS}
            good = (x["rvol"] > 0) if pattern else rnd.random() < 0.5
            if rnd.random() < 0.15:
                good = not good
            R = rnd.uniform(0.2, 2) if good else -1.0
            rows.append(dict(symbol=f"S{i % 50}", t=f"{day}T15:{i % 60:02d}:00", day=day, x=x, R=R, y=1 if R > 0 else 0))
        return rows

    def test_walk_forward_pattern_vs_noise(self):
        now = datetime(2026, 12, 13, tzinfo=UTC)
        good = ml_us.build(self._rows(True, 1), now)
        self.assertTrue(good["active"])
        self.assertGreater(good["walk_forward"]["auc"], 0.7)
        self.assertFalse(ml_us.build(self._rows(False, 2), now)["active"])


if __name__ == "__main__":
    unittest.main()
