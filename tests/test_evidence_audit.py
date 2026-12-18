"""Issue #4: evidence must not overstate confidence when trades are correlated, when many strategies
were tried, or when there are too few independent weeks. Deterministic (seeded bootstrap, fixed data)."""
import unittest

import _path  # noqa: F401
from datetime import datetime, timedelta, timezone

from tradinglab.backtest.metrics import MIN_CLUSTERS_FOR_POSITIVE, evidence, summarize


def _week_start(i):
    return datetime(2025, 1, 6, 15, 0, tzinfo=timezone.utc) + timedelta(weeks=i)


def correlated(weeks, per_week, week_means):
    """per_week trades in each week, all sharing that week's outcome (one market move, many symbols)."""
    rs, times = [], []
    for w in range(weeks):
        m = week_means[w % len(week_means)]
        for k in range(per_week):
            rs.append(m + 0.01 * ((k % 3) - 1))
            times.append(_week_start(w) + timedelta(days=k % 5, minutes=k))
    return rs, times


class CorrelatedTrades(unittest.TestCase):
    def test_same_week_trades_widen_the_interval(self):
        rs, times = correlated(12, 10, [0.6, -0.3, 0.5, -0.2, 0.4, 0.1])
        iid, blk = evidence(rs), evidence(rs, times)
        self.assertEqual(iid["n_clusters"], 120)
        self.assertEqual(blk["n_clusters"], 12)
        self.assertGreater(blk["ci_high"] - blk["ci_low"], 1.5 * (iid["ci_high"] - iid["ci_low"]))

    def test_iid_positive_but_block_not_positive(self):
        # 120 trades look "proven" when treated as independent; there are only 12 independent weeks.
        rs, times = correlated(12, 10, [0.6, -0.3, 0.5, -0.2, 0.4, 0.1])
        self.assertEqual(evidence(rs)["grade"], "positive")
        self.assertNotEqual(evidence(rs, times)["grade"], "positive")


class MultipleStrategies(unittest.TestCase):
    def test_family_size_lowers_the_adjusted_bound(self):
        rs, times = correlated(40, 3, [0.3, -0.1, 0.25, 0.05])
        one, twelve = evidence(rs, times, n_tests=1), evidence(rs, times, n_tests=12)
        self.assertEqual(one["ci_low"], twelve["ci_low"])          # display interval unchanged
        self.assertLess(twelve["ci_low_adj"], one["ci_low_adj"])    # family-wise bound stricter

    def test_summarize_uses_entry_times_and_configured_family(self):
        rs, times = correlated(12, 10, [0.6, -0.3, 0.5, -0.2, 0.4, 0.1])
        trades = [dict(strategy="a" if i % 2 else "b", r_multiple=r, entry_time=t.isoformat(), pnl_ils=r * 100, mfe_pct=1.0, mae_pct=-0.5,
                       bars_held=3, reason="target") for i, (r, t) in enumerate(zip(rs, times))]
        res = dict(trades=trades, start_ils=20000, daily_equity={"d": 20000 + sum(rs) * 100},
                   strategies=[{"name": n} for n in "abcdefghijkl"])
        s = summarize(res)
        self.assertEqual(s["evidence"]["method"], "week-block")
        self.assertEqual(s["evidence"]["n_clusters"], 12)
        self.assertEqual(s["evidence"]["n_tests"], 12)               # 12 configured, only 2 traded
        self.assertEqual(s["by_strategy"]["a"]["evidence"]["n_tests"], 12)
        self.assertNotEqual(s["evidence"]["grade"], "positive")


class TooFewClusters(unittest.TestCase):
    def test_strong_result_with_few_weeks_is_not_positive(self):
        rs, times = correlated(MIN_CLUSTERS_FOR_POSITIVE - 1, 5, [0.5, 0.6, 0.4])
        ev = evidence(rs, times)
        self.assertGreater(ev["ci_low_adj"], 0)
        self.assertEqual(ev["grade"], "inconclusive")

    def test_same_result_with_enough_weeks_is_positive(self):
        rs, times = correlated(MIN_CLUSTERS_FOR_POSITIVE + 10, 5, [0.5, 0.6, 0.4])
        self.assertEqual(evidence(rs, times)["grade"], "positive")


if __name__ == "__main__":
    unittest.main()
