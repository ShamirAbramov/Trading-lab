import unittest

import _path  # noqa: F401
from tradinglab.brain import score


def x(market, risk=2.0, rvol=3.0, ch=4.0):
    return dict(market=market, data_quality="ok",
                setup=dict(price=100.0, stop=100 - risk, target=100 + 2 * risk, rvol=rvol, change_pct=ch))


class TestedWeights(unittest.TestCase):
    def test_us_uses_lab_weights_and_says_so(self):
        s = score.score(x("us"))
        self.assertTrue(s["weights_tested"])
        self.assertEqual(s["weights_source"], "lab/research/score_lab.json")
        used = {p["factor"] for p in s["parts"] if p["points"] is not None}
        self.assertEqual(used, {"cost", "liquidity"})          # untested factors carry no weight

    def test_wider_stop_scores_higher_in_us(self):             # costs are a smaller share of the risk
        self.assertGreater(score.score(x("us", risk=4.0))["score"], score.score(x("us", risk=0.8))["score"])

    def test_tase_stays_provisional(self):
        s = score.score(x("tase"))
        self.assertFalse(s["weights_tested"])
        self.assertIn("זמניים", s["note_he"])


if __name__ == "__main__":
    unittest.main()
