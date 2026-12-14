"""SEC filings as point-in-time events (items 2-5, 8 of the 41-item list). No network."""
import io
import os
import unittest
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from tradinglab.replay import sec_events as se
from tradinglab.replay import sec_filings as sf

ET = ZoneInfo("America/New_York")


class Filings(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(sf.classify("8-K", "2.02,9.01"), ["earnings"])
        self.assertEqual(sf.classify("8-K", "1.01,3.02"), ["material_8k", "unregistered"])
        self.assertEqual(sf.classify("8-K", "7.01,9.01"), [])
        self.assertEqual(sf.classify("10-Q", ""), ["periodic_10q"])
        self.assertEqual(sf.classify("424B5", ""), ["offering"])
        self.assertEqual(sf.classify("S-8", ""), [])          # employee plans are not counted as an offering
        self.assertEqual(sf.classify("4", ""), [])

    def test_entry_is_never_before_the_filing(self):
        dates = np.array(["2025-03-03", "2025-03-04", "2025-03-05"], dtype="datetime64[D]")
        at = lambda h, m, d=4: datetime(2025, 3, d, h, m, tzinfo=ET)  # noqa: E731
        self.assertEqual(sf.entry_index(at(8, 0), dates), 1)        # before the open: that day's open
        self.assertEqual(sf.entry_index(at(9, 30), dates), 2)       # at or after the open: next day
        self.assertEqual(sf.entry_index(at(12, 0), dates), 2)
        self.assertEqual(sf.entry_index(at(17, 0), dates), 2)
        self.assertEqual(sf.entry_index(at(17, 0, 5), dates), 3)    # after the last day: none
        sat = datetime(2025, 3, 1, 10, 0, tzinfo=ET)
        self.assertEqual(sf.entry_index(sat, dates), 0)

    def test_share_growth(self):
        facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            dict(accn="a1", filed="2024-01-01", end="2023-12-31", val=100),
            dict(accn="a2", filed="2024-04-01", end="2024-03-31", val=103),
            dict(accn="a3", filed="2024-07-01", end="2024-06-30", val=110),
            dict(accn="a4", filed="2024-10-01", end="2024-09-30", val=120)]}}}}}
        ev = sf.share_growth_events(facts, {"a2": "x2", "a3": "x3"})
        self.assertEqual([a for a, _ in ev], ["x3"])               # a4 has no acceptance time known: dropped
        self.assertAlmostEqual(ev[0][1], 110 / 103 - 1)
        self.assertEqual(sf.share_growth_events({}, {}), [])

    def test_insider(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tISSUERCIK\nA1\t320193\nA2\t320193\nA3\t320193\n")
            z.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n"
                       "A1\tP\t1000\t60\nA2\tP\t1000\t50\nA3\tS\t1000\t500\nA3\tA\t99999\t1\n")
        tr = sf.insider_trades(buf.getvalue())
        self.assertEqual(tr["A1"]["P"], 60000.0)
        self.assertEqual(tr["A3"]["S"], 500000.0)
        acc = {"A1": "2025-01-02T21:00:00.000Z", "A2": "2025-01-02T22:00:00.000Z", "A3": "2025-01-03T21:00:00.000Z"}
        ev = sf.insider_events(tr, acc)
        self.assertEqual(ev, [("insider_buy", "2025-01-02T21:00:00.000Z", 110000.0)])   # same day adds up; sell under 1M

    def test_window_return(self):
        o, c = np.array([10., 11., 12.]), np.array([10.5, 11.5, 13.])
        self.assertAlmostEqual(sf.window_return(o, c, 1, 2), 13 / 11 - 1)
        self.assertTrue(np.isnan(sf.window_return(o, c, 2, 2)))

    def test_stats_and_cache(self):
        os.environ.pop(se.CONTACT_ENV, None)
        with self.assertRaises(RuntimeError):          # no contact address: no request at all
            se.user_agent()
        self.assertEqual(set(se.STATS), {"requests", "retries", "failures", "cache_hits", "bytes", "seconds"})


if __name__ == "__main__":
    unittest.main()
