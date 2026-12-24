"""The read-only agents screen ships with the site, and the small-cap book is published without its cache."""
import json
import os
import tempfile
import unittest

from tradinglab import cloud


class AgentsScreenSite(unittest.TestCase):
    def test_page_and_smallcap_published(self):
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(home, "smallcap_book.json"), "w", encoding="utf-8") as f:
                json.dump({"kind": "smallcap_breakouts", "equity_ils": 20000.0, "trades": [], "adv_cache": {"X": 1.0}}, f)
            out = cloud.build_site(home, os.path.join(tmp, "site"))
            self.assertTrue(os.path.isfile(os.path.join(out, "agents.html")))
            with open(os.path.join(out, "data", "smallcap_book.json"), encoding="utf-8") as f:
                sc = json.load(f)
            self.assertEqual(sc["equity_ils"], 20000.0)
            self.assertNotIn("adv_cache", sc)
            with open(os.path.join(out, "agents.html"), encoding="utf-8") as f:
                page = f.read()
            for forbidden in ("place_order", "method: \"POST\"", "method:'POST'"):   # read-only screen
                self.assertNotIn(forbidden, page)


if __name__ == "__main__":
    unittest.main()
