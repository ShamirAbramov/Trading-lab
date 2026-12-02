import unittest
from datetime import date

from tradinglab.data.sp500_history import parse, pre_inclusion_filter

WIKI = """{| class="wikitable sortable" id="constituents"
|-
| {{NyseSymbol|MMM}} || [[3M]] || Industrials || 1957-03-04 || 66740
|-
| {{NasdaqSymbol|PLTR}} || [[Palantir]] || IT || 2024-09-23 || 1321655
|-
| {{NyseSymbol|BRK.B}} || [[Berkshire]] || Financials || 2010-02-16 || 1067983
|}
== Selected changes ==
| {{NyseSymbol|OLD}} || 2001-01-01
"""


class Sp500HistoryTest(unittest.TestCase):
    def test_parse_and_filter(self):
        a = parse(WIKI)
        self.assertEqual(a, {"MMM": date(1957, 3, 4), "PLTR": date(2024, 9, 23), "BRK-B": date(2010, 2, 16)})
        ex = pre_inclusion_filter(a)
        self.assertTrue(ex(dict(symbol="PLTR", entry_time="2023-05-01T09:30:00-04:00")))
        self.assertFalse(ex(dict(symbol="PLTR", entry_time="2025-01-02T09:30:00-05:00")))
        self.assertFalse(ex(dict(symbol="DOGZ", entry_time="2020-01-02T09:30:00-05:00")))   # unknown: kept


if __name__ == "__main__":
    unittest.main()
