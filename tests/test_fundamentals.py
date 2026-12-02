import io
import json
import os
import tempfile
import unittest
import zipfile
from datetime import date, datetime

import _path  # noqa: F401
from tradinglab.data import fundamentals as fd
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.news.sources import EdgarClient

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def fx(name):
    with open(os.path.join(FIX, name), "rb") as f:
        return f.read()


CF = fd.compact_companyfacts(json.loads(fx("sec_companyfacts.json")))


def form345_zip():
    sub = ("ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERCIK\tISSUERTRADINGSYMBOL\n"
           "0001-1\t02-MAY-2023\t4\t1234\tEXM\n"
           "0001-2\t10-MAY-2023\t4\t1234\tEXM\n"
           "0001-3\t03-MAY-2023\t4\t9999\tOTH\n"
           "0001-4\t04-MAY-2023\t3\t1234\tEXM\n")
    tr = ("ACCESSION_NUMBER\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\n"
          "0001-1\tP\t100\t10\tA\n"
          "0001-1\tS\t50\t10\tD\n"
          "0001-2\tP\t200\t11\tA\n"
          "0001-3\tP\t300\t5\tA\n"
          "0001-4\tP\t1\t1\tA\n")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("SUBMISSION.tsv", sub)
        z.writestr("NONDERIV_TRANS.tsv", tr)
    return b.getvalue()


class TestCompanyFacts(unittest.TestCase):
    def test_compact_keeps_only_needed(self):
        self.assertIn("Revenues", CF["revenue"])
        self.assertNotIn("Assets", json.dumps(CF))
        self.assertIn("EntityCommonStockSharesOutstanding", CF["shares"])

    def test_nothing_known_before_first_filing(self):
        f = fd.fundamentals_at(CF, date(2022, 4, 28))      # filed that day -> not yet usable
        self.assertIsNone(f["rev_growth"])
        self.assertIsNone(f["profitable"])

    def test_first_quarter_without_history(self):
        f = fd.fundamentals_at(CF, date(2022, 5, 1))
        self.assertIsNone(f["rev_growth"])
        self.assertIs(f["profitable"], False)
        self.assertIsNone(f["share_growth"])

    def test_annual_period_wins_when_latest(self):
        f = fd.fundamentals_at(CF, date(2023, 3, 1))
        self.assertAlmostEqual(f["rev_growth"], 0.15)
        self.assertEqual(f["period_end"], "2022-12-31")
        self.assertIsNone(f["profitable"])                 # latest net income is too old (stale)

    def test_point_in_time_on_filing_day(self):
        self.assertEqual(fd.fundamentals_at(CF, date(2023, 4, 27)), fd.fundamentals_at(CF, date(2023, 3, 1)))

    def test_quarter_yoy_uses_same_filing_comparatives(self):
        f = fd.fundamentals_at(CF, date(2023, 5, 1))
        self.assertAlmostEqual(f["rev_growth"], 0.20)
        self.assertIs(f["profitable"], True)
        self.assertAlmostEqual(f["eps_growth"], 0.5)        # split-adjusted 0.20, not the original 0.40
        self.assertAlmostEqual(f["share_growth"], 0.02)

    def test_ytd_periods_ignored(self):
        f = fd.fundamentals_at(CF, date(2023, 8, 1))
        self.assertAlmostEqual(f["rev_growth"], 0.20)

    def test_split_is_not_dilution(self):
        rows = [[None, "2022-07-01", 1000, "2022-07-10", "a"], [None, "2023-07-01", 4000, "2023-07-10", "b"]]
        self.assertIsNone(fd.shares_growth(rows, date(2023, 8, 1)))
        rows[1][2] = 1100
        self.assertAlmostEqual(fd.shares_growth(rows, date(2023, 8, 1)), 0.10)

    def test_share_classes_summed(self):
        rows = [[None, "2022-07-01", 600, "2022-07-10", "a"], [None, "2022-07-01", 400, "2022-07-10", "a"],
                [None, "2023-07-01", 700, "2023-07-10", "b"], [None, "2023-07-01", 400, "2023-07-10", "b"]]
        self.assertAlmostEqual(fd.shares_growth(rows, date(2023, 8, 1)), 0.10)

    def test_empty_and_garbage(self):
        self.assertIsNone(fd.fundamentals_at({}, date(2023, 1, 1))["rev_growth"])
        self.assertEqual(fd.compact_companyfacts({})["revenue"], {})
        bad = {"revenue": {"Revenues": [["x", None, "v", "y"]]}}
        self.assertIsNone(fd.fundamentals_at(bad, date(2023, 1, 1))["rev_growth"])


class TestYahooProxy(unittest.TestCase):
    def test_annual_with_lag(self):
        def ser(t, pts):
            return {"meta": {"type": [t]}, t: [{"asOfDate": d, "reportedValue": {"raw": v}} for d, v in pts]}
        js = {"timeseries": {"result": [
            ser("annualTotalRevenue", [("2023-12-31", 100.0), ("2024-12-31", 120.0)]),
            ser("annualNetIncome", [("2024-12-31", 5.0)]),
            ser("annualDilutedAverageShares", [("2023-12-31", 1000.0), ("2024-12-31", 1060.0)]),
            {"meta": {"type": ["annualDilutedEPS"]}, "annualDilutedEPS": [None]}]}}
        cf = fd.compact_from_yahoo(js)
        self.assertIsNone(fd.fundamentals_at(cf, date(2025, 3, 15), 460)["rev_growth"])   # before assumed filing
        f = fd.fundamentals_at(cf, date(2025, 3, 20), 460)
        self.assertAlmostEqual(f["rev_growth"], 0.20)
        self.assertIs(f["profitable"], True)
        self.assertAlmostEqual(f["share_growth"], 0.06)
        self.assertEqual(fd.compact_from_yahoo({})["revenue"], {})


class TestInsider(unittest.TestCase):
    def test_form345_purchases_only(self):
        idx = fd.parse_form345_zip(form345_zip(), {1234}).finalize()
        self.assertEqual(idx.by_cik[1234], [(date(2023, 5, 2), 1000.0), (date(2023, 5, 10), 2200.0)])
        self.assertNotIn(9999, idx.by_cik)

    def test_window_is_strictly_before(self):
        idx = fd.parse_form345_zip(form345_zip(), None).finalize()
        self.assertEqual(idx.window(1234, date(2023, 5, 2)), (0, 0.0))
        self.assertEqual(idx.window(1234, date(2023, 5, 3)), (1, 1000.0))
        self.assertEqual(idx.window(1234, date(2023, 6, 1)), (2, 3200.0))
        self.assertEqual(idx.window(1234, date(2023, 9, 1)), (0, 0.0))     # older than 90 days
        self.assertEqual(idx.window(9999, date(2023, 6, 1)), (1, 1500.0))

    def test_coverage(self):
        idx = fd.parse_form345_zip(form345_zip(), None).finalize()
        idx.covered_from, idx.covered_until = date(2023, 1, 1), date(2023, 6, 30)
        self.assertIsNone(idx.window(1234, date(2023, 2, 1)))      # 90-day look-back not covered
        self.assertIsNone(idx.window(1234, date(2023, 9, 1)))      # after the last data set
        self.assertEqual(idx.window(1234, date(2023, 6, 1)), (2, 3200.0))

    def test_form4_xml(self):
        buys = fd.parse_form4_xml(fx("sec_form4.xml"))
        self.assertEqual(len(buys), 1)
        self.assertAlmostEqual(buys[0]["usd"], 50500.0)
        self.assertEqual(fd.parse_form4_xml(b"<not xml"), [])

    def test_quarters(self):
        self.assertEqual(fd.form345_quarters(date(2022, 11, 5), date(2023, 4, 1)), ["2022q4", "2023q1", "2023q2"])


class FakeTransport:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, headers, body, timeout):
        self.calls.append(url)
        for k, v in self.routes.items():
            if k in url:
                if isinstance(v, Exception):
                    raise v
                return v
        raise HttpError(url, 404, "not found")


def submissions():
    return json.dumps({"filings": {"recent": {
        "form": ["4", "10-Q", "4"], "filingDate": ["2023-05-03", "2023-04-27", "2022-01-05"],
        "accessionNumber": ["0001-23-1", "0001-23-2", "0001-22-3"],
        "primaryDocument": ["xslF345X05/form4.xml", "q.htm", "old.xml"]}}}).encode()


class TestService(unittest.TestCase):
    def make(self, routes, cache=None):
        t = FakeTransport(routes)
        http = HttpClient(transport=t, sleep=lambda s: None, retries=0)
        return fd.FundamentalsService(EdgarClient(http, "test agent t@example.com"), cache_dir=cache), t

    def test_features_live(self):
        svc, t = self.make({"company_tickers": fx("sec_tickers.json"), "companyfacts": fx("sec_companyfacts.json"),
                            "submissions": submissions(), "/form4.xml": fx("sec_form4.xml")})
        cik_sym = next(iter(json.loads(fx("sec_tickers.json")).values()))["ticker"]
        f = svc.features_for(cik_sym, date(2023, 5, 10))
        self.assertAlmostEqual(f["rev_growth"], 0.20)
        self.assertEqual(f["insider_buys"], 1)
        self.assertTrue(any(u.endswith("/0001231/form4.xml") for u in t.calls))   # raw XML, not the xsl view
        self.assertIn("רווחית וצומחת", fd.tags_for(f))
        self.assertIn("קניות מנהלים", fd.tags_for(f))

    def test_network_failure_never_raises(self):
        svc, _ = self.make({"company_tickers": fx("sec_tickers.json"), "companyfacts": HttpError("u", 503, "down"),
                            "submissions": HttpError("u", 503, "down")})
        sym = next(iter(json.loads(fx("sec_tickers.json")).values()))["ticker"]
        self.assertIsNone(svc.features_for(sym, date(2023, 5, 10)))
        self.assertIn(sym, svc.errors)
        self.assertIsNone(svc.features_for("NOPE_NOT_LISTED", date(2023, 5, 10)))

    def test_insider_failure_keeps_fundamentals(self):
        svc, _ = self.make({"company_tickers": fx("sec_tickers.json"), "companyfacts": fx("sec_companyfacts.json"),
                            "submissions": HttpError("u", 503, "down")})
        sym = next(iter(json.loads(fx("sec_tickers.json")).values()))["ticker"]
        f = svc.features_for(sym, date(2023, 5, 10))
        self.assertIs(f["profitable"], True)
        self.assertIsNone(f["insider_buys"])

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            routes = {"company_tickers": fx("sec_tickers.json"), "companyfacts": fx("sec_companyfacts.json"),
                      "submissions": submissions(), "/form4.xml": fx("sec_form4.xml")}
            sym = next(iter(json.loads(fx("sec_tickers.json")).values()))["ticker"]
            svc, t = self.make(routes, d)
            a = svc.features_for(sym, date(2023, 5, 10))
            svc2, t2 = self.make(routes, d)
            b = svc2.features_for(sym, date(2023, 5, 10))
            self.assertEqual(a, b)
            self.assertFalse(any("companyfacts" in u or "submissions" in u for u in t2.calls))

    def test_tags_empty(self):
        self.assertEqual(fd.tags_for(None), [])
        self.assertEqual(fd.tags_for({"profitable": False, "share_growth": 0.08}), ["מפסידה", "דילול מניות"])


if __name__ == "__main__":
    unittest.main()
