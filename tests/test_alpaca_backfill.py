"""18.12: the New York back-fill never started: every night Alpaca answered HTTP 400, because the symbol list has
BRK-B and BF-B (Yahoo's dash) where Alpaca writes BRK.B. Symbols are now sent with a dot and mapped back, and a
batch Alpaca still refuses is retried one symbol at a time, skipping only the refused one."""
import tempfile
import unittest
import urllib.parse
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab import ml_us
from tradinglab.core.io import write_json
from tradinglab.data.alpaca import AlpacaData, AlpacaError


def transport(refuse=("BAD",)):
    seen = []

    def t(url, headers):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        syms = q["symbols"][0].split(",")
        seen.append(syms)
        if any("-" in s or s in refuse for s in syms):
            raise AlpacaError("HTTP 400 invalid symbol")
        t0 = datetime(2026, 6, 1, 14, 30, tzinfo=timezone.utc)
        return dict(bars={s: [dict(t=t0.isoformat().replace("+00:00", "Z"), o=1, h=1, l=1, c=1, v=1)] for s in syms})
    return t, seen


class AlpacaSymbols(unittest.TestCase):
    def test_share_class_is_sent_with_a_dot_and_returned_with_a_dash(self):
        t, seen = transport()
        d = AlpacaData("k", "s", transport=t, sleep=lambda s: None)
        out = d.bars(["BRK-B", "AAPL"], "1Day", datetime(2026, 6, 1, tzinfo=timezone.utc),
                     datetime(2026, 6, 2, tzinfo=timezone.utc))
        self.assertEqual(seen[0], ["BRK.B", "AAPL"])
        self.assertEqual(len(out["BRK-B"]), 1)

    def test_backfill_skips_only_the_refused_symbol(self):
        t, seen = transport()
        d = AlpacaData("k", "s", transport=t, sleep=lambda s: None)
        with tempfile.TemporaryDirectory() as h:
            write_json(f"{h}/ml_us/meta.json", dict(symbols=["AAPL", "BAD", "MSFT"], backfilled_to="2026-09-01"))
            r = ml_us.backfill(h, d, now=datetime(2026, 12, 19, tzinfo=timezone.utc), log=lambda m: None)
        self.assertEqual(r["skipped"], ["BAD"])
        self.assertEqual(r["backfilled_to"], (datetime(2026, 9, 1) - timedelta(days=ml_us.CHUNK_DAYS)).date().isoformat())

    def test_rate_limit_keeps_the_chunk_to_do(self):
        """Codex 19.12: HTTP 429 after the retries matched "HTTP 4", every symbol went to skipped and backfilled_to
        moved on with no rows, so the next run would never fetch that period."""
        calls = []

        def t(url, headers):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            syms = q["symbols"][0].split(",")
            calls.append(syms)
            if syms != ["SPY"]:
                raise AlpacaError("HTTP 429")
            t0 = datetime(2026, 6, 1, 14, 30, tzinfo=timezone.utc)
            return dict(bars={s: [dict(t=t0.isoformat().replace("+00:00", "Z"), o=1, h=1, l=1, c=1, v=1)] for s in syms})
        d = AlpacaData("k", "s", transport=t, sleep=lambda s: None)
        with tempfile.TemporaryDirectory() as h:
            write_json(f"{h}/ml_us/meta.json", dict(symbols=["AAA", "BBB"], backfilled_to="2026-09-01"))
            with self.assertRaises(AlpacaError):
                ml_us.backfill(h, d, now=datetime(2026, 12, 19, tzinfo=timezone.utc), log=lambda m: None)
            from tradinglab.core.io import read_json
            self.assertEqual(read_json(f"{h}/ml_us/meta.json")["backfilled_to"], "2026-09-01")   # not advanced
            # the next run, with the limit gone, fills that chunk once and moves on
            t2, _ = transport()
            r = ml_us.backfill(h, AlpacaData("k", "s", transport=t2, sleep=lambda s: None),
                               now=datetime(2026, 12, 19, tzinfo=timezone.utc), log=lambda m: None)
            self.assertEqual(r["skipped"], [])
            self.assertEqual(r["backfilled_to"], (datetime(2026, 9, 1) - timedelta(days=ml_us.CHUNK_DAYS)).date().isoformat())

    def test_only_refused_codes_count_as_a_bad_symbol(self):
        for msg, want in (("HTTP 400 invalid symbol", True), ("HTTP 422", True), ("HTTP 404", True),
                          ("HTTP 429", False), ("HTTP 403", False), ("HTTP 401", False), ("URLError", False)):
            self.assertEqual(ml_us._refused(AlpacaError(msg)), want, msg)


if __name__ == "__main__":
    unittest.main()
