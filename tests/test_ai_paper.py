import os
import tempfile
import unittest
from datetime import date

from tradinglab import ai_paper as AP


class AiPaperTest(unittest.TestCase):
    def test_frozen_model_loads_and_passes_its_self_test(self):
        m = AP.TreeModel.load()
        self.assertEqual(len(m.features), 11)
        self.assertEqual(len(m.selftest), 200)
        p = m.proba([0.5] * 11)
        self.assertTrue(0 < p < 1)

    def test_anchor_weeks(self):
        self.assertEqual(AP.anchor_week_of(date(2026, 12, 18)), date(2026, 12, 18))
        self.assertEqual(AP.anchor_week_of(date(2026, 12, 16)), date(2026, 12, 18))
        self.assertIsNone(AP.anchor_week_of(date(2026, 12, 25)))
        self.assertEqual(AP.anchor_week_of(date(2027, 1, 15)), date(2027, 1, 15))
        self.assertIsNone(AP.anchor_week_of(date(2026, 11, 20)))            # before the start

    def test_v3_exits(self):
        self.assertEqual(AP.run_trade(100, [("d1", 95), ("d2", 92.9)])[2], "stop")       # -7.1%
        self.assertEqual(AP.run_trade(100, [("d1", 130), ("d2", 110)])[2], "trail")      # 15% under the 130 peak
        days = [(f"d{i}", 101.0) for i in range(1, 61)]
        self.assertEqual(AP.run_trade(100, days)[:3], ("d60", 101.0, "time"))
        self.assertEqual(AP.run_trade(100, days[:10])[2], "open")

    def test_book_entry_next_close_and_spy_same_days(self):
        book = AP.empty_book()
        AP.add_cohort(book, "2026-12-18", [("AAA", 0.7), ("BBB", 0.6)], {"name": "m"})
        self.assertFalse(AP.add_cohort(book, "2026-12-18", [("AAA", 0.7)], {"name": "m"}))   # once per signal
        spy = [("2026-12-18", 600.0), ("2026-12-21", 606.0), ("2026-12-22", 612.0)]
        bars = {"AAA": [("2026-12-18", 50.0), ("2026-12-21", 10.0), ("2026-12-22", 9.0)],
                "BBB": [("2026-12-21", 20.0), ("2026-12-22", 21.0)]}
        AP.update(book, bars, spy)
        a, b = book["cohorts"][0]["trades"]
        self.assertEqual(a["entry_px"], 10.0)                               # the next day's close, not the signal day's
        self.assertEqual(a["reason"], "stop")
        self.assertAlmostEqual(a["ret"], 9 / 10 - 1 - 0.005, places=6)
        self.assertAlmostEqual(a["spy_ret"], 612 / 606 - 1, places=5)
        self.assertEqual(b["status"], "open")
        s = AP.summary(book)
        self.assertEqual((s["closed_trades"], s["open_trades"]), (1, 1))
        d = tempfile.mkdtemp()
        AP.save_book(book, os.path.join(d, "b.json"))
        self.assertEqual(AP.load_book(os.path.join(d, "b.json"))["cohorts"][0]["signal_day"], "2026-12-18")
        self.assertIn("ספר נייר", AP.report_md(book))

    def test_stock_that_stops_trading_is_sold_at_its_last_close(self):
        book = AP.empty_book()
        AP.add_cohort(book, "2026-12-18", [("DEAD", 0.9)], {"name": "m"})
        spy = [(f"2026-12-{d:02d}", 600.0) for d in (18, 21, 22, 23, 24, 28, 29, 30, 31)]
        AP.update(book, {"DEAD": [("2026-12-21", 10.0), ("2026-12-22", 9.8)]}, spy)
        t = book["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["reason"], t["exit_day"]), ("closed", "stopped_trading", "2026-12-22"))


    def test_losers_pick_and_five_day_exit(self):
        days = [f"2026-11-{d:02d}" for d in range(2, 31) if date(2026, 11, d).weekday() < 5] + ["2026-12-01"]
        def ser(start, step, raw_scale=1.0, vol=5e6):
            return [(d, start * (1 + step) ** k, start * (1 + step) ** k * raw_scale, vol) for k, d in enumerate(days)]
        closes = {"DROP": ser(50, -0.02), "UP": ser(50, 0.01), "CHEAP": ser(3, -0.05), "THIN": ser(50, -0.03, vol=1e3)}
        picks = AP.pick_losers(closes, "2026-12-01")
        self.assertEqual([p[0] for p in picks], ["DROP", "UP"])          # under $5 and thin names are out
        self.assertLess(picks[0][1], 0)
        book = AP.empty_losers_book()
        AP.add_cohort(book, "2026-12-01", picks)
        spy = [(f"2026-12-{d:02d}", 600.0) for d in (1, 2, 3, 4, 7, 8, 9, 10)]
        bars = {"DROP": [(f"2026-12-{d:02d}", 10.0 + 0.1 * k) for k, d in enumerate((2, 3, 4, 7, 8, 9, 10))]}
        AP.update_fixed(book, bars, spy)
        t = book["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["exit_day"], t["reason"]), ("closed", "2026-12-09", "time"))
        self.assertAlmostEqual(t["ret"], 10.5 / 10.0 - 1 - 0.002, places=6)
        self.assertIn("המפסידות", AP.report_md(book, "# ספר נייר: 20 המפסידות של השבוע", "x"))


if __name__ == "__main__":
    unittest.main()


class SplitBasisTest(unittest.TestCase):
    """Codex on collab #1, 20.12: after a split the entry stored on an earlier run was on the old price basis.
    An incremental run (one fetch per day, each split-adjusted as of that day) must give a full replay's result."""
    DAYS = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29",
            "2026-12-30", "2026-12-31", "2027-01-04"]
    RAW = [99.0, 100.0, 101.0, 101.5, 102.0, 102.5, 103.0, 103.2, 103.4, 103.6]       # the stock, unadjusted
    SPY = [600.0, 601.0, 602.0, 603.0, 604.0, 605.0, 606.0, 607.0, 608.0, 609.0]

    def series(self, upto, ratio, split_at, raw):
        """Closes up to day index `upto`, adjusted as of that day for a `ratio`:1 split on day index `split_at`."""
        out = []
        for i in range(upto + 1):
            px = raw[i] / ratio if i >= split_at else raw[i]          # what the market printed
            if upto >= split_at and i < split_at:
                px = raw[i] / ratio                                     # history adjusted once the split is known
            out.append((self.DAYS[i], px))
        return out

    def run_both(self, upd, ratio, split_at, spy_ratio=1.0):
        def build(upto):
            raw = [p if i < split_at else p for i, p in enumerate(self.RAW)]
            bars = {"AAA": self.series(upto, ratio, split_at, raw)}
            spy = self.series(upto, spy_ratio, split_at, self.SPY)
            return bars, spy
        inc = AP.empty_book()
        AP.add_cohort(inc, self.DAYS[0], [("AAA", 0.9)])
        for upto in range(1, len(self.DAYS)):
            upd(inc, *build(upto))
        full = AP.empty_book()
        AP.add_cohort(full, self.DAYS[0], [("AAA", 0.9)])
        upd(full, *build(len(self.DAYS) - 1))
        keys = ("status", "exit_day", "exit_px", "reason", "ret", "spy_ret", "ret_open", "last_px", "entry_px",
                "spy_entry")
        a, b = inc["cohorts"][0]["trades"][0], full["cohorts"][0]["trades"][0]
        return {k: a.get(k) for k in keys}, {k: b.get(k) for k in keys}, a

    def test_split_and_reverse_split_match_a_full_replay(self):
        for upd in (AP.update, AP.update_fixed):
            for ratio in (2.0, 0.1):                                   # 2-for-1, and 1-for-10 reverse split
                with self.subTest(book=upd.__name__, ratio=ratio):
                    inc, full, t = self.run_both(upd, ratio, split_at=3, spy_ratio=ratio)
                    self.assertEqual(inc, full)
                    self.assertNotIn(inc["reason"], ("stop", "trail"))  # prices only rose: no stop on any basis
                    self.assertAlmostEqual(t["rebased"], ratio)          # the factor is logged

    def test_normal_sequence_unchanged(self):
        for upd in (AP.update, AP.update_fixed):
            inc, full, t = self.run_both(upd, 1.0, split_at=3)
            self.assertEqual(inc, full)
            self.assertNotIn("rebased", t)
            self.assertEqual(inc["entry_px"], 100.0)

    def test_missing_entry_bar_waits_then_matches_a_full_replay(self):
        """Codex 20.12 on the fix branch: a fetch missing only the entry day's bar right after a 2:1 split kept the
        old entry and closed the trade at a -48.5% stop for good. Such a run now leaves the trade waiting."""
        d = self.DAYS
        spy = lambda n: [(x, 400.0) for x in d[:n]]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                book = AP.empty_book()
                AP.add_cohort(book, d[0], [("X", 0.9)])
                upd(book, {"X": [(d[1], 100.0)]}, spy(2))
                upd(book, {"X": [(d[2], 51.0), (d[3], 52.0)]}, spy(4))          # after the split, entry bar missing
                t = book["cohorts"][0]["trades"][0]
                self.assertEqual((t["status"], t["waiting"], t["entry_px"]), ("open", "entry_bar_missing", 100.0))
                upd(book, {"X": [(d[1], 50.0), (d[2], 51.0), (d[3], 52.0)]}, spy(4))
                full = AP.empty_book()
                AP.add_cohort(full, d[0], [("X", 0.9)])
                upd(full, {"X": [(d[1], 50.0), (d[2], 51.0), (d[3], 52.0)]}, spy(4))
                a, b = book["cohorts"][0]["trades"][0], full["cohorts"][0]["trades"][0]
                a.pop("rebased", None)
                self.assertEqual(a, b)
                self.assertEqual(a["status"], "open")

    def test_missing_spy_on_the_exit_day_waits_then_matches_a_full_replay(self):
        """Codex 20.12: with SPY's exit-day close missing, both books used the day before and froze a 0% benchmark."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29",
                "2026-12-30"]
        x = list(zip(days[1:], [100, 100, 100, 100, 100, 90, 91]))
        spy = list(zip(days, [400, 400, 400, 400, 400, 400, 420, 425]))
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                full = AP.empty_book()
                AP.add_cohort(full, days[0], [("X", 0.9)])
                upd(full, {"X": x}, spy)
                book = AP.empty_book()
                AP.add_cohort(book, days[0], [("X", 0.9)])
                upd(book, {"X": x}, [p for p in spy if p[0] != "2026-12-29"])
                t = book["cohorts"][0]["trades"][0]
                self.assertEqual((t["status"], t.get("waiting")), ("open", "spy_exit_missing"))
                upd(book, {"X": x}, spy)
                a, b = book["cohorts"][0]["trades"][0], full["cohorts"][0]["trades"][0]
                self.assertEqual(a, b)
                self.assertEqual((a["status"], a["exit_day"], a["spy_ret"]), ("closed", "2026-12-29", 0.05))

    def test_missing_spy_on_the_first_trading_day_waits_then_matches_a_full_replay(self):
        """Codex 20.12: with SPY's first-day close missing, the entry moved to the next day and the trade then hung
        as entry_bar_missing forever. A trade now waits, and one already fixed on the wrong day is redone."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days[1:], [100.0, 101.0, 102.0, 103.0, 104.0, 90.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            for old_entry in (False, True):
                with self.subTest(book=upd.__name__, already_open_on_the_wrong_day=old_entry):
                    ref = AP.empty_book()
                    AP.add_cohort(ref, days[0], [("X", 0.9)])
                    upd(ref, {"X": x}, spy)
                    book = AP.empty_book()
                    AP.add_cohort(book, days[0], [("X", 0.9)])
                    upd(book, {"X": x[:2]}, [p for p in spy[:3] if p[0] != "2026-12-21"])
                    t = book["cohorts"][0]["trades"][0]
                    self.assertEqual((t["status"], t["waiting"]), ("pending", "spy_entry_missing"))
                    if old_entry:                                   # a book saved by the code before this fix
                        t.update(status="open", entry_day="2026-12-22", entry_px=101.0, spy_entry=400.0)
                        t.pop("waiting")
                    upd(book, {"X": x}, spy)
                    upd(book, {"X": x}, spy)
                    a, b = book["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0]
                    a.pop("rebased", None)
                    self.assertEqual(a, b)
                    self.assertEqual((a["entry_day"], a["exit_day"]), ("2026-12-21", "2026-12-29"))

    def test_missing_stock_bar_before_the_exit_waits_then_matches_a_full_replay(self):
        """Same as Codex's harmonic case (20.12): a stock bar missing for one run must not move the exit."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29",
                "2026-12-30"]
        x = list(zip(days[1:], [100.0, 90.0, 92.0, 104.0, 104.0, 104.0, 104.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                inc = AP.empty_book()
                AP.add_cohort(inc, days[0], [("X", 0.9)])
                upd(inc, {"X": x[:1]}, spy[:2])
                upd(inc, {"X": [p for p in x if p[0] != "2026-12-22"]}, spy)       # one run with 22.12 missing
                t = inc["cohorts"][0]["trades"][0]
                self.assertEqual((t["status"], t["waiting"]), ("open", "stock_bar_missing"))
                upd(inc, {"X": x}, spy)
                a, b = inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0]
                a.pop("rebased", None)
                self.assertEqual(a, b)

    def test_a_day_missing_from_both_the_stock_and_spy_waits(self):
        """Codex 20.12: the hole check walked SPY's days, so a day missing from both series was never seen.
        It now walks the exchange calendar: the exit and the entry both wait for that day."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29",
                "2026-12-30"]
        x = list(zip(days[1:], [100.0, 90.0, 92.0, 104.0, 104.0, 104.0, 104.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            for gone in ("2026-12-22", "2026-12-21"):                    # a day inside the trade, then the entry day
                with self.subTest(book=upd.__name__, missing=gone):
                    ref = AP.empty_book()
                    AP.add_cohort(ref, days[0], [("X", 0.9)])
                    upd(ref, {"X": x}, spy)
                    inc = AP.empty_book()
                    AP.add_cohort(inc, days[0], [("X", 0.9)])
                    if gone == "2026-12-22":
                        upd(inc, {"X": x[:1]}, spy[:2])
                    upd(inc, {"X": [p for p in x if p[0] != gone]}, [p for p in spy if p[0] != gone])
                    t = inc["cohorts"][0]["trades"][0]
                    self.assertNotEqual(t["status"], "closed")
                    upd(inc, {"X": x}, spy)
                    a, b = inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0]
                    a.pop("rebased", None)
                    self.assertEqual(a, b)

    def test_a_repeated_row_does_not_move_the_exit(self):
        """Codex 20.12: a repeated (22.12, 89) row made the losers book count an extra day and exit on 28.12 at 110
        (+9.8%) instead of 29.12 at 90. Repeated rows now count once; two different closes on one day wait."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29",
                "2026-12-30"]
        x = list(zip(days[1:], [100.0, 89.0, 92.0, 100.0, 110.0, 90.0, 91.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                inc = AP.empty_book()
                AP.add_cohort(inc, days[0], [("X", 0.9)])
                upd(inc, {"X": x[:1]}, spy[:2])
                upd(inc, {"X": x[:2] + [x[1]] + x[2:]}, spy)
                upd(inc, {"X": x}, spy)
                a, b = inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0]
                a.pop("rebased", None)
                self.assertEqual(a, b)
                odd = AP.empty_book()
                AP.add_cohort(odd, days[0], [("X", 0.9)])
                upd(odd, {"X": x[:2] + [(x[1][0], 95.0)] + x[2:]}, spy)
                self.assertEqual(odd["cohorts"][0]["trades"][0].get("waiting"), "conflicting_bars")

    def test_conflicting_spy_closes_wait_and_repeated_ones_count_once(self):
        """Codex 20.12: two SPY closes on the exit day (380, 420) gave +5% or -5% by input order."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days[1:], [100.0, 100.0, 100.0, 100.0, 100.0, 90.0]))
        spy = [(d, 400.0) for d in days[:-1]] + [(days[-1], 420.0)]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                for bad in ([(days[-1], 380.0)] + spy[-1:], spy[-1:] + [(days[-1], 380.0)]):
                    inc = AP.empty_book()
                    AP.add_cohort(inc, days[0], [("X", 0.9)])
                    upd(inc, {"X": x}, spy[:-1] + bad)
                    self.assertEqual(inc["waiting"], "conflicting_spy_bars")
                    self.assertNotEqual(inc["cohorts"][0]["trades"][0]["status"], "closed")
                    upd(inc, {"X": x}, spy + spy[-1:])                  # a repeated identical close is fine
                    self.assertNotIn("waiting", inc)
                    self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_a_nan_close_counts_as_missing(self):
        """Codex 20.12: an SPY bar with a NaN close froze spy_ret=NaN; a full fetch gives +5%."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days[1:], [100.0, 100.0, 100.0, 100.0, 100.0, 90.0]))
        spy = [(d, 400.0) for d in days[:-1]] + [(days[-1], 420.0)]
        for upd in (AP.update, AP.update_fixed):
            for bad in (float("nan"), float("inf"), 0.0, None):
                with self.subTest(book=upd.__name__, close=bad):
                    ref = AP.empty_book()
                    AP.add_cohort(ref, days[0], [("X", 0.9)])
                    upd(ref, {"X": x}, spy)
                    inc = AP.empty_book()
                    AP.add_cohort(inc, days[0], [("X", 0.9)])
                    upd(inc, {"X": x[:1]}, spy[:2])
                    upd(inc, {"X": x}, spy[:-1] + [(days[-1], bad)])
                    self.assertNotEqual(inc["cohorts"][0]["trades"][0]["status"], "closed")
                    upd(inc, {"X": x[:-1] + [(days[-1], bad)]}, spy)       # the stock's exit close too
                    self.assertNotEqual(inc["cohorts"][0]["trades"][0]["status"], "closed")
                    upd(inc, {"X": x}, spy)
                    self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])
                    self.assertEqual(ref["cohorts"][0]["trades"][0]["spy_ret"], 0.05)

    def test_missing_entry_price_waits_even_with_a_later_bar(self):
        """Codex 20.12 (harmonic book): a NaN entry-day close with a later bar closed the trade as no_entry_bar."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days[1:], [100.0, 100.0, 100.0, 100.0, 100.0, 90.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                inc = AP.empty_book()
                AP.add_cohort(inc, days[0], [("X", 0.9)])
                upd(inc, {"X": [(days[1], float("nan"))] + x[1:]}, spy)
                t = inc["cohorts"][0]["trades"][0]
                self.assertEqual((t["status"], t["waiting"]), ("pending", "entry_bar_missing"))
                upd(inc, {"X": x}, spy)
                a, b = inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0]
                a.pop("rebased", None)
                self.assertEqual(a, b)

    def test_a_bar_on_an_exchange_holiday_is_ignored(self):
        """Codex's harmonic case (20.12): a 25.12 bar must not become a stop or count as a holding day."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days[1:], [100.0, 100.0, 100.0, 100.0, 100.0, 104.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                odd = AP.empty_book()
                AP.add_cohort(odd, days[0], [("X", 0.9)])
                upd(odd, {"X": x[:4] + [("2026-12-25", 80.0)] + x[4:]}, spy[:5] + [("2026-12-25", 400.0)] + spy[5:])
                self.assertEqual(odd["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_a_date_in_another_form_is_the_same_day(self):
        """Codex 20.12: "20261222" next to "2026-12-22" counted as two days in both books."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days[1:], [100.0, 100.0, 100.0, 100.0, 104.0, 104.0]))
        spy = [(d, 400.0) for d in days]
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                inc = AP.empty_book()
                AP.add_cohort(inc, days[0], [("X", 0.9)])
                upd(inc, {"X": x + [("20261222", 100.0)]}, spy + [("20261222", 400.0)])
                self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_a_timestamp_with_another_offset_is_the_same_new_york_day(self):
        """Codex 20.12: 2026-03-13T05:00:00+09:00 is 12.3 in New York, but cutting it to ten characters made it a
        new day 13.3 and froze a +9.8% exit (both clean runs: -10.2%)."""
        days = ["2026-03-04", "2026-03-05", "2026-03-06", "2026-03-09", "2026-03-10", "2026-03-11", "2026-03-12"]
        x = list(zip(days[1:], [100.0, 101.0, 102.0, 103.0, 104.0, 90.0]))
        spy = [(d, 400.0) for d in days]
        self.assertEqual(AP._ny_day("2026-03-13T05:00:00+09:00").isoformat(), "2026-03-12")
        self.assertEqual(AP._ny_day("2026-03-12T04:00:00Z").isoformat(), "2026-03-12")     # Alpaca's daily stamp
        self.assertIsNone(AP._ny_day("2026-03-12T00:00:00"))                                # no zone: unreadable
        for upd in (AP.update, AP.update_fixed):
            with self.subTest(book=upd.__name__):
                ref = AP.empty_book()
                AP.add_cohort(ref, days[0], [("X", 0.9)])
                upd(ref, {"X": x}, spy)
                inc = AP.empty_book()
                AP.add_cohort(inc, days[0], [("X", 0.9)])
                upd(inc, {"X": x[:-1] + [("2026-03-13T05:00:00+09:00", 90.0)]}, spy)
                self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_the_runner_reader_places_bars_in_new_york_and_skips_unzoned_ones(self):
        """Codex 20.12: the runner's reader cut stamps to ten characters, so 03:59Z on 9.3 (8.3 in New York) and a
        stamp with no zone both became 9.3. Read _day from the runner without importing it (it installs packages)."""
        import ast
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "scripts",
                            "ai_paper_run.py")
        tree = ast.parse(open(path).read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_day")
        ns = {"AP": AP}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), ns)
        day = ns["_day"]
        self.assertEqual(day("2026-03-06T05:00:00Z"), "2026-03-06")       # New York midnight in winter
        self.assertEqual(day("2026-03-09T04:00:00Z"), "2026-03-09")       # and in summer time
        self.assertEqual(day("2026-03-09T03:59:00Z"), "2026-03-08")
        self.assertEqual(day("2026-03-09"), "2026-03-09")
        self.assertIsNone(day("2026-03-09T00:00:00"))
