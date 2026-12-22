import unittest

from tradinglab import paper_patterns as PP


def path(points, steps=12):
    """Piecewise-linear closes through the given turning points."""
    out = []
    for a, b in zip(points, points[1:]):
        for k in range(steps):
            out.append(a + (b - a) * k / steps)
    out.append(points[-1])
    return out


class HarmonicTest(unittest.TestCase):
    def test_bat_found_at_d(self):
        # X=100, A=150, B=128 (AB/XA 0.44), C=140 (BC/AB 0.55), D = 150 - 0.886*50 = 105.7
        c = [100.0] * 30 + path([100, 150, 128, 140, 104, 120])
        sig = PP.harmonic_signals(c, [True] * len(c))
        names = [s[1] for s in sig]
        self.assertIn("BAT", names)
        t, name, stop, tgt = [s for s in sig if s[1] == "BAT"][0]
        self.assertLessEqual(c[t], (150 - 0.886 * 50) * 1.01)
        self.assertAlmostEqual(stop, 100 - 0.02 * 50)
        self.assertAlmostEqual(tgt, 150)

    def test_not_liquid_no_signal(self):
        c = [100.0] * 30 + path([100, 150, 128, 140, 104, 120])
        self.assertEqual(PP.harmonic_signals(c, [False] * len(c)), [])

    def test_trade_exits(self):
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d1", 101), ("d2", 94)])[2], "stop")
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d1", 111)])[2], "target")
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d%d" % i, 101) for i in range(40)])[2], "time")
        self.assertEqual(PP.run_harmonic_trade(100, 95, 110, [("d1", 101)])[2], "open")


class Opening15Test(unittest.TestCase):
    def bars(self, highs, lows=None, vol=1000):
        out = []
        for k, h in enumerate(highs):
            lo = (lows or [h - 1] * len(highs))[k]
            out.append((k * 5, h - 0.5, h, lo, h - 0.2, vol))
        return out

    def test_break_and_close(self):
        b = self.bars([10, 10.2, 10.1, 10.5, 10.6] + [10.4] * 73, lows=[9.5, 9.6, 9.7, 10.0, 10.2] + [10.1] * 73)
        tr = PP.opening15_trade(b, normal5=100)
        self.assertEqual(tr["entry_min"], 15)
        self.assertAlmostEqual(tr["entry_px"], 10.2)
        self.assertEqual(tr["reason"], "close")

    def test_low_volume_no_trade(self):
        b = self.bars([10, 10.2, 10.1, 10.5] + [10.4] * 74)
        self.assertIsNone(PP.opening15_trade(b, normal5=1000))

    def test_stop(self):
        # the stop bar opens at 8.5 (high 9.0 - 0.5), so its low must be at or under 8.5 to be a real bar (22.12: the
        # old 8.9 low was impossible, and an open outside its own bar now drops the day)
        b = self.bars([10, 10.2, 10.1, 10.5, 9.0] + [9] * 73, lows=[9.5, 9.6, 9.7, 10.0, 8.4] + [8.4] * 73)
        tr = PP.opening15_trade(b, normal5=100)
        self.assertEqual(tr["reason"], "stop")
        self.assertLess(tr["ret"], 0)

    def test_opening15_counts_a_repeated_bar_once(self):
        """Codex 21.12 on #1: a repeated 9:35 bar lifted the opening volume from 750 to 1,000, over the 900 bar, and
        a trade was recorded. Identical repeats count once; two different bars at one minute, or a missing opening
        bar, drop the day."""
        first = [(m, 100.0, 101.0, 99.0, 100.0, 250.0) for m in (0, 5, 10)]
        rest = [(m, 100.0, 104.0, 100.0, 103.0, 250.0) for m in range(15, 390, 5)]
        self.assertIsNone(PP.opening15_trade(first + rest, normal5=100))
        dup = first[:2] + [first[1]] + first[2:] + rest
        self.assertIsNone(PP.opening15_trade(dup, normal5=100))
        clash = first[:2] + [(5, 100.0, 101.0, 99.0, 100.0, 900.0)] + first[2:] + rest
        self.assertIsNone(PP.opening15_trade(clash, normal5=10))
        self.assertIsNone(PP.opening15_trade(first[:1] + first[2:] + rest, normal5=10))     # 9:35 missing
        self.assertIsNotNone(PP.opening15_trade(first + rest, normal5=50))                  # a sound window still trades
        self.assertIsNotNone(PP.opening15_trade(dup, normal5=50))

    def test_opening15_drops_a_day_with_a_bar_missing_before_the_exit(self):
        """Codex 21.12 on #1: with the 10:00 bar (the one that hits the stop) missing, the trade ran to the close at
        +1.78% instead of the -2.28% stop. A bar missing before the exit drops the day; one missing after a stop
        doesn't change it."""
        first = [(m, 100.0, 101.0, 99.0, 100.0, 350.0) for m in (0, 5, 10)]
        rest = [(m, 100.0, 104.0, 98.0 if m == 30 else 100.0, 103.0, 250.0) for m in range(15, 390, 5)]
        full = PP.opening15_trade(first + rest, normal5=100)
        self.assertEqual((full["reason"], full["entry_px"]), ("stop", 101.0))
        self.assertAlmostEqual(full["ret"], -0.02278, places=4)
        self.assertIsNone(PP.opening15_trade(first + [b for b in rest if b[0] != 30], normal5=100))
        after = PP.opening15_trade(first + [b for b in rest if b[0] != 45], normal5=100)
        self.assertEqual((after["reason"], after["ret"]), (full["reason"], full["ret"]))
        no_stop = [(m, 100.0, 104.0, 100.0, 103.0, 250.0) for m in range(15, 390, 5)]
        self.assertIsNone(PP.opening15_trade(first + [b for b in no_stop if b[0] != 200], normal5=100))

    def test_opening15_close_exit_needs_the_sessions_last_bar(self):
        """Codex 21.12 on #1: with the 15:55 bar (where the stop hits) missing, the trade closed at 103 (+1.78%)
        instead of the -2.28% stop. A close exit needs the session's own last bar, from the calendar: 15:55 on a
        full day, 12:55 on a 13:00 early close."""
        first = [(m, 100.0, 101.0, 99.0, 100.0, 350.0) for m in (0, 5, 10)]
        rest = [(m, 100.0, 104.0, 98.0 if m == 385 else 100.0, 103.0, 250.0) for m in range(15, 390, 5)]
        full = PP.opening15_trade(first + rest, normal5=100)
        self.assertEqual(full["reason"], "stop")
        self.assertAlmostEqual(full["ret"], -0.02278, places=4)
        self.assertIsNone(PP.opening15_trade(first + rest[:-1], normal5=100))
        early = [(m, 100.0, 104.0, 100.0, 103.0, 250.0) for m in range(15, 210, 5)]
        self.assertEqual(PP.opening15_trade(first + early, normal5=100, last_min=205)["reason"], "close")
        self.assertIsNone(PP.opening15_trade(first + early[:-1], normal5=100, last_min=205))
        self.assertEqual(PP.session_last_min("2026-12-21"), 385)
        self.assertEqual(PP.session_last_min("2026-12-24"), 205)      # Christmas Eve, 13:00 close
        self.assertIsNone(PP.session_last_min("2026-12-25"))

    def test_runner_passes_the_calendars_last_bar_to_opening15(self):
        """Codex 21.12 on #1: check the runner's wiring to the calendar. The runner installs packages on import, so
        its source is read with ast: the session's last bar comes from session_last_min, bars past it are not read,
        and opening15_trade gets it."""
        import ast
        import os
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src = open(os.path.join(root, ".github/scripts/paper_patterns_run.py"), encoding="utf-8").read()
        tree = ast.parse(src)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        o15 = [c for c in calls if c.func.attr == "opening15_trade"]
        self.assertEqual(len(o15), 1)
        self.assertEqual([a.id for a in o15[0].args if isinstance(a, ast.Name)][-1], "last_min")
        lm = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "last_min" for t in n.targets)]
        self.assertTrue(lm and isinstance(lm[0].value, ast.Call) and lm[0].value.func.attr == "session_last_min")
        self.assertIn("0 <= mins <= last_min", src)

    def test_bar_minute_keeps_only_bars_on_the_5_minute_grid(self):
        """Codex 21.12 on #1: the runner cut off seconds, so a 15:55:01 bar stood in for a missing 15:55 bar and the
        close exit went through. Off-grid bars are now dropped before the minutes are counted."""
        from datetime import datetime
        ny = __import__("zoneinfo").ZoneInfo("America/New_York")
        self.assertEqual(PP.bar_minute(datetime(2026, 3, 9, 15, 55, tzinfo=ny)), 385)
        self.assertEqual(PP.bar_minute(datetime(2026, 12, 24, 12, 55, tzinfo=ny)), 205)
        self.assertIsNone(PP.bar_minute(datetime(2026, 3, 9, 15, 55, 1, tzinfo=ny)))
        self.assertIsNone(PP.bar_minute(datetime(2026, 3, 9, 15, 55, 0, 1, tzinfo=ny)))
        self.assertIsNone(PP.bar_minute(datetime(2026, 3, 9, 15, 54, tzinfo=ny)))
        import ast
        import os
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src = open(os.path.join(root, ".github/scripts/paper_patterns_run.py"), encoding="utf-8").read()
        self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "bar_minute"
                            for n in ast.walk(ast.parse(src))))
        self.assertNotIn("et.hour * 60 + et.minute - 570", src)

    def test_opening15_volume_gate_rejects_nan_and_inf(self):
        """Codex 21.12 on #1 (its test, from its local branch codex/opening-volume): a NaN or inf opening volume, or a
        NaN/inf baseline, slipped past the 9x volume test because comparisons with NaN are false. The 900 floor holds."""
        for volume, baseline, expected in [
            (250, 100, None), (400, 100, 15), (401, 100, 15),
            (float("nan"), 100, None), (float("inf"), 100, None),
            (250, float("nan"), None), (400, float("inf"), None),
        ]:
            with self.subTest(volume=volume, baseline=baseline):
                bars = [(i, 100, 101, 99, 100, volume if i == 5 else 250)
                        if i < 15 else (i, 100, 104, 100, 103, 250)
                        for i in range(0, 390, 5)]
                trade = PP.opening15_trade(bars, baseline)
                if expected is None:
                    self.assertIsNone(trade)
                else:
                    self.assertEqual(trade["entry_min"], expected)

    def test_opening15_rejects_a_negative_opening_volume(self):
        """Codex 21.12 on #1 (its test, from its local branch codex/opening-volume-sign): volumes 500, -100, 500 sum to
        900 and passed the 9x test though one bar is broken. A negative bar now drops the day; 0 and 1 still count."""
        for end in (205, 385):
            for minute in (0, 5, 10):
                for volume in (-100, -1, 0, 1):
                    with self.subTest(end=end, minute=minute, volume=volume):
                        bars = [(i, 100, 101, 99, 100, volume if i == minute else 500)
                                if i < 15 else (i, 100, 104, 100, 103, 250)
                                for i in range(0, end + 1, 5)]
                        result = PP.opening15_trade(bars, 100, end)
                        if volume < 0:
                            self.assertIsNone(result)
                        else:
                            self.assertEqual(result["entry_min"], 15)
                            self.assertEqual(result["reason"], "close")

    def test_opening15_a_bar_without_a_real_low_counts_as_missing(self):
        """Codex 21.12 on #1 (its test, from its local branch codex/qa-missing-low): a bar whose low is NaN or inf
        was counted as present, so a stop could hide in it and the day closed at a profit. Up to the exit it now
        counts as a missing bar; a broken bar after a stop exit doesn't matter."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            def trade(data):
                return PP.opening15_trade(data, 100, end)
            self.assertEqual(trade(rows)["reason"], "close")
            self.assertIsNone(trade(rows[:4] + rows[5:]))
            stop = rows.copy()
            stop[4] = (20, 102, 104, 98, 103, 500)
            self.assertEqual(trade(stop)["reason"], "stop")
            for i in (0, 1, 2, 3, 4, len(rows) - 1):
                for low in (float("nan"), float("inf"), -float("inf")):
                    with self.subTest(end=end, i=i, low=low):
                        bad = rows.copy()
                        bad[i] = (*rows[i][:3], low, *rows[i][4:])
                        self.assertIsNone(trade(bad))
            stop[5] = (25, 102, 104, float("nan"), 103, 500)
            self.assertEqual(trade(stop)["reason"], "stop")

    def test_opening15_close_exit_needs_a_real_closing_price(self):
        """Codex 21.12 on #1 (its test, from its local branch codex/qa-close-price): the last bar's close went into the
        return unchecked. None crashed, and NaN, inf, 0 or -1 made a wrong trade. Such a day now drops, like a
        missing last bar; an earlier stop exit still stands."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            self.assertEqual(PP.opening15_trade(rows, 100, end)["exit_px"], 103)
            self.assertIsNone(PP.opening15_trade(rows[:-1], 100, end))
            for price in (None, float("nan"), float("inf"), -float("inf"), 0, -1):
                bad = rows[:-1] + [(end, 102, 104, 101, price, 500)]
                with self.subTest(end=end, price=price):
                    self.assertIsNone(PP.opening15_trade(bad, 100, end))
                bad[4] = (20, 102, 104, 98, 103, 500)
                self.assertEqual(PP.opening15_trade(bad, 100, end)["reason"], "stop")

    def test_opening15_a_missing_zero_or_negative_low_counts_as_missing(self):
        """Codex 22.12 on #1 (its test, from its local branch codex/qa-null-low): a low of None crashed, and 0 or -1
        made a wrong trade (a stop at 98.901), because the stop test ran before the low was checked. Up to the exit
        such a bar now counts as missing; after a stop exit it doesn't matter."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            self.assertEqual(PP.opening15_trade(rows, 100, end)["reason"], "close")
            for low in (None, 0, -1):
                for i in (0, 1, 2, 3, 4, len(rows) - 1):
                    with self.subTest(end=end, low=low, minute=i * 5):
                        bad = rows.copy()
                        bad[i] = (*rows[i][:3], low, *rows[i][4:])
                        self.assertIsNone(PP.opening15_trade(bad, 100, end))
                stop = rows.copy()
                stop[4] = (20, 102, 104, 98, 103, 500)
                stop[5] = (25, 102, 104, low, 103, 500)
                self.assertEqual(PP.opening15_trade(stop, 100, end)["reason"], "stop")

    def test_opening15_a_missing_volume_or_baseline_drops_the_day(self):
        """Codex 22.12 on #1 (its test, from its local branch codex/qa-null-volume): a baseline or an opening-bar volume
        of None crashed instead of dropping the day. A real 0 volume still counts."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            with self.subTest(end=end, baseline=None):
                self.assertIsNone(PP.opening15_trade(rows, None, end))
            for i in range(3):
                sample = rows.copy()
                sample[i] = (*rows[i][:5], None)
                with self.subTest(end=end, minute=i * 5):
                    self.assertIsNone(PP.opening15_trade(sample, 100, end))
                sample[i] = (*rows[i][:5], 0)
                self.assertEqual(PP.opening15_trade(sample, 100, end)["reason"], "close")
                self.assertIsNone(PP.opening15_trade(sample, 112, end))

    def test_opening15_a_broken_high_up_to_the_entry_drops_the_day(self):
        """Codex 22.12 on #1 (its test, from its local branch codex/qa-high): the high sets the breakout level and its
        timing but went in unchecked. None crashed; NaN, inf, 0 or -1 moved or made the entry. Up to the entry such
        a bar now drops the day; a broken high after the entry doesn't change it."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 20 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            expected = PP.opening15_trade(rows, 100, end)
            self.assertEqual(expected["entry_min"], 20)
            for high in (None, float("nan"), float("inf"), -float("inf"), 0, -1):
                for i in range(6):
                    with self.subTest(end=end, minute=i * 5, high=high):
                        bad = rows.copy()
                        bad[i] = (*rows[i][:2], high, *rows[i][3:])
                        self.assertEqual(PP.opening15_trade(bad, 100, end), expected if i == 5 else None)

    def test_opening15_entry_and_stop_need_a_real_open(self):
        """Codex 22.12 on #1 (its test, from its local branch codex/qa-fill-open): the open of the entry bar and of the
        stop bar went into the fill price unchecked. None crashed; NaN, inf, 0 or -1 made a fill with no known open
        (a stop at 98.901). Such a day now drops; a broken open after the exit doesn't change the trade."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            rows[4] = (20, 98, 100, 97, 99, 500)
            expected = PP.opening15_trade(rows, 100, end)
            self.assertEqual(expected["entry_px"], 102)
            self.assertAlmostEqual(expected["exit_px"], 98 * .999)
            for price in (None, float("nan"), float("inf"), -float("inf"), 0, -1):
                for i in (3, 4, 5):
                    with self.subTest(end=end, minute=i * 5, price=price):
                        bad = rows.copy()
                        bad[i] = (rows[i][0], price, *rows[i][2:])
                        self.assertEqual(PP.opening15_trade(bad, 100, end), expected if i == 5 else None)

    def test_opening15_close_exit_needs_a_close_inside_its_bar(self):
        """Codex 22.12 on #1 (its test, from its local branch codex/qa-close-range): a closing price outside the last
        bar's own low-high range (another price scale, e.g. 51.5 against a low of 101) was taken as the exit. Such a
        day now drops; a close on the bar's low or high still counts, and an earlier stop exit stands."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            for price in (51.5, 100.99, 104.01, 206, 101, 104):
                rows[-1] = (end, 102, 104, 101, price, 500)
                with self.subTest(end=end, price=price):
                    result = PP.opening15_trade(rows, 100, end)
                    if price in (101, 104):
                        self.assertEqual(result["exit_px"], price)
                    else:
                        self.assertIsNone(result)
                stop = rows.copy()
                stop[4] = (20, 102, 104, 98, 103, 500)
                self.assertEqual(PP.opening15_trade(stop, 100, end)["reason"], "stop")

    def test_opening15_fill_open_must_sit_inside_its_bar(self):
        """Codex 22.12 on #1 (its test, from its local branch codex/qa-open-range): a positive open outside its own
        bar's low-high range (another price scale, e.g. an entry at 204 when the high is 104) was used as the fill.
        Such a day now drops; an open on the bar's low or high still counts."""
        for end in (205, 385):
            rows = [(m, 100, 101, 99, 100, 500) if m < 15 else
                    (m, 102, 104, 101, 103, 500) for m in range(0, end + 1, 5)]
            rows[4] = (20, 98, 100, 97, 99, 500)
            for i in (3, 4):
                m, op, hi, lo, close, vol = rows[i]
                for px in (op / 2, op * 2, lo - .01, hi + .01, lo, hi):
                    with self.subTest(end=end, minute=m, price=px):
                        data = rows.copy()
                        data[i] = (m, px, hi, lo, close, vol)
                        result = PP.opening15_trade(data, 100, end)
                        if px not in (lo, hi):
                            self.assertIsNone(result)
                        elif i == 3:
                            self.assertEqual(result["entry_px"], px)
                        else:
                            self.assertAlmostEqual(result["exit_px"], min(99, px) * .999)

    def test_gap_candidates(self):
        rows = [("2026-12-%02d" % (i + 1), 10.0, 10.0, 3e6) for i in range(25)]
        rows.append(("2026-12-26", 10.6, 10.8, 3e6))
        got = PP.gap_candidates({"AAA": rows, "BBB": [(d, 10, 10, 1e3) for d, _, _, _ in rows]}, "2026-12-26")
        self.assertEqual([g[0] for g in got], ["AAA"])
        self.assertAlmostEqual(got[0][1], 0.06)

    def test_gap_candidates_count_a_repeated_day_once(self):
        """Codex 20.12 on #1: with 20 calm days the median turnover is $10M (below the $20M floor), but one repeated
        row of a busy day pushed a calm day out of the window, the median rose to $25M and the stock passed."""
        import datetime as _dt
        days = [d for d in (_dt.date(2026, 3, 1) + _dt.timedelta(n) for n in range(30)) if d.weekday() < 5]
        rows = [(d.isoformat(), 100.0, 100.0, 1e5 if d <= _dt.date(2026, 3, 17) else 4e5) for d in days]
        rows.append(("2026-03-31", 105.0, 105.0, 1e5))
        self.assertEqual(PP.gap_candidates({"TEST": rows}, "2026-03-31"), [])
        dup = rows[:-1] + [rows[-2], rows[-1]]
        self.assertEqual(PP.gap_candidates({"TEST": dup}, "2026-03-31"), [])
        clash = rows[:-1] + [("2026-03-30", 100.0, 100.0, 9e5), rows[-1]]   # two different bars on one day
        self.assertEqual(PP.gap_candidates({"TEST": clash}, "2026-03-31"), [])

    def test_gap_candidates_ignore_a_clash_after_the_day(self):
        """Codex 21.12 on #1: two different rows on a later day (1.4) dropped the 31.3 candidate, so data that
        arrived after the decision changed it. Only rows up to the day are checked."""
        import datetime as _dt
        days = [d for d in (_dt.date(2026, 3, 1) + _dt.timedelta(n) for n in range(30)) if d.weekday() < 5]
        rows = [(d.isoformat(), 100.0, 100.0, 4e5) for d in days] + [("2026-03-31", 105.0, 105.0, 1e5)]
        later = rows + [("2026-04-01", 105.0, 105.0, 4e5), ("2026-04-01", 105.0, 106.0, 4e5)]
        for r in (rows, rows + later[-1:], later):
            got = PP.gap_candidates({"TEST": r}, "2026-03-31")
            self.assertEqual([g[0] for g in got], ["TEST"])
            self.assertAlmostEqual(got[0][1], 0.05)
            self.assertAlmostEqual(got[0][2], 4e5 / 78)

    def test_gap_candidates_compare_only_the_open_on_the_day(self):
        """Codex 21.12 on #1: a second 31.3 row with the same open and another close or volume dropped the pick,
        though only the open is known at the decision. Two different opens still drop it."""
        import datetime as _dt
        days = [d for d in (_dt.date(2026, 3, 1) + _dt.timedelta(n) for n in range(30)) if d.weekday() < 5]
        rows = [(d.isoformat(), 100.0, 100.0, 4e5) for d in days] + [("2026-03-31", 105.0, 105.0, 1e5)]
        for extra in (("2026-03-31", 105.0, 106.0, 1e5), ("2026-03-31", 105.0, 105.0, 100001.0)):
            got = PP.gap_candidates({"TEST": rows + [extra]}, "2026-03-31")
            self.assertEqual([g[0] for g in got], ["TEST"])
            self.assertAlmostEqual(got[0][1], 0.05)
            self.assertAlmostEqual(got[0][2], 4e5 / 78)
        self.assertEqual(PP.gap_candidates({"TEST": rows + [("2026-03-31", 104.0, 105.0, 1e5)]}, "2026-03-31"), [])


if __name__ == "__main__":
    unittest.main()


class HarmonicBookTest(unittest.TestCase):
    """Codex 20.12 on collab #1: incremental harmonic updates must match a full replay after a split, and wait
    (not close) while the entry bar or SPY's exit-day close is missing."""
    D = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]

    def book(self):
        b = PP.empty_book("harmonic")
        b["cohorts"].append({"signal_day": self.D[0], "trades": [dict(symbol="X", pattern="bat", status="pending",
                                                                       signal_px=100.0, stop_ratio=0.9, target_ratio=1.1)]})
        return b

    def spy(self, n, skip=None):
        return [(d, 400.0 + i) for i, d in enumerate(self.D[:n]) if d != skip]

    def test_split_after_entry_matches_a_full_replay(self):
        inc = self.book()
        PP.harmonic_update(inc, {"X": [(self.D[0], 100.0), (self.D[1], 100.0)]}, self.spy(2))
        self.assertEqual(inc["cohorts"][0]["trades"][0]["entry_px"], 100.0)
        after = {"X": [(self.D[0], 50.0), (self.D[1], 50.0), (self.D[2], 56.0)]}   # 2:1 split, history adjusted
        PP.harmonic_update(inc, after, self.spy(3))
        full = self.book()
        PP.harmonic_update(full, after, self.spy(3))
        a, b = inc["cohorts"][0]["trades"][0], full["cohorts"][0]["trades"][0]
        self.assertEqual(a.pop("rebased"), 2.0)
        self.assertEqual(a, b)
        self.assertEqual((a["reason"], a["ret"]), ("target", 0.118))

    def test_missing_entry_bar_or_spy_exit_waits(self):
        full_x = {"X": [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 112.0)]}
        ref = self.book()
        PP.harmonic_update(ref, full_x, self.spy(3))
        inc = self.book()
        PP.harmonic_update(inc, {"X": full_x["X"][:2]}, self.spy(2))
        PP.harmonic_update(inc, {"X": [full_x["X"][0], full_x["X"][2]]}, self.spy(3))     # entry bar missing
        self.assertEqual(inc["cohorts"][0]["trades"][0]["waiting"], "entry_bar_missing")
        PP.harmonic_update(inc, full_x, self.spy(3, skip=self.D[2]))                       # SPY exit close missing
        t = inc["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["waiting"]), ("open", "spy_exit_missing"))
        PP.harmonic_update(inc, full_x, self.spy(3))
        self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])
        self.assertAlmostEqual(ref["cohorts"][0]["trades"][0]["spy_ret"], 1 / 401, places=5)

    def test_missing_spy_on_the_entry_day_waits(self):
        x = {"X": [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 112.0)]}
        ref = self.book()
        PP.harmonic_update(ref, x, self.spy(3))
        inc = self.book()
        PP.harmonic_update(inc, {"X": x["X"][:2]}, [p for p in self.spy(3) if p[0] != self.D[1]])
        t = inc["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["waiting"]), ("pending", "spy_entry_missing"))
        PP.harmonic_update(inc, x, self.spy(3))
        self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_missing_stock_bar_before_the_exit_waits(self):
        """Codex 20.12: with X's 22.12 bar missing for one run, the stop at 89 was skipped and a +11.8% target
        exit was frozen. The exit now waits for the bar; a full fetch gives the stop like a full replay."""
        x = [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 89.0), (self.D[3], 112.0)]
        ref = self.book()
        PP.harmonic_update(ref, {"X": x}, self.spy(4))
        inc = self.book()
        PP.harmonic_update(inc, {"X": x[:2]}, self.spy(2))
        PP.harmonic_update(inc, {"X": [x[0], x[1], x[3]]}, self.spy(4))
        t = inc["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["waiting"]), ("open", "stock_bar_missing"))
        PP.harmonic_update(inc, {"X": x}, self.spy(4))
        a, b = inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0]
        self.assertEqual(a, b)
        self.assertEqual((a["reason"], a["exit_day"], a["ret"]), ("stop", self.D[2], -0.112))

    def test_a_day_missing_from_both_the_stock_and_spy_waits(self):
        """Codex 20.12: a day missing from both X and SPY in one run froze a +11.8% target instead of the stop."""
        x = [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 89.0), (self.D[3], 112.0)]
        for gone in (self.D[2], self.D[1]):                             # a day inside the trade, then the entry day
            with self.subTest(missing=gone):
                ref = self.book()
                PP.harmonic_update(ref, {"X": x}, self.spy(4))
                inc = self.book()
                if gone == self.D[2]:
                    PP.harmonic_update(inc, {"X": x[:2]}, self.spy(2))
                PP.harmonic_update(inc, {"X": [p for p in x if p[0] != gone]}, self.spy(4, skip=gone))
                self.assertNotEqual(inc["cohorts"][0]["trades"][0]["status"], "closed")
                PP.harmonic_update(inc, {"X": x}, self.spy(4))
                self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_a_repeated_row_counts_once_and_conflicting_rows_wait(self):
        x = [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 89.0), (self.D[3], 112.0)]
        ref = self.book()
        PP.harmonic_update(ref, {"X": x}, self.spy(4))
        inc = self.book()
        PP.harmonic_update(inc, {"X": x[:3] + [x[2]] + x[3:]}, self.spy(4))
        self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])
        odd = self.book()
        PP.harmonic_update(odd, {"X": x[:3] + [(self.D[2], 95.0)] + x[3:]}, self.spy(4))
        self.assertEqual(odd["cohorts"][0]["trades"][0]["waiting"], "conflicting_bars")

    def test_conflicting_spy_closes_wait(self):
        x = [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 112.0)]
        ref = self.book()
        PP.harmonic_update(ref, {"X": x}, self.spy(3))
        for bad in ([(self.D[2], 380.0), (self.D[2], 420.0)], [(self.D[2], 420.0), (self.D[2], 380.0)]):
            inc = self.book()
            PP.harmonic_update(inc, {"X": x}, self.spy(2) + bad)
            self.assertEqual(inc["waiting"], "conflicting_spy_bars")
            PP.harmonic_update(inc, {"X": x}, self.spy(3) + self.spy(3)[-1:])
            self.assertNotIn("waiting", inc)
            self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_a_nan_close_counts_as_missing(self):
        x = [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 112.0)]
        ref = self.book()
        PP.harmonic_update(ref, {"X": x}, self.spy(3))
        for bad in (float("nan"), 0.0, None):
            with self.subTest(close=bad):
                inc = self.book()
                PP.harmonic_update(inc, {"X": x}, self.spy(2) + [(self.D[2], bad)])
                self.assertNotEqual(inc["cohorts"][0]["trades"][0]["status"], "closed")
                PP.harmonic_update(inc, {"X": x[:2] + [(self.D[2], bad)]}, self.spy(3))
                self.assertNotEqual(inc["cohorts"][0]["trades"][0]["status"], "closed")
                PP.harmonic_update(inc, {"X": x}, self.spy(3))
                self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_missing_entry_price_waits_even_with_a_later_bar(self):
        """Codex 20.12: X=[100, NaN, 112] closed the trade as no_entry_bar for good; X=[100, 100, 112] later gives
        entry on day 2 and the target on day 3 (+11.8%). Both arrival orders now end the same."""
        good = [(self.D[0], 100.0), (self.D[1], 100.0), (self.D[2], 112.0)]
        spy = [(self.D[0], 400.0), (self.D[1], 400.0), (self.D[2], 420.0)]
        ref = self.book()
        PP.harmonic_update(ref, {"X": good}, spy)
        inc = self.book()
        PP.harmonic_update(inc, {"X": [good[0], (self.D[1], float("nan")), good[2]]}, spy)
        t = inc["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["waiting"]), ("pending", "entry_bar_missing"))
        PP.harmonic_update(inc, {"X": good}, spy)
        a = inc["cohorts"][0]["trades"][0]
        self.assertEqual(a, ref["cohorts"][0]["trades"][0])
        self.assertEqual((a["reason"], a["ret"], a["spy_ret"]), ("target", 0.118, 0.05))

    def test_an_entry_bar_that_never_comes_closes_after_ten_trading_days(self):
        days = [d.isoformat() for d in PP._cal.trading_days(PP.date(2026, 12, 21), PP.date(2027, 1, 8))]
        b = self.book()
        PP.harmonic_update(b, {"X": [(days[0], 100.0)] + [(d, 100.0) for d in days[2:]]}, [(d, 400.0) for d in days])
        self.assertEqual(b["cohorts"][0]["trades"][0]["reason"], "no_entry_bar")

    def test_a_missing_signal_day_bar_waits_for_an_open_trade(self):
        """Codex 20.12: with only the signal-day bar missing in one fetch, an open trade closed as no_bars for good;
        a full replay gives the target on 29.12 (+11.8%)."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days, [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 112.0]))
        spy = [(d, 400.0) for d in days]

        def book():
            b = PP.empty_book("harmonic")
            b["cohorts"].append({"signal_day": days[0], "trades": [dict(symbol="X", pattern="bat", status="pending",
                                                                    signal_px=100.0, stop_ratio=0.9, target_ratio=1.1)]})
            return b
        ref = book()
        PP.harmonic_update(ref, {"X": x}, spy)
        inc = book()
        PP.harmonic_update(inc, {"X": x[:2]}, spy[:2])
        PP.harmonic_update(inc, {"X": x[1:]}, spy)
        t = inc["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["waiting"]), ("open", "signal_bar_missing"))
        PP.harmonic_update(inc, {"X": x}, spy)
        a = inc["cohorts"][0]["trades"][0]
        self.assertEqual(a, ref["cohorts"][0]["trades"][0])
        self.assertEqual((a["reason"], a["ret"]), ("target", 0.118))

    def test_an_old_open_trade_losing_its_signal_bar_once_still_matches(self):
        """Codex 20.12: the 10-day limit was counted from the signal, so an open trade from 18.12 that lost the
        signal-day bar for one run on 6.1 closed as no_signal_bar. It is now counted from the first missing run."""
        days = [d.isoformat() for d in PP._cal.trading_days(PP.date(2026, 12, 18), PP.date(2027, 1, 6))]
        x = [(d, 100.0) for d in days[:-1]] + [(days[-1], 112.0)]
        spy = [(d, 400.0) for d in days]

        def book():
            b = PP.empty_book("harmonic")
            b["cohorts"].append({"signal_day": days[0], "trades": [dict(symbol="X", pattern="bat", status="pending",
                                                                    signal_px=100.0, stop_ratio=0.9, target_ratio=1.1)]})
            return b
        ref = book()
        PP.harmonic_update(ref, {"X": x}, spy)
        inc = book()
        PP.harmonic_update(inc, {"X": x[:-1]}, spy[:-1])
        self.assertEqual(inc["cohorts"][0]["trades"][0]["status"], "open")
        PP.harmonic_update(inc, {"X": x[1:]}, spy)
        self.assertEqual(inc["cohorts"][0]["trades"][0]["waiting"], "signal_bar_missing")
        PP.harmonic_update(inc, {"X": x}, spy)
        a = inc["cohorts"][0]["trades"][0]
        self.assertEqual(a, ref["cohorts"][0]["trades"][0])
        self.assertEqual((a["reason"], a["ret"]), ("target", 0.118))

    def test_spy_entry_missing_after_a_basis_change_waits(self):
        """Codex 20.12: SPY on a new 2:1 basis with its entry day missing kept the old entry (400) and froze
        spy_ret -47.5%; a full fetch gives +5%."""
        days = ["2026-12-18", "2026-12-21", "2026-12-22"]
        x = list(zip(days, [100.0, 100.0, 112.0]))

        def book():
            b = PP.empty_book("harmonic")
            b["cohorts"].append({"signal_day": days[0], "trades": [dict(symbol="X", pattern="bat", status="pending",
                                                                    signal_px=100.0, stop_ratio=0.9, target_ratio=1.1)]})
            return b
        ref = book()
        PP.harmonic_update(ref, {"X": x}, list(zip(days, [200.0, 200.0, 210.0])))
        inc = book()
        PP.harmonic_update(inc, {"X": x[:2]}, list(zip(days[:2], [400.0, 400.0])))
        PP.harmonic_update(inc, {"X": x}, [(days[0], 200.0), (days[2], 210.0)])
        t = inc["cohorts"][0]["trades"][0]
        self.assertEqual((t["status"], t["waiting"]), ("open", "spy_entry_missing"))
        PP.harmonic_update(inc, {"X": x}, list(zip(days, [200.0, 200.0, 210.0])))
        a = inc["cohorts"][0]["trades"][0]
        a.pop("rebased", None)
        self.assertEqual(a, ref["cohorts"][0]["trades"][0])
        self.assertEqual((a["ret"], a["spy_ret"]), (0.118, 0.05))

    def test_a_bar_on_an_exchange_holiday_is_ignored(self):
        """Codex 20.12: an extra 25.12 bar in both series (X=89) gave a stop on Christmas (-11.2%); the real
        trading days give the target on 28.12 (+11.8%)."""
        days = ["2026-12-23", "2026-12-24", "2026-12-28"]
        x = list(zip(days, [100.0, 100.0, 112.0]))
        spy = list(zip(days, [400.0, 400.0, 420.0]))

        def book():
            b = PP.empty_book("harmonic")
            b["cohorts"].append({"signal_day": days[0], "trades": [dict(symbol="X", pattern="bat", status="pending",
                                                                    signal_px=100.0, stop_ratio=0.9, target_ratio=1.1)]})
            return b
        ref = book()
        PP.harmonic_update(ref, {"X": x}, spy)
        odd = book()
        PP.harmonic_update(odd, {"X": x[:2] + [("2026-12-25", 89.0)] + x[2:]}, spy[:2] + [("2026-12-25", 400.0)] + spy[2:])
        a = odd["cohorts"][0]["trades"][0]
        self.assertEqual(a, ref["cohorts"][0]["trades"][0])
        self.assertEqual((a["reason"], a["exit_day"]), ("target", "2026-12-28"))

    def test_a_date_in_another_form_is_the_same_day(self):
        """Codex 20.12: a "20261224" row next to "2026-12-24" was a second day that sorted first and froze a stop
        on the entry day (-11.2%). Dates are now read into one form, so it is the same day (and conflicts)."""
        days = ["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
        x = list(zip(days, [100.0, 100.0, 100.0, 112.0]))
        spy = [(d, 400.0) for d in days]

        def book():
            b = PP.empty_book("harmonic")
            b["cohorts"].append({"signal_day": days[0], "trades": [dict(symbol="X", pattern="bat", status="pending",
                                                                    signal_px=100.0, stop_ratio=0.9, target_ratio=1.1)]})
            return b
        ref = book()
        PP.harmonic_update(ref, {"X": x}, spy)
        inc = book()
        PP.harmonic_update(inc, {"X": x[:2]}, spy[:2])
        PP.harmonic_update(inc, {"X": x[:3] + [("20261224", 89.0)]}, spy[:3] + [("20261224", 400.0)])
        self.assertEqual(inc["cohorts"][0]["trades"][0]["waiting"], "conflicting_bars")
        PP.harmonic_update(inc, {"X": x + [("20261224", 100.0)]}, spy + [("20261224", 400.0)])   # same day, same price
        self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])

    def test_a_timestamp_with_another_offset_is_the_same_new_york_day(self):
        x = [(self.D[0], 100.0), (self.D[1], 100.0), ("2026-12-24T07:00:00+09:00", 89.0), (self.D[3], 112.0)]
        ref = self.book()
        PP.harmonic_update(ref, {"X": [x[0], x[1], (self.D[2], 89.0), x[3]]}, self.spy(4))
        inc = self.book()
        PP.harmonic_update(inc, {"X": x}, self.spy(4))                 # 07:00 Tokyo on 24.12 is 23.12 in New York
        self.assertEqual(inc["cohorts"][0]["trades"][0], ref["cohorts"][0]["trades"][0])


class RunnerReadersTest(unittest.TestCase):
    """Codex 20.12 on #1 (QA 29-34, track B): both runner readers, the shared one (ai_paper_run.bars, which the
    harmonic trades use) and the local one (paper_patterns_run.ohlc), must place each Alpaca stamp on its New York
    day across both clock changes and skip a stamp with no zone. The runners install packages when imported, so the
    reader functions are read out of the files with ast and run on a fake Alpaca client."""

    CASES = [("2026-11-02", "2026-11-02"), ("2026-11-02T00:00:00", None),
             ("2026-11-02T04:59:00Z", "2026-11-01"), ("2026-11-02T05:00:00Z", "2026-11-02"),
             ("2026-03-09T03:59:00Z", "2026-03-08"), ("2026-03-09T04:00:00Z", "2026-03-09")]

    @staticmethod
    def _load(path, names):
        import ast
        import os
        from datetime import date, datetime, timedelta, timezone
        from tradinglab import ai_paper as AP
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tree = ast.parse(open(os.path.join(root, path), encoding="utf-8").read())
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        ns = dict(AP=AP, PP=PP, date=date, datetime=datetime, timedelta=timedelta, timezone=timezone)
        exec(compile(ast.Module(fns, []), path, "exec"), ns)
        return ns

    class _Fake:
        def __init__(self, t):
            self.t = t

        def _call(self, p):
            return {"bars": {"X": [dict(t=self.t, o=99.0, c=100.0, v=10.0)]}}

    def test_both_readers_place_each_stamp_on_its_new_york_day(self):
        shared = self._load(".github/scripts/ai_paper_run.py", {"_day", "bars"})["bars"]
        local = self._load(".github/scripts/paper_patterns_run.py", {"ohlc"})["ohlc"]
        for t, want in self.CASES:
            with self.subTest(stamp=t):
                got_s = shared(self._Fake(t), ["X"], "2026-01-01", "2026-12-31", "split").get("X", [])
                got_l = local(self._Fake(t), ["X"], "2026-01-01", "2026-12-31").get("X", [])
                self.assertEqual(got_s, [(want, 100.0, 10.0)] if want else [])
                self.assertEqual(got_l, [(want, 99.0, 100.0, 10.0)] if want else [])
