from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import csv
import json
import subprocess
import sys
import unittest

import _path  # noqa
from tradinglab import opening_watch_replay as replay
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar
from tradinglab.core.bars import Series
from tradinglab.data.providers import save_series


class WatchReplay(unittest.TestCase):
    def setUp(self):
        self.day = date(2025, 10, 1)
        self.op = cal.session(self.day)[0]
        self.previous = dict(high=101., low=96., close=99., atr14=10.)
        self.a = SimpleNamespace(feed_lag=0, window=60, history=20, min_history=5, min_rvol=1.5,
                                 min_dollars=0, max_spread_bps=20., entry_lag=1, trail_pct=2.,
                                 exit_style="trailing", slip_bps=12., min_fee=.35, per_share_fee=.0035,
                                 capital=1000., max_alloc=1., max_positions=3, min_body=.55, full_body=.75, max_breakout_wick=.2,
                                 target_atr=1., min_room_atr=.15)

    def sample(self, close, volume=3000, quote=None, opening=None):
        out = []
        for i, px in enumerate(close):
            op = (100. if i == 0 else close[i-1]) if not opening or i not in opening else opening[i]
            t = self.op + i * replay.M
            b = Bar(t, op, max(op, px)+.01, min(op, px)-.01, px, volume)
            out.append(replay.Candle(b, *(quote(i, t) if quote else (None, None, None))))
        return out

    def hist(self, daily_volume=1000):
        return [[(i+1)*daily_volume for i in range(390)] for _ in range(6)]

    def test_one_percent_watches_but_weak_volume_does_not_confirm(self):
        hits, obs = replay.signal(self.sample([101.2, 102, 103, 104], volume=1100),
                                  self.hist(), self.a, self.previous)
        self.assertIn("threshold_1m", hits)
        self.assertNotIn("watch_confirm_ohlcv", hits)
        self.assertGreater(obs["volume_or_liquidity_not_confirmed"], 0)

    def test_inside_equal_high_and_missing_yesterday_are_not_entries(self):
        for old in (dict(self.previous, high=103.), dict(self.previous, high=102.), None):
            hits, _ = replay.signal(self.sample([101.2, 102., 102., 102.]), self.hist(), self.a, old)
            self.assertIn("threshold_1m", hits)
            self.assertNotIn("watch_confirm_ohlcv", hits)

    def test_breakout_volume_quote_and_atr_are_causal(self):
        data = self.sample([101.2, 102, 103, 104, 103.6],
                           quote=lambda i,t:(102, 102.04, t + replay.M), opening={3:104.})
        hits, _ = replay.signal(data, self.hist(), self.a, self.previous)
        self.assertEqual(hits["threshold_1m"]["at"], self.op + replay.M)
        s = hits["watch_confirm_quotes"]
        self.assertEqual(s["at"], self.op + 2*replay.M)
        self.assertEqual(s["levels"]["from_prior_high_atr"], .1)
        self.assertEqual(s["levels"]["prior_high_state"], "held_above")
        r = replay.outcome(data, s, self.a, hard_floor=self.previous["high"])
        self.assertEqual(r["entry_time"], self.op + 3*replay.M)
        self.assertGreater(r["entry"], 104.)   # next executable price + costs, not 101 or signal close
        past_only = replay.signal(data[:2], self.hist(), self.a, self.previous)[0]
        self.assertEqual(past_only["watch_confirm_quotes"], s)

    def test_unknown_future_or_wide_spread_never_quote_confirms(self):
        for quote in (None, lambda i,t:(102,105,t + replay.M),
                      lambda i,t:(102,102.04,t + 2*replay.M)):
            hits, _ = replay.signal(self.sample([101.2, 102, 103], quote=quote),
                                    self.hist(), self.a, self.previous)
            self.assertIn("watch_confirm_ohlcv", hits)
            self.assertNotIn("watch_confirm_quotes", hits)

    def test_lost_breakout_at_fill_is_cancelled_not_repriced(self):
        data = self.sample([101.2, 102, 103, 100.8, 105], opening={3:101.})
        s = replay.signal(data, self.hist(), self.a, self.previous)[0]["watch_confirm_ohlcv"]
        self.assertEqual(replay.outcome(data, s, self.a, hard_floor=101.),
                         {"cancelled": "lost_prior_high_at_fill"})

    def test_closed_body_and_target_room_gate_are_ex_ante(self):
        doji = self.sample([101.2, 102, 103], opening={1:102.,2:103.})
        hits,_ = replay.signal(doji, self.hist(), self.a, self.previous)
        self.assertNotIn("watch_confirm_ohlcv", hits)
        data = self.sample([101.2, 102., 103., 108.1, 110.], opening={3:108.1})
        sig = replay.signal(data, self.hist(), self.a, self.previous)[0]["watch_confirm_ohlcv"]
        self.assertEqual(sig["planned_exit"]["target"], 109.)
        self.assertEqual(sig["planned_exit"]["target_room_at_signal"], 7.)
        self.assertEqual(replay.outcome(data, sig, self.a, hard_floor=101.),
                         {"cancelled":"insufficient_atr_room_at_fill"})

    def test_full_body_alternative_does_not_require_the_wick_rule(self):
        a = Bar(self.op, 100., 101., 100., 100.78, 1000)
        self.assertEqual(replay.closed_candle(a, 1, self.a)["qualification"], "full_body")
        b = Bar(self.op, 100.3, 101., 100., 100.9, 1000)
        self.assertEqual(replay.closed_candle(b, 1, self.a)["qualification"], "small_breakout_wick")
        doji = Bar(self.op, 100.87, 101., 100., 100.9, 1000)
        self.assertIsNone(replay.closed_candle(doji, 1, self.a))

    def test_same_bar_target_and_stop_get_conservative_stop(self):
        data = self.sample([101.2, 102., 103., 107., 108.], opening={3:104.})
        data[3] = replay.Candle(Bar(self.op+3*replay.M, 104., 110., 100., 107., 3000))
        sig = replay.signal(data, self.hist(), self.a, self.previous)[0]["watch_confirm_ohlcv"]
        r = replay.outcome(data, sig, self.a, hard_floor=101.)
        self.assertEqual(r["why"], "trailing_stop")
        self.assertEqual(r["oracle"], 110.)

    def test_atr_wilder_prior_only_and_no_missing_history_fabrication(self):
        dates = list(cal.trading_days(date(2025, 8, 1), cal.prev_trading_day(self.day)))
        daily = [dict(day=d, high=103., low=99., close=101.) for d in dates]
        self.assertEqual(replay.prior_context(daily, self.day)["atr14"], 4.)
        self.assertIsNone(replay.prior_context(daily[:-1], self.day))
        self.assertIsNone(replay.prior_context(daily[-10:], self.day)["atr14"])

    def test_preopen_gap_never_reads_at_bell_or_todays_open(self):
        t = self.op - 2*replay.M
        ok = replay.Candle(Bar(t, 102, 102, 102, 102, 1000))
        not_yet = replay.Candle(Bar(t+replay.M, 99, 500, 98, 500, 10000))
        context = replay.before_open({t:ok,t+replay.M:not_yet}, self.op, self.previous, 0)
        self.assertEqual(context["last_price"], 102)
        self.assertEqual(context["gap_atr"], .3)
        self.assertEqual(context["direction"], "above_prior_high_long_watch")
        unavailable = replay.before_open({t:ok}, self.op, self.previous, 1)
        self.assertEqual(unavailable["premarket_status"], "no_available_prints")
        self.assertNotIn("gap_pct", unavailable)

    def test_bearish_candidate_reported_no_short_fills(self):
        prev = dict(self.previous, low=100., high=105., close=102.)
        hits, d = replay.signal(self.sample([98.5, 98., 97., 96.]), self.hist(), self.a, prev)
        self.assertEqual(hits["short_monitor"]["borrow_status"], "not_verified")
        self.assertEqual(d["short_monitor_confirmed_no_borrow_no_fill"], 1)
        self.assertNotIn("watch_confirm_quotes", hits)
        self.assertNotIn("short_monitor", replay.ARMS)

    def test_conservative_basis_break_guard(self):
        self.assertTrue(replay.possible_basis_break(dict(close=100), 50))
        self.assertTrue(replay.possible_basis_break(dict(close=100), 200))
        self.assertFalse(replay.possible_basis_break(dict(close=100), 102))
        self.assertFalse(replay.possible_basis_break(None, 100))

    def test_cash_not_reused_on_same_session_but_available_after_settlement(self):
        rows = [dict(symbol="AAA", day=self.day, entry_time=self.op, entry=100., exit_time=self.op+replay.M,
                     exit=200.),
                dict(symbol="BBB", day=self.day, entry_time=self.op+2*replay.M, entry=100.,
                     exit_time=self.op+3*replay.M, exit=200.)]
        next_day = cal.next_trading_day(self.day)
        op = cal.session(next_day)[0]
        rows.append(dict(symbol="CCC", day=next_day, entry_time=op, entry=100., exit_time=op+replay.M, exit=100.))
        p = replay.constrained(rows, self.a)
        self.assertEqual(p["fills"], 2)
        self.assertEqual(p["skips"]["cash_or_size_limit"], 1)

    def test_daily_cap_counts_closed_entries_and_resets_next_day(self):
        self.a.max_alloc = .25
        rows = [dict(symbol=sym, day=self.day, entry_time=self.op+i*2*replay.M, entry=100.,
                     exit_time=self.op+(i*2+1)*replay.M, exit=100.)
                for i,sym in enumerate(("AAA", "BBB", "CCC"))]
        next_day = cal.next_trading_day(self.day)
        op = cal.session(next_day)[0]
        rows.append(dict(symbol="DDD", day=next_day, entry_time=op, entry=100., exit_time=op+replay.M, exit=100.))
        p = replay.constrained(rows, self.a)
        self.assertEqual(p["fills"], 3)
        self.assertEqual(p["sessions_with_fills"], 2)
        self.assertEqual(p["skips"]["daily_entry_limit"], 1)

    def test_cli_reports_all_names_and_both_windows(self):
        begin, end = date(2025, 8, 23), date(2025, 10, 2)
        days = list(cal.trading_days(begin, end))
        hold = days[-2]
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "fixture.csv")
            preplan = Path(tmp, "preplan.json")
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["symbol","timestamp","open","high","low","close","volume"])
                for d in days:
                    open_, cl = cal.session(d)
                    if d == hold:
                        w.writerow(["AAA",(open_-3*replay.M).isoformat(),102,102,102,102,10000])
                    for j in range(int((cl-open_)/replay.M)):
                        px = (101.2 if j == 0 else 102) if d == hold else 100
                        pre = (100 if j==0 else 101.2 if j==1 else px) if d==hold else 100
                        hi, lo = (max(pre,px)+.01,min(pre,px)-.01) if d==hold else (100.15, 94.)
                        w.writerow(["AAA",(open_+j*replay.M).isoformat(),pre,hi,lo,px,
                                    10000 if d==hold else 1000])
            run = subprocess.run([sys.executable,"-m","tradinglab","opening-watch-replay","--input",str(path),"--universe","AAA,BBB",
                                  "--begin",str(begin),"--holdout-from",str(hold),"--end",str(end),
                                  "--min-dollars","0","--preplan-date",str(hold),"--preplan-output",str(preplan)],
                                 capture_output=True, text=True, check=True)
            plan = json.loads(preplan.read_text())
            self.assertEqual(plan["symbols"][0]["direction"], "above_prior_high_long_watch")
            self.assertEqual(plan["symbols"][0]["last_price"], 102)
            self.assertNotIn("separate_opening_observation", plan["symbols"][0])
        r = json.loads(run.stdout)
        self.assertNotIn("fn", r["parameters"])
        self.assertEqual(r["periods"]["holdout_replay"]["coverage"]["absent_symbol_sessions"], 2)
        self.assertEqual(r["periods"]["holdout_replay"]["coverage"]["watchlist_sessions"], 1)
        self.assertEqual(r["periods"]["holdout_replay"]["arms"]["watch_confirm_ohlcv"]["signals_with_price"], 1)
        self.assertEqual(r["periods"]["holdout_replay"]["arms"]["watch_confirm_quotes"]["signals_with_price"], 0)
        hold_cov = r["periods"]["holdout_replay"]["coverage"]
        self.assertEqual(hold_cov["watch_confirm_ohlcv_evaluable_sessions_no_confirmation"], 1)
        self.assertEqual(hold_cov["watch_confirm_quotes_sessions_without_required_inputs"], 2)
        self.assertEqual(r["periods"]["holdout_replay"]["arms"]["watch_confirm_ohlcv"]["portfolio"]
                         ["evaluable_market_sessions_zero_fills"], 1)

    def test_existing_saved_series_preserves_time_and_never_invents_quotes(self):
        raw = self.sample([101.2, 102.], quote=lambda i,t:(102.,102.02,t+replay.M))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_series(Series("AAA", "1m", [c.bar for c in raw], "explicit-synthetic-fixture", True), tmp)
            save_series(Series("BBB", "5m", [c.bar for c in raw], "explicit-synthetic-fixture", True), tmp)
            with self.assertRaisesRegex(ValueError, "AAA=synthetic_disallowed"):
                replay.read_series_dir(folder, ["AAA", "BBB"], self.day, self.day)
            got, bad, pre, sources = replay.read_series_dir(folder, ["AAA", "BBB"], self.day, self.day,
                                                            allow_synthetic=True)
            self.assertEqual(got[("AAA", self.day)][raw[0].bar.time], replay.Candle(raw[0].bar))
            self.assertEqual(sources["AAA"]["quotes"], "not_recorded")
            self.assertEqual(sources["BBB"]["status"], "only_five_minute_cache_available")
            self.assertFalse(bad or pre)

    def test_inconsistent_cache_1m_metadata_is_not_used(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = Path(save_series(Series("AAA","1m",[self.sample([101.2])[0].bar],"fixture",True), tmp))
            meta = path.with_name(path.name+".meta.json")
            no = json.loads(meta.read_text())
            no["interval"] = "5m"
            meta.write_text(json.dumps(no))
            with self.assertRaisesRegex(ValueError, "sidecar_interval_not_one_minute"):
                replay.read_series_dir(folder, ["AAA"], self.day, self.day, allow_synthetic=True)
