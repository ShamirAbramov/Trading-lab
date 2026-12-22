"""Regression and prefix-invariance tests for the offline [DOT] engine."""
from __future__ import annotations

from datetime import date
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from tradinglab.core import calendar
from tradinglab.candlestick_engine.features import compute_features
from tradinglab.candlestick_engine.patterns import PatternDetector, PATTERN_NAMES
from tradinglab.candlestick_engine.confluence import (evaluate_confluence,
    CONFIRMED_RESEARCH, WATCH_ONLY, NO_SIGNAL, signal_identity)


def frame(idx, seed=42):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, .1, len(idx)))
    op = close + rng.normal(0, .05, len(idx))
    return pd.DataFrame({"open": op, "high": np.maximum(op, close) + .12,
                         "low": np.minimum(op, close) - .12, "close": close,
                         "volume": rng.integers(100, 200, len(idx)).astype(float)}, index=idx)


def crypto(n=350, start="2025-01-01", freq="5min"):
    return frame(pd.date_range(start, periods=n, freq=freq, tz="UTC"))


def equity(start=date(2025, 10, 1), end=date(2025, 11, 28), freq="15min"):
    pieces = []
    delta = pd.Timedelta(freq)
    for d in calendar.trading_days(start, end):
        op, close = calendar.session(d)
        op, close = pd.Timestamp(op).tz_convert("UTC"), pd.Timestamp(close).tz_convert("UTC")
        n = int((close - op) // delta)
        pieces.append(pd.date_range(op, periods=n, freq=freq))
    full = pieces[0].append(pieces[1:])
    return frame(full)


def features(f, asset="CRYPTO", tf="5m"):
    return compute_features(f, asset, tf, f.index[-1] + pd.Timedelta(tf))


class InputGuards(unittest.TestCase):
    def test_invalid_closed_data_rejected(self):
        x = crypto(110)
        now = x.index[-1] + pd.Timedelta("5min")
        for bad in (x.iloc[::-1], pd.concat([x.iloc[:1], x]),
                    x.tz_localize(None), x.assign(volume=-1), x.assign(high=0.0),
                    x.assign(close=np.nan), x.assign(open=True), x.assign(volume=np.inf),
                    x.rename(columns={"close":"Close"}), x.iloc[0:0]):
            with self.subTest(body=bad.shape):
                with self.assertRaises(ValueError):
                    compute_features(bad, "CRYPTO", "5m", now)
        with self.assertRaisesRegex(ValueError, "not closed"):
            compute_features(x, "CRYPTO", "5m", now - pd.Timedelta("1s"))
        with self.assertRaises(ValueError):
            compute_features(x, "CRYPTO", "5m", now.tz_localize(None))
        with self.assertRaises(ValueError):
            compute_features(x, "CRYPTO", "3m", now)
        self.assertEqual(len(compute_features(x, "CRYPTO", "5Min", now)), len(x))

    def test_conflicting_input_provenance_rejected(self):
        x = crypto(100)
        x.attrs["asset_class"] = "EQUITY"
        with self.assertRaisesRegex(ValueError, "provenance"):
            features(x)
        x.attrs = {"timeframe": "1m"}
        with self.assertRaisesRegex(ValueError, "provenance"):
            features(x)
        x.attrs = {"asset_class": "CRYPTO", "timeframe":"5Min", "symbol":"BTC/USD"}
        f = features(x)
        with self.assertRaisesRegex(ValueError,"symbol provenance"):
            evaluate_confluence(f,"CRYPTO","ETH/USD","5m")

    def test_clock_alignment_and_partial_hours_rejected(self):
        x = crypto(2)
        with self.assertRaises(ValueError):
            features(x.shift(1, freq="1min"))
        # The data client drops incomplete terminal hourly buckets: 15:30 ET
        # to 16:00 on a regular session, 12:30 to 13:00 on half-days.
        for start in ("2025-11-26 20:30", "2025-11-28 17:30", "2025-11-27 14:30"):
            row = frame(pd.date_range(start, periods=1, freq="1h", tz="UTC"))
            with self.assertRaises(ValueError):
                features(row, "EQUITY", "1h")
        valid = equity(date(2025,11,26), date(2025,12,1), "1h")
        f = features(valid, "EQUITY", "1h")
        self.assertEqual(f["segment"].nunique(), 1)
        self.assertEqual(f.iloc[-1]["closed_history"], len(valid))

    def test_missing_expected_bar_resets_windows(self):
        x = crypto(350).drop(crypto(350).index[200])
        f = features(x)
        later = f.index[200]
        self.assertEqual(f.loc[later, "closed_history"], 1)
        self.assertFalse(f.loc[later, "warmup_ready"])
        self.assertTrue(np.isnan(f.loc[later, "atr_14"]))
        self.assertTrue(np.isnan(f.loc[later, "swing_low"]))
        self.assertTrue(np.isnan(f.loc[later, "rvol"]))
        self.assertTrue(np.isnan(f.loc[later, "session_vwap"]))
        self.assertEqual(f["segment"].nunique(), 2)

    def test_equity_missing_session_resets_continuity_and_rvol(self):
        x = equity(date(2025, 10, 1), date(2025, 12, 1), "15min")
        missing = date(2025, 10, 29)
        labels = x.index.tz_convert("America/New_York").date
        y = x.loc[labels != missing]
        f = features(y, "EQUITY", "15m")
        first_later = f[f["session"] > missing].iloc[0]
        self.assertEqual(first_later["closed_history"], 1)
        self.assertTrue(np.isnan(first_later["rvol"]))
        self.assertTrue(np.isnan(first_later["atr_14"]))


class CausalIndicators(unittest.TestCase):
    def test_wilder_seed_and_first_prior_baseline(self):
        x = crypto(105)
        x.loc[:, ["open","high","low","close"]] = [100., 101., 99., 100.]
        x["volume"] = 10.
        x.iloc[14, x.columns.get_loc("high")] = 103.
        f = features(x)
        self.assertTrue(f["atr_14"].iloc[:14].isna().all())
        self.assertAlmostEqual(f["atr_14"].iloc[14], 2.)
        self.assertAlmostEqual(f["atr_14"].iloc[15], (2 * 13 + 4) / 14)
        self.assertAlmostEqual(f["rvol"].iloc[20], 1.)
        self.assertTrue(f["rvol"].iloc[:20].isna().all())
        self.assertEqual(f["swing_high"].iloc[50], 103.)
        # First ADX appears after initial movement (row 1) + 14 movement
        # and 14 DX observations. Confirm finite, bounded and no early value.
        self.assertTrue(f["adx_14"].iloc[:27].isna().all())
        self.assertTrue(0 <= f["adx_14"].iloc[27] <= 100)
        self.assertFalse(f["warmup_ready"].iloc[98])
        self.assertTrue(f["warmup_ready"].iloc[99])

    def test_prior_references_do_not_use_candidate(self):
        x = crypto(130)
        f = features(x)
        y = x.copy()
        last = y.index[-1]
        y.loc[last, ["open", "high", "low", "close", "volume"]] = [999., 1001., 998., 1000., 50000.]
        g = features(y)
        for key in ("atr_14", "ema_20", "bollinger_lower", "bollinger_upper",
                    "swing_high", "swing_low", "session_vwap", "adx_prev"):
            self.assertAlmostEqual(f.loc[last, key], g.loc[last, key], msg=key)
        self.assertGreater(g.loc[last, "rvol"], 100.)
        self.assertNotEqual(f.loc[last, "adx_14"], g.loc[last, "adx_14"])

    def test_normalized_geometry_invariant_under_price_and_volume_scale(self):
        x = crypto(120)
        a = features(x)
        y = x * 10
        b = features(y)
        for k in ("body_ratio","range_atr","body_atr","upper_wick_atr","lower_wick_atr","rvol","adx_14"):
            np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10,equal_nan=True)
        assert_frame_equal(PatternDetector("CRYPTO").detect(a), PatternDetector("CRYPTO").detect(b))

    def test_prefix_invariance_includes_patterns_and_decisions(self):
        for x, asset, tf, symbol, cutoff in (
            (crypto(350), "CRYPTO", "5m", "BTC/USD", 235),
            (equity(), "EQUITY", "15min", "AAPL", 750)
        ):
            whole = features(x, asset, tf)
            prefix = features(x.iloc[:cutoff], asset, tf)
            assert_frame_equal(prefix, whole.iloc[:cutoff])
            a = evaluate_confluence(prefix, asset, symbol, tf)
            b = evaluate_confluence(whole, asset, symbol, tf)
            assert_frame_equal(a, b.iloc[:cutoff])
            self.assertFalse(a["trading_enabled"].any())
            self.assertFalse(a["is_simulated_fill"].any())

    def test_equity_rvol_uses_exact_same_clock_prior_sessions_across_dst(self):
        x = equity()
        sessions = x.index.tz_convert("America/New_York").date
        unique = list(dict.fromkeys(sessions))
        # 09:30 volume increases 1 each session; all other times get vastly
        # different volumes. Includes DST transition and November holiday.
        labels = x.index.tz_convert("America/New_York")
        open_mask = (labels.hour == 9) & (labels.minute == 30)
        x["volume"] = 100000.
        for n, day in enumerate(unique):
            x.loc[(sessions == day) & open_mask, "volume"] = 100. + n
        f = features(x,"EQUITY","15min")
        am = f.loc[f["slot"] == 0]
        self.assertTrue(am["rvol"].iloc[:20].isna().all())
        self.assertAlmostEqual(am["rvol"].iloc[20], 120. / np.mean(np.arange(100.,120.)))
        self.assertTrue(np.isnan(am["session_vwap"].iloc[20]))
        self.assertEqual(f["segment"].nunique(), 1)

    def test_equity_half_day_nonexistent_bucket_not_a_missing_observation(self):
        x = equity(date(2025,10,1), date(2025,12,1))
        f = features(x,"EQUITY","15min")
        half = date(2025,11,28)
        self.assertFalse(((f["session"] == half) & (f["slot"] == 25)).any())
        row = f.loc[(f["session"] == date(2025,12,1)) & (f["slot"] == 25)].iloc[0]
        self.assertTrue(np.isfinite(row["rvol"]))

    def test_crypto_utc_vwap_reset_and_missing_prefix(self):
        x = crypto(294)
        x["open"], x["high"], x["low"], x["close"], x["volume"] = 100., 101., 99., 100., 100.
        f = features(x)
        self.assertTrue(np.isnan(f["session_vwap"].iloc[0]))
        self.assertEqual(f["session_vwap"].iloc[1], 100.)
        self.assertTrue(np.isnan(f["session_vwap"].iloc[288]))
        self.assertEqual(f["session_vwap"].iloc[289], 100.)
        truncated = features(x.iloc[10:])
        self.assertTrue(np.isnan(truncated["session_vwap"].iloc[1]))
        self.assertEqual(truncated.loc[x.index[289],"session_vwap"], 100.)


class PatternTests(unittest.TestCase):
    def row(self, **overrides):
        x = features(crypto(120)).iloc[-1:].copy()
        defaults = {"open": 100., "close": 101., "high": 101.1, "low": 97.9,
                    "price_range": 3.2, "range": 3.2, "body": .9,
                    "body_ratio": .28125, "upper_wick": .1, "lower_wick": 2.1,
                    "atr_14": 2., "ema_20": 102., "close_lag1": 101.5,
                    "close_lag3": 103., "open_lag1": 102.0, "body_lag1": .5,
                    "session_vwap": 98., "bollinger_lower": 96., "bollinger_upper": 104.,
                    "swing_low": 98., "swing_high": 104., "rvol": 1.6,
                    "adx_14": 45., "adx_prev": 46., "warmup_ready": True}
        for k,v in {**defaults, **overrides}.items():
            x[k] = v
        return x

    def detector(self,x,asset):
        x = x.copy()
        x.attrs["asset_class"] = asset
        return PatternDetector(asset).detect(x).iloc[0]

    def evaluate(self,x,asset="EQUITY",symbol="AAPL"):
        x=x.copy()
        x.attrs["asset_class"]=asset
        return evaluate_confluence(x,asset,symbol,"5m").iloc[0]

    def test_hammer_asset_wick_threshold_and_confluence(self):
        x = self.row()
        self.assertTrue(self.detector(x,"EQUITY")["bullish_hammer"])
        self.assertFalse(self.detector(x,"CRYPTO")["bullish_hammer"])
        result=self.evaluate(x)
        self.assertEqual(result["status"], CONFIRMED_RESEARCH)
        self.assertEqual(result["direction"], "LONG")
        self.assertEqual(result["signal_id"], signal_identity("EQUITY","aapl","5Min",x.index[0],"LONG"))
        self.assertFalse(result["trading_enabled"])
        self.assertFalse(result["is_simulated_fill"])
        x["rvol"] = 1.499
        self.assertEqual(self.evaluate(x)["reason"], "RVOL_BELOW_MINIMUM")
        x["rvol"] = np.nan
        self.assertEqual(self.evaluate(x)["reason"], "RVOL_MISSING")
        x["rvol"],x["adx_prev"] = 1.5,44.
        self.assertEqual(self.evaluate(x)["reason"], "ADX_REGIME_NOT_MET")
        x["adx_prev"] = 46.
        x[["session_vwap","bollinger_lower","swing_low"]] = np.nan
        self.assertEqual(self.evaluate(x)["reason"], "STRUCTURAL_PROXIMITY_NOT_MET_OR_MISSING")

    def test_shooting_star_crypto_is_watch_only(self):
        x = self.row(open=101., close=100., high=103.8, low=99.9, price_range=3.9,
                     range=3.9, body=1., body_ratio=1/3.9, upper_wick=2.8,
                     lower_wick=.1, ema_20=99., close_lag1=100., close_lag3=98.,
                     swing_high=103.8)
        self.assertTrue(self.detector(x,"CRYPTO")["bearish_shooting_star"])
        self.assertEqual(self.evaluate(x)["status"], CONFIRMED_RESEARCH)
        r=self.evaluate(x,"CRYPTO","BTC/USD")
        self.assertEqual(r["status"], WATCH_ONLY)
        self.assertEqual(r["reason"],"CRYPTO_SPOT_SHORT_UNSUPPORTED")

    def test_engulfing_buffer_is_asset_specific(self):
        x = self.row(open=100.1, close=103., high=103.1, low=99.9, body=2.9, body_ratio=.9,
                     price_range=3.2, range=3.2, close_lag1=100., open_lag1=102.,
                     body_lag1=2.)
        # 2.9 is insufficient expansion, independently of opening buffer.
        self.assertFalse(self.detector(x,"CRYPTO")["bullish_engulfing"])
        x["open_lag1"], x["body_lag1"] = 101.9, 1.9
        self.assertTrue(self.detector(x,"CRYPTO")["bullish_engulfing"])
        self.assertFalse(self.detector(x,"EQUITY")["bullish_engulfing"])
        # Opposite side with the continuous-market opening buffer.
        x = self.row(open=99.9, close=97., high=100.1, low=96.9, body=2.9, body_ratio=.9,
                     price_range=3.2, range=3.2, close_lag1=100., open_lag1=98.1, body_lag1=1.9)
        self.assertTrue(self.detector(x,"CRYPTO")["bearish_engulfing"])
        self.assertFalse(self.detector(x,"EQUITY")["bearish_engulfing"])

    def test_doji_never_directional_even_if_hammer_also_matches(self):
        x = self.row(body=.01,body_ratio=.003,upper_wick=.1,lower_wick=3.)
        r=self.evaluate(x)
        self.assertTrue(r["high_volatility_doji"])
        self.assertTrue(r["bullish_hammer"])
        self.assertEqual(r["direction"],"NONE")
        self.assertEqual(r["reason"],"DIRECTIONLESS_DOJI")
        self.assertEqual(r["status"], WATCH_ONLY)
        x["price_range"]=0
        result=self.evaluate(x)
        self.assertEqual(result["status"],NO_SIGNAL)
        self.assertIsNone(result["signal_id"])
        x = self.row(body=.2,body_ratio=.07)
        self.assertFalse(self.detector(x,"EQUITY")["high_volatility_doji"])
        self.assertTrue(self.detector(x,"CRYPTO")["high_volatility_doji"])

    def test_unknown_warmup_blocks_direction_even_if_other_filters_pass(self):
        r=self.evaluate(self.row(warmup_ready=False))
        self.assertEqual(r["status"],WATCH_ONLY)
        self.assertEqual(r["reason"],"INSUFFICIENT_CLOSED_HISTORY")


if __name__ == "__main__":
    unittest.main()
