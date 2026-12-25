"""Presentation regressions: display two clocks only if the input recorded them."""
from __future__ import annotations

from unittest import TestCase

import _path  # noqa: F401
from tradinglab.backtest.report import event_time_html, render_html


class EventTimingReport(TestCase):
    def test_genuine_explicit_offsets_and_missing_times(self):
        captured = "2026-12-21T10:02:03.123456789-05:00"
        self.assertIn(captured, event_time_html(captured))
        for invalid in (None, "", "10:02", "2026-12-21T10:02:03", "2026-02-30T10:02:03Z", "2026-12-21T10:02:03+02:99", "<b>x</b>"):
            self.assertEqual(event_time_html(invalid), "לא נרשם")

    def test_backtest_does_not_promote_entry_or_exit_to_a_feed_time(self):
        common = dict(entry_time="2026-12-21T15:06:00+00:00", exit_time="2026-12-21T15:07:00+00:00",
                      qty=1, entry=100, exit=101, pnl_ils=3, r_multiple=.2, reason="time", strategy="orb")
        res = dict(equity=[], daily_equity={}, start_ils=20000,
                   trades=[dict(common, symbol="OLD"), dict(common, symbol="NEW",
                       quote_at="2026-12-21T15:00:01Z", observed_at="2026-12-21T15:00:18Z")],
                   config=dict(t_plus=1, account="cash", costs=dict(commission_name="fixture",
                       half_spread_bps=0, slippage_bps=0, fx_spread_bps=0), fx_source="fixture",
                       risk=dict(risk_per_trade_pct=.005)), mode="day", sources=["fixture"],
                   start=None, end=None, symbols=["OLD","NEW"])
        summary = dict(net_pnl_ils=3, return_pct=.02, cagr_pct=0, trades=2,
                       win_rate_pct=50, profit_factor=1, evidence={}, max_drawdown_ils=0,
                       max_drawdown_pct=0, sharpe=0, fees_usd=0, fx_costs_usd=0, by_strategy={},
                       rejections={}, exit_reasons={}, trading_days=1, halted=False)
        out = render_html(res, summary)
        self.assertIn("Simulated", out)
        self.assertIn("Quote Time", out)
        self.assertIn("Detection Time", out)
        self.assertIn('<td>OLD</td><td>לא נרשם</td><td>לא נרשם</td><td>2026-12-21 15:06</td>', out)
        self.assertIn('datetime="2026-12-21T15:00:01Z"', out)
        self.assertIn('datetime="2026-12-21T15:00:18Z"', out)
        self.assertNotIn('datetime="2026-12-21T15:06:00+00:00"', out)
