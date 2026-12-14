import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as S

import _path  # noqa: F401
from tradinglab import authority, tase
from tradinglab.core.bars import Bar
from tradinglab.core.io import write_json

T0 = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)


def prov(rows):
    class P:
        def intraday(self, sym, i, d):
            return S(bars=[Bar(T0 + timedelta(minutes=5 * k), o, h, lo, c, 1) for k, (o, h, lo, c) in enumerate(rows)])
    return P()


PLAN = [dict(symbol="AAA", ta="AAA.TA", name="אאא", implied=100.0, implied_raw=10000.0, unit=100.0, vol20=2.0)]


class AuthorityTest(unittest.TestCase):
    def _tase(self, h, n, mult, at, after):
        days = {}
        for i in range(n):
            d = f"2027-01-{1 + i // 5:02d}"
            days.setdefault(d, {"trades": []})["trades"].append(
                dict(symbol=f"S{i}", ret_pct=at + after, ret_at_review=at, desk_mult=mult))
        write_json(f"{h}/tase.json", {"days": days})

    def test_desk_graduates_and_loses_it(self):
        with tempfile.TemporaryDirectory() as h:
            self._tase(h, 29, 1.5, 0.3, 0.4)
            self.assertEqual(authority.update(h), [])                 # 29 trades: not yet
            self._tase(h, 30, 1.5, 0.3, 0.4)                           # +0.2%/trade better than the robot after its call
            ch = authority.update(h)
            self.assertEqual(ch[0]["agent"], "desk")
            self.assertTrue(authority.active(h, "desk"))
            self._tase(h, 30, 1.5, 0.3, -0.2)                          # now worse than the robot: loses it
            self.assertEqual(authority.update(h)[0]["status"], "shadow")
            self.assertFalse(authority.active(h, "desk"))

    def test_needs_statistical_support_and_current_version(self):
        with tempfile.TemporaryDirectory() as h:
            days = {}
            for i in range(30):                                   # mean edge +0.1%/trade but very noisy
                d = f"2027-01-{1 + i // 5:02d}"
                after = 4.0 if i % 2 else -3.4
                days.setdefault(d, {"trades": []})["trades"].append(
                    dict(symbol=f"S{i}", ret_pct=0.3 + after, ret_at_review=0.3, desk_mult=1.5))
            write_json(f"{h}/tase.json", {"days": days})
            authority.update(h)
            st = authority.state(h)["agents"]["desk"]
            self.assertEqual(st["status"], "shadow")
            self.assertLess(st["lower_bound_pct"], 0)
        with tempfile.TemporaryDirectory() as h:                  # trades from before the current version: not counted
            days = {f"2026-11-{1 + i // 5:02d}": {"trades": [dict(symbol="S", ret_pct=0.7, ret_at_review=0.3, desk_mult=1.5)]}
                    for i in range(30)}
            write_json(f"{h}/tase.json", {"days": days})
            authority.update(h)
            self.assertEqual(authority.state(h)["agents"]["desk"]["trades"], 0)

    def test_only_one_trade_manager(self):
        with tempfile.TemporaryDirectory() as h:
            tm = {f"S{i}": dict(robot_pct=0.1, plain_pct=0.1, break_even_pct=0.3, trailing_pct=0.4) for i in range(30)}
            write_json(f"{h}/desk.json", {"days": {"2027-01-01": {"trade_manager": tm}}})
            authority.update(h)
            self.assertEqual(authority.manager(h), "trailing")

    def test_live_rows_manager_and_desk(self):
        rows = [(9700, 9710, 9690, 9700), (9700, 9850, 9700, 9840), (9840, 9850, 9650, 9660), (9660, 9700, 9600, 9690)]
        plain = tase.live_rows(prov(rows), "2026-12-15", PLAN, 20000, None, equity=20000)["AAA"]
        be = tase.live_rows(prov(rows), "2026-12-15", PLAN, 20000, None, equity=20000, manage="break_even")["AAA"]
        self.assertEqual(plain["exit_reason"], "vwap")                 # from 15.12: out when the price loses VWAP
        self.assertEqual((be["exit_reason"], be["ret_pct"]), ("manager", 0.0))   # +1.5% then back to the entry
        rv = {"AAA": dict(at=T0.isoformat(), mult=0.0)}               # the desk said skip at 10:00 -> from 10:05 bar
        sh = tase.live_rows(prov(rows), "2026-12-15", PLAN, 20000, None, equity=20000, reviews=rv)["AAA"]
        self.assertAlmostEqual(sh["ret_at_review"], 0.0)              # 10:05 bar opens at the entry price
        self.assertNotIn("size_after_ils", sh)                        # shadow: the robot's size stays
        on = tase.live_rows(prov(rows), "2026-12-15", PLAN, 20000, None, equity=20000, reviews=rv, desk_active=True)["AAA"]
        self.assertEqual(on["size_after_ils"], 0)
        self.assertEqual(on["pnl_ils"], 0.0)                          # out from its decision on


if __name__ == "__main__":
    unittest.main()
