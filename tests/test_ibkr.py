import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace as S

import _path  # noqa: F401
from tradinglab.broker import ibkr


class FakeIB:
    def __init__(self, accts):
        self.accts = accts

    def managedAccounts(self):
        return self.accts

    def disconnect(self):
        pass


class FakeClient(ibkr.Client):
    def __init__(self, accts=("DU123",), pos=None):
        super().__init__(FakeIB(list(accts)))
        self.pos = dict(pos or {})
        self.sent = []

    def positions(self):
        return dict(self.pos)

    def order(self, symbol, qty):
        self.sent.append((symbol, qty))
        self.pos[symbol] = self.pos.get(symbol, 0) + qty
        return dict(status="Filled", filled=abs(qty), avg_price=1.0)


LIVE = {"TEVA": dict(ta="TEVA.TA", side="קנייה", open=50.0, size_ils=10000, exit_reason=None),
        "NICE": dict(ta="NICE.TA", side="שורט", open=600.0, size_ils=10000, exit_reason=None),
        "ICL": dict(ta="ICL.TA", side="קנייה", open=20.0, size_ils=5000, exit_reason="stop")}


class IbkrTest(unittest.TestCase):
    def test_refuses_live_accounts_and_ports(self):
        with self.assertRaises(ibkr.NotPaper):
            FakeClient(accts=("U1234567",))
        with self.assertRaises(ibkr.NotPaper):
            ibkr.Client(FakeIB(["DU1"]), port=4001)

    def test_buys_only_and_exits(self):
        with tempfile.TemporaryDirectory() as h:
            c = FakeClient(pos={"ICL": 250})
            r = ibkr.sync(h, LIVE, datetime(2026, 12, 15, 10, 30), client=c)
            self.assertEqual(sorted(c.sent), [("ICL", -250), ("TEVA", 200)])   # no short for NICE; ICL stopped out
            self.assertEqual(r["orders"], 2)
            c.sent.clear()
            ibkr.sync(h, LIVE, datetime(2026, 12, 15, 17, 16), client=c)       # closing auction: sell everything
            self.assertEqual(c.sent, [("TEVA", -200)])

    def test_kill_switch_sells_everything(self):
        with tempfile.TemporaryDirectory() as h:
            c = FakeClient(pos={"TEVA": 200})
            ibkr.sync(h, LIVE, datetime(2026, 12, 15, 11, 0), client=c, kill=lambda: True)
            self.assertEqual(c.sent, [("TEVA", -200)])


if __name__ == "__main__":
    unittest.main()


class MaskAccount(unittest.TestCase):
    def test_full_paper_id_never_written(self):
        from tradinglab.broker import ibkr
        self.assertEqual(ibkr.mask("DU1234567"), "DU…67")
        self.assertNotIn("12345", ibkr.mask("DU1234567"))
        self.assertEqual(ibkr.mask(None), "…")
