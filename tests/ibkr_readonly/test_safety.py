"""Offline IBKR safety checks. Run unittest discovery in tests/ibkr_readonly.
Expected failures are open blockers, not approvals to connect.
"""
import json
import sys
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from tradinglab.broker import ibkr

ACCOUNT = "DU_SYNTHETIC_ONLY"
NOW = datetime(2026, 1, 5, 12)


class Safety(unittest.TestCase):
    def setUp(self):
        for guard in (patch.dict(sys.modules, {"ib_async": None}),
                      patch("socket.socket", side_effect=AssertionError("network forbidden")),
                      patch.object(ibkr, "read_json", return_value=None)):
            guard.start()
            self.addCleanup(guard.stop)
        writer = patch.object(ibkr, "write_json")
        self.write = writer.start()
        self.addCleanup(writer.stop)

    def test_refuse_non_paper_port(self):
        gateway = Mock()
        with self.assertRaises(ibkr.NotPaper):
            ibkr.Client(gateway, port=4001)
        self.assertEqual(gateway.mock_calls, [])

    def test_empty_live_or_mixed_accounts(self):
        for accounts in ([], ["U_FAKE"], [ACCOUNT, "U_FAKE"]):
            with self.subTest(accounts=accounts):
                gateway = Mock()
                gateway.managedAccounts.return_value = accounts
                with self.assertRaises(ibkr.NotPaper):
                    ibkr.Client(gateway)
                gateway.disconnect.assert_called_once()
                gateway.placeOrder.assert_not_called()

    def test_snapshot_only(self):
        gateway = Mock()
        gateway.managedAccounts.return_value = [ACCOUNT]
        gateway.positions.return_value = []
        client = ibkr.Client(gateway)
        self.assertEqual(client.positions(), {})
        gateway.positions.assert_called_once_with(ACCOUNT)
        gateway.placeOrder.assert_not_called()
        self.write.assert_not_called()

    @unittest.expectedFailure
    def test_reject_ambiguous_paper_accounts(self):
        gateway = Mock()
        gateway.managedAccounts.return_value = [ACCOUNT, "DU_OTHER_FAKE"]
        with self.assertRaises(ibkr.NotPaper):
            ibkr.Client(gateway)

    @unittest.expectedFailure
    def test_snapshot_must_not_persist_identifier(self):
        client = Mock(account=ACCOUNT)
        client.positions.return_value = {}
        ibkr.sync("unused", {}, NOW, client=client)
        client.order.assert_not_called()
        self.assertNotIn(ACCOUNT, json.dumps(self.write.call_args.args[1]))

    @unittest.expectedFailure
    def test_connection_failure_must_not_echo_identifier(self):
        with patch.object(ibkr, "Client", side_effect=RuntimeError("rejected " + ACCOUNT)):
            result = ibkr.sync("unused", {}, NOW)
        self.assertNotIn(ACCOUNT, json.dumps([result, self.write.call_args.args[1]]))

    @unittest.expectedFailure
    def test_disabled_sync_cannot_request_position_change(self):
        client = Mock(account=ACCOUNT)
        client.positions.return_value = {"FAKE": 1}
        client.order.return_value = {}
        with patch.dict("os.environ", {"IBKR_ENABLED": "0"}):
            ibkr.sync("unused", {}, NOW, client=client)
        client.order.assert_not_called()
