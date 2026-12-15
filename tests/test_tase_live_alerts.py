import unittest

from tradinglab import tase

DAY = "2026-12-15"


def row(sym, name, side, size, exited=None, reason=None, ret=1.0, pnl=60.0):
    return dict(symbol=sym, name=name, side=side, open=100.0, last=101.0, implied=98.0, gap_diff=-2.0, ret_pct=ret,
                size_ils=size, stop_pct=8.0, exited_at=exited, exit_reason=reason, pnl_ils=pnl)


class LiveAlerts(unittest.TestCase):
    def test_new_open_trade_keeps_entry_message(self):
        out = tase.live_alerts(DAY, {"ORA": row("ORA", "אורמת", "שורט", 7271)}, {}, "advice")
        self.assertEqual(len(out), 1)
        key, title, body = out[0]
        self.assertEqual(key, f"tase-live-{DAY}-ORA")
        self.assertIn("₪7,271", title)
        self.assertIn("יוצאים לבד", body)

    def test_trade_already_closed_gets_one_message_with_exit(self):
        t = row("GILT", "גילת", "שורט", 6463, exited="2026-12-15T08:00:00+00:00", reason="ny_price", pnl=61.2)
        out = tase.live_alerts(DAY, {"GILT": t}, {})
        self.assertEqual(len(out), 1)
        key, title, body = out[0]
        self.assertEqual(key, f"tase-live-{DAY}-GILT")
        self.assertIn("ויצא", title)
        self.assertIn("10:00", body)                      # Israel time
        self.assertIn("הגיע למחיר של ניו יורק", body)
        self.assertNotIn("יוצאים לבד", body)

    def test_exit_message_once_when_an_announced_trade_closes(self):
        old = {"ICL": row("ICL", "כיל", "קנייה", 6463)}
        now = {"ICL": row("ICL", "כיל", "קנייה", 6463, exited="2026-12-15T08:40:00+00:00", reason="vwap", ret=-0.59, pnl=-38.2)}
        out = tase.live_alerts(DAY, now, old)
        self.assertEqual([k for k, _, _ in out], [f"tase-exit-{DAY}-ICL"])
        self.assertIn("-₪38", out[0][1])
        self.assertEqual(tase.live_alerts(DAY, now, now), [])   # nothing new on the next pass

    def test_resized_trades_are_corrected_in_the_next_message(self):
        old = {"ORA": row("ORA", "אורמת", "שורט", 7271), "ICL": row("ICL", "כיל", "קנייה", 9695)}
        now = {"ORA": row("ORA", "אורמת", "שורט", 6463), "ICL": row("ICL", "כיל", "קנייה", 6463),
               "GILT": row("GILT", "גילת", "שורט", 6463)}
        out = tase.live_alerts(DAY, now, old)
        self.assertEqual(len(out), 1)
        self.assertIn("הסכומים עודכנו", out[0][2])
        self.assertIn("אורמת ₪6,463", out[0][2])
        self.assertIn("כיל ₪6,463", out[0][2])


if __name__ == "__main__":
    unittest.main()
