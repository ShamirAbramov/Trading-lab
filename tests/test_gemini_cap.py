"""The daily Gemini cap counts every attempt, retries included (Codex's finding, 15.12): never above the cap."""
import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
from tradinglab import agents


def timeouts(*a, **k):
    raise TimeoutError()


class Cap(unittest.TestCase):
    def run_at(self, used, transport):
        now = datetime(2026, 12, 15, 15, tzinfo=timezone.utc)
        g = agents.Gemini(key="test", usage={agents._today(now): used}, now=now, transport=transport,
                          sleep=lambda s: None, cap=150)
        try:
            g.ask("m", "s", "u")
        except agents.QuotaError:
            pass
        return g.calls_today()

    def test_retries_never_pass_the_cap(self):
        for used in (148, 149, 150):
            self.assertLessEqual(self.run_at(used, timeouts), 150, used)

    def test_success_still_counts_one(self):
        ok = lambda *a, **k: {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}  # noqa: E731
        self.assertEqual(self.run_at(10, ok), 11)


if __name__ == "__main__":
    unittest.main()
