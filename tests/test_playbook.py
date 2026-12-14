import tempfile
import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
from tradinglab import agents, playbook


class PlaybookTest(unittest.TestCase):
    def test_judge_sees_playbook_and_notes(self):
        with tempfile.TemporaryDirectory() as h:
            self.assertIn("Cut losses short", playbook.judge_context(h))
            calls = []

            def transport(url, headers, body):
                calls.append(body)
                return {"candidates": [{"content": {"parts": [{"text": '{"notes": ["Shorts against big news lost."], "summary_he": "x"}'}]}}]}
            llm = agents.Gemini(key="k", usage={}, transport=transport, sleep=lambda s: None)
            rv = {str(i): dict(symbol="A", market="tase", verdict="approve", ret_pct=(1 if i % 2 else -1), reports={})
                  for i in range(12)}
            now = datetime(2026, 12, 20, tzinfo=timezone.utc)
            doc = playbook.self_review(h, llm, rv, now)
            self.assertEqual(doc["notes"], ["Shorts against big news lost."])
            self.assertIn("Shorts against big news lost.", playbook.judge_context(h))
            self.assertIsNone(playbook.self_review(h, llm, rv, now))      # once a week only
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
