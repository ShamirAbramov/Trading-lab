"""AI review desk (shadow mode): candidates, no look-ahead, the 7-call flow, daily cap, approve-vs-reject record."""
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
from tradinglab import agents
from tradinglab.core.io import read_json, write_json

UTC = timezone.utc
NOW = datetime(2026, 12, 14, 9, 30, tzinfo=UTC)          # Monday 11:30 in Tel Aviv


def fake(calls, verdict="approve"):
    def transport(url, headers, body):
        calls.append((url, headers, json.dumps(body, ensure_ascii=False)))
        sys_ = body["systemInstruction"]["parts"][0]["text"]
        if "final judge" in sys_:
            txt = json.dumps({"verdict": verdict, "confidence": 70, "reason_he": "הטיעון בעד חזק יותר"})
        elif "researcher" in sys_:
            txt = json.dumps({"argument_he": "טיעון קצר"})
        else:
            txt = "```json\n" + json.dumps({"stance": "bull", "confidence": 60, "reason_he": "נראה טוב"}) + "\n```"
        return {"candidates": [{"content": {"parts": [{"text": txt}]}}]}
    return transport


def home_with_signals(d):
    write_json(os.path.join(d, "tase.json"), {"days": {"2026-12-14": {
        "plan": [], "live": {"TSEM": {"symbol": "TSEM", "name": "טאואר", "side": "קנייה", "open": 396.0, "last": 417.5,
                                      "implied": 404.03, "gap_diff": 2.03, "ret_pct": 5.4, "opened": "2026-12-14T08:00:00+00:00"}}}}})
    write_json(os.path.join(d, "signals", "track_radar.json"), {"signals": [
        {"symbol": "AVAV", "strategy": "radar_a", "signal_time": "2026-12-14T09:10:00+00:00", "ref_price": 137.9,
         "stop": 135.6, "target": 142.5, "score": 100, "status": "open", "last": 140.0, "ret_now": 1.5}]})


class AgentsTest(unittest.TestCase):
    def test_reviews_each_signal_once_with_seven_calls_and_no_lookahead(self):
        with tempfile.TemporaryDirectory() as d:
            home_with_signals(d)
            calls = []
            llm = agents.Gemini(key="test-key-123456789012345", usage={}, now=NOW, transport=fake(calls), sleep=lambda s: None)
            r = agents.run(d, now=NOW, llm=llm, log=lambda *a: None)
            self.assertEqual(r["reviewed"], 2)
            self.assertEqual(len(calls), 14)                                   # 4 analysts + bull + bear + judge, x2
            doc = read_json(os.path.join(d, "agents.json"))
            self.assertEqual(set(doc["reviews"]), {"tase-2026-12-14-TSEM", "us-2026-12-14-AVAV-radar_a"})
            rv = doc["reviews"]["tase-2026-12-14-TSEM"]
            self.assertEqual(rv["verdict"], "approve")
            self.assertEqual(rv["reports"]["technical"]["stance"], "bull")    # JSON inside a code fence is read
            self.assertEqual(doc["mode"], "shadow")
            for _, headers, body in calls:
                self.assertNotIn("417.5", body)                                # no "price now"
                self.assertNotIn("ret_pct", body)                              # no result
                self.assertNotIn("ret_now", body)
                self.assertNotIn("test-key", body)                             # the key only in the header
                self.assertEqual(headers["x-goog-api-key"], "test-key-123456789012345")
            self.assertNotIn("test-key", json.dumps(doc))                      # and never saved
            calls.clear()
            self.assertEqual(agents.run(d, now=NOW, llm=llm, log=lambda *a: None)["reviewed"], 0)   # once only
            self.assertEqual(calls, [])

    def test_daily_cap_and_no_key(self):
        with tempfile.TemporaryDirectory() as d:
            home_with_signals(d)
            calls = []
            llm = agents.Gemini(key="k" * 30, usage={}, now=NOW, transport=fake(calls), sleep=lambda s: None, cap=9)
            r = agents.run(d, now=NOW, llm=llm, log=lambda *a: None)
            self.assertEqual(r["reviewed"], 1)                                 # the cap stopped the second review
            self.assertIn("cap", r["note"])
            self.assertEqual(len(calls), 9)
            r2 = agents.run(d, now=NOW, llm=agents.Gemini(key="", usage={}, now=NOW), log=lambda *a: None)
            self.assertEqual(r2["note"], "no GEMINI_API_KEY")

    def test_outcomes_split_approved_and_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            home_with_signals(d)
            llm = agents.Gemini(key="k" * 30, usage={}, now=NOW, transport=fake([], verdict="reject"), sleep=lambda s: None)
            agents.run(d, now=NOW, llm=llm, log=lambda *a: None)
            t = read_json(os.path.join(d, "tase.json"))
            t["days"]["2026-12-14"]["trades"] = [{"symbol": "TSEM", "ret_pct": 5.229}]
            write_json(os.path.join(d, "tase.json"), t)
            tr = read_json(os.path.join(d, "signals", "track_radar.json"))
            tr["signals"][0].update(status="closed", ret_final=-1.92)
            write_json(os.path.join(d, "signals", "track_radar.json"), tr)
            agents.run(d, now=NOW, llm=llm, log=lambda *a: None)
            sm = read_json(os.path.join(d, "agents.json"))["summary"]
            self.assertEqual(sm["reject"]["n"], 2)
            self.assertEqual(sm["reject"]["wins"], 1)
            self.assertEqual(sm["approve"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
