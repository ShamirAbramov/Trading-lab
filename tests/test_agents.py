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
        elif "purchasing officer" in sys_:
            txt = json.dumps({"tier": "plus", "reason_he": "מקרה חזק"})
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
            self.assertEqual(len(calls), 19)                                   # 6 analysts + bull + bear + judge, x2, + 1 buyer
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

    def test_new_analysts_and_ml_voice_reach_the_judge(self):
        with tempfile.TemporaryDirectory() as d:
            home_with_signals(d)
            calls = []
            llm = agents.Gemini(key="k" * 30, usage={}, now=NOW, transport=fake(calls), sleep=lambda s: None)
            c = next(x for x in agents.candidates(d, NOW) if x["market"] == "tase")
            mlr = dict(prob=0.61, n_samples=812, auc=0.52, active=False, stock_past=dict(n=40, wins=22),
                       x=dict(vol20=2.1, gap_vol=0.97), turnover_ils=30000000)
            rv = agents.review(llm, d, c, mlr=mlr)
            self.assertEqual(set(rv["reports"]), {"technical", "news", "fundamental", "market", "risk", "history"})
            self.assertEqual(rv["ml"], dict(prob=0.61, active=False, auc=0.52))
            judge = calls[-1][2]
            self.assertIn("did NOT pass", judge)                         # an untested model is labelled as weak
            self.assertIn("812", judge)
            risk = next(b for _, _, b in calls if "risk analyst" in b)
            self.assertIn("2.1", risk)

    def test_scoreboard_memory_and_judge_sees_records(self):
        rv = {}
        for i in range(12):
            win = i % 3 != 0
            rv[f"k{i}"] = dict(symbol="TSEM", market="tase", day=f"2026-12-0{1 + i % 9}", verdict="approve",
                               ret_pct=1.0 if win else -1.0,
                               reports={"technical": dict(role_he="אנליסט טכני", stance="bull"),
                                        "news": dict(role_he="אנליסט חדשות", stance="bear"),
                                        "market": dict(role_he="אנליסט שוק", stance="neutral")})
        b = agents.scoreboard(rv)
        self.assertEqual(b["technical"]["calls"], 12)
        self.assertEqual(b["technical"]["right"], 8)                    # bull and the trade made money
        self.assertEqual(b["news"]["right"], 4)                         # bear and it lost
        self.assertNotIn("market", b)                                   # neutral calls are not scored
        with tempfile.TemporaryDirectory() as d:
            home_with_signals(d)
            write_json(os.path.join(d, "agents.json"), {"reviews": rv})
            calls = []
            llm = agents.Gemini(key="k" * 30, usage={}, now=NOW, transport=fake(calls), sleep=lambda s: None)
            c = next(x for x in agents.candidates(d, NOW) if x["market"] == "tase")
            agents.review(llm, d, c, board=b)
            self.assertIn("past record", calls[-1][2])                  # the judge sees who was right
            self.assertIn("66.7", calls[-1][2])
            hist = next(x for _, _, x in calls if "track-record analyst" in x)
            self.assertIn("desk_was_right", hist)                       # the desk remembers its own calls
        self.assertIsNone(agents.board_for_judge({"x": dict(calls=3, right_pct=100.0)}))   # too few calls: hidden

    def test_purchasing_agent_limits(self):
        rv = dict(market="tase", verdict="approve", confidence=80, symbol="TSEM", side="long",
                  reports={"risk": dict(stance="bull", confidence=60)})
        calls = []
        llm = agents.Gemini(key="k" * 30, usage={}, now=NOW, transport=fake(calls), sleep=lambda s: None)
        b = agents.buyer(llm, rv, 0, 0)
        self.assertEqual((b["decision"], b["size_ils"], b["by"]), ("buy", 4500, "agent"))       # plus = 1.5 x 3,000
        self.assertEqual(agents.buyer(llm, rv, 18000, 2)["size_ils"], 2000)                      # only what is left today
        self.assertEqual(agents.buyer(llm, rv, 0, 5)["decision"], "skip")                        # 5 buys a day at most
        self.assertEqual(agents.buyer(llm, dict(rv, verdict="reject"), 0, 0)["size_ils"], 0)
        self.assertEqual(agents.buyer(llm, dict(rv, market="us"), 0, 0)["size_ils"], 0)          # New York: tracking only
        n = len(calls)
        agents.buyer(llm, dict(rv, verdict="reject"), 0, 0)
        self.assertEqual(len(calls), n)                                                          # no call when rejected
        rule = agents.buyer(None, dict(rv, reports={"risk": dict(stance="bear")}), 0, 0)
        self.assertEqual((rule["tier"], rule["size_ils"], rule["by"]), ("full", 3000, "rule"))  # risk bear: one step down
        rv2 = {"a": dict(rv, ret_pct=2.0, buy=dict(size_ils=4500)), "b": dict(rv, ret_pct=-1.0, buy=dict(size_ils=0))}
        ps = agents.purchasing_summary(rv2)
        self.assertEqual((ps["buys"], ps["agent_pnl_ils"], ps["robot_same_signals_pnl_ils"]), (1, 90.0, 30.0))

    def test_risk_manager_numbers(self):
        rv = dict(market="tase", verdict="approve")
        mlr = dict(x=dict(vol20=2.0))                                     # stop 4%
        r = agents.risk_manager(rv, dict(size_ils=4500), mlr, [])
        self.assertEqual((r["size_ils"], r["stop_pct"], r["max_loss_ils"]), (4500, 4.0, 180))   # inside 2% (₪400)
        r = agents.risk_manager(rv, dict(size_ils=12000), mlr, [])
        self.assertEqual((r["size_ils"], r["decision"]), (10000, "smaller"))  # ₪400 / 4% = ₪10,000 (= half the account)
        busy = [dict(risk_plan=dict(max_loss_ils=400)), dict(risk_plan=dict(max_loss_ils=400)),
                dict(risk_plan=dict(max_loss_ils=190))]
        self.assertEqual(agents.risk_manager(rv, dict(size_ils=3000), mlr, busy)["decision"], "block")  # 5% used
        self.assertEqual(agents.risk_manager(rv, dict(size_ils=3000), mlr, [], day_pnl_ils=-650)["decision"], "block")
        self.assertEqual(agents.risk_manager(rv, dict(size_ils=0), mlr, [])["size_ils"], 0)
        self.assertEqual(agents.risk_manager(rv, dict(size_ils=3000), dict(x=dict(vol20=9.0)), [])["stop_pct"], 8.0)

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



class WeeklySummaryTest(unittest.TestCase):
    def test_weekly_message_has_the_week_in_numbers(self):
        from datetime import date
        from tradinglab.alerts import AlertHub, FileNotifier
        from tradinglab.cloud import Cloud
        from test_cloud import StandIn, offline_http
        with tempfile.TemporaryDirectory() as d:
            home = os.path.join(d, "lab")
            c = Cloud(home, now=datetime(2026, 12, 11, 22, 0, tzinfo=UTC), provider=StandIn(), http=offline_http())
            write_json(os.path.join(home, "robot.json"), {"summary": {"equity_ils": 19838.36, "ret_pct": -0.81, "by_day": [
                {"day": "2026-12-11", "us_ils": 0.0, "tase_ils": 226.92, "trades": 7, "wins": 7},
                {"day": "2026-12-09", "us_ils": -344.99, "tase_ils": 0.0, "trades": 3, "wins": 1},
                {"day": "2026-12-04", "us_ils": 500.0, "tase_ils": 0.0, "trades": 1, "wins": 1}]}})
            write_json(os.path.join(home, "agents.json"), {"reviews": {
                "a": {"day": "2026-12-11", "verdict": "approve", "ret_pct": 3.4},
                "b": {"day": "2026-12-11", "verdict": "reject", "ret_pct": 1.0}}})
            hub = AlertHub([FileNotifier(os.path.join(d, "a.log"))], quiet_hours=None)
            self.assertTrue(c.weekly_summary(hub, week_end=date(2026, 12, 11)))
            body = json.loads(open(os.path.join(d, "a.log"), encoding="utf-8").readline())["body"]
            self.assertIn("-₪118", body)                    # 226.92 - 344.99, last week's +500 left out
            self.assertIn("10 עסקאות, 8 ברווח", body)
            self.assertIn("אישרו 1 (ממוצע +3.40%)", body)


if __name__ == "__main__":
    unittest.main()
