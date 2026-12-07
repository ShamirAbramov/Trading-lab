"""Workspace config, alerts, paper trading persistence, UI server API, CLI smoke."""
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from datetime import date, datetime, timedelta, timezone

import _path  # noqa: F401
from tradinglab.alerts import AlertHub, FileNotifier, NtfyNotifier, TelegramNotifier, hub_from_config
from tradinglab.config import Workspace
from tradinglab.core import calendar as cal
from tradinglab.data.http import HttpClient, HttpError
from tradinglab.data.providers import SyntheticProvider
from tradinglab.paper import PaperBook, completed
from tradinglab.ui.server import overview, serve

UTC = timezone.utc


def at_close(d):
    return cal.session(d)[1].astimezone(UTC) + timedelta(minutes=30)


class Rec:
    def __init__(self):
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        return b"{}"


class TestAlerts(unittest.TestCase):
    def test_ntfy_json_utf8_and_telegram(self):
        r = Rec()
        http = HttpClient(transport=r, sleep=lambda s: None)
        NtfyNotifier("my-secret-topic-123", http=http).send("כותרת", "גוף ההודעה", 4, ["bell"])
        url, h, body = r.calls[0]
        self.assertEqual(url, "https://ntfy.sh/")
        js = json.loads(body.decode())
        self.assertEqual((js["topic"], js["title"], js["priority"]), ("my-secret-topic-123", "כותרת", 4))
        TelegramNotifier("T", "42", http=http).send("a", "b", 3)
        self.assertIn("/botT/sendMessage", r.calls[1][0])
        with self.assertRaises(ValueError):
            NtfyNotifier("short")

    def test_hub_dedup_priority_quiet_and_log(self):
        with tempfile.TemporaryDirectory() as d:
            r = Rec()
            phone = NtfyNotifier("topic-abcdefgh", http=HttpClient(transport=r, sleep=lambda s: None))
            log = os.path.join(d, "a.log")
            noon = lambda: datetime(2026, 1, 5, 12, 0)  # noqa: E731
            hub = AlertHub([FileNotifier(log), phone], 3, (23, 7), os.path.join(d, "s.json"), now=noon)
            self.assertTrue(hub.notify("entry", "AAPL", "x", phone=True))
            self.assertFalse(hub.notify("entry", "AAPL", "x", phone=True))          # dedup
            hub.notify("settlement", "s", "low priority")              # log only
            self.assertEqual(len(r.calls), 1)
            night = AlertHub([FileNotifier(log), phone], 3, (23, 7), now=lambda: datetime(2026, 1, 5, 2, 0))
            night.notify("signal", "MSFT", "y", phone=True)                        # priority 3 in quiet hours: log only
            night.notify("halt", "!", "z")                             # priority 5 passes quiet hours
            self.assertEqual(len(r.calls), 2)
            with open(log, encoding="utf-8") as f:
                self.assertEqual(len(f.read().strip().splitlines()), 4)
            hub2 = AlertHub([FileNotifier(log)], state_path=os.path.join(d, "s.json"))
            self.assertFalse(hub2.notify("entry", "AAPL", "x", phone=True))         # dedup persisted

    def test_phone_only_for_actionable_alerts(self):
        from tradinglab.alerts import AlertHub, Notifier
        got = []
        class Phone(Notifier):
            def send(self, title, body, priority=3, tags=None, extras=None):
                got.append(title)
        hub = AlertHub([Phone()], quiet_hours=None)
        hub.notify("scan", "הזדמנויות יומי (11)", "x")              # unproven scan list: app/log only
        hub.notify("entry", "[נייר] AAA", "y")                       # paper-book chatter: app/log only
        hub.notify("signal", "⚡ קונים AAA", "z", priority=5, phone=True)
        hub.notify("halt", "תקלה", "w")
        self.assertEqual(got, ["⚡ קונים AAA", "תקלה"])

    def test_hub_survives_channel_failure(self):
        def boom(*a):
            raise HttpError("u", 500, "x")
        with tempfile.TemporaryDirectory() as d:
            hub = AlertHub([NtfyNotifier("topic-abcdefgh", http=HttpClient(transport=boom, sleep=lambda s: None,
                                                                             retries=0)),
                            FileNotifier(os.path.join(d, "a.log"))], quiet_hours=None)
            self.assertTrue(hub.notify("entry", "A", "B", phone=True))
            self.assertTrue(hub.errors)

    def test_hub_from_config(self):
        with tempfile.TemporaryDirectory() as d:
            h = hub_from_config({"alerts": {"ntfy_topic": "long-topic-xyz", "quiet_hours": None}}, os.path.join(d, "l"))
            self.assertEqual([n.name for n in h.notifiers], ["file", "ntfy"])


class TestWorkspace(unittest.TestCase):
    def test_init_and_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            self.assertTrue(ws.init())
            self.assertFalse(ws.init())
            self.assertTrue(ws.config["ui"]["token"])
            ws.config["risk"]["swing"]["max_positions"] = 7
            ws.save()
            ws2 = Workspace(d)
            self.assertEqual(ws2.risk("swing").max_positions, 7)
            self.assertEqual(ws2.risk("day").max_positions, 3)
            cfg = ws2.engine_config("swing")
            self.assertEqual(cfg.start_ils, 20000)
            self.assertEqual(cfg.kill_switch_path, ws2.kill_switch)
            self.assertEqual(ws2.budget()["limit_ils"], 200)
            self.assertEqual(ws2.budget()["committed_ils"], 0)

    def test_evidence_gate(self):
        from tradinglab.strategies import SWING_STRATEGIES
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.init()
            self.assertEqual(ws.strategies("swing"), SWING_STRATEGIES)          # no evidence yet: all
            grades = {n: "negative" for n in SWING_STRATEGIES}
            grades.update(donchian="positive", high52="inconclusive")
            ev = dict(synthetic=False, strategies={n: dict(evidence=dict(grade=g)) for n, g in grades.items()})
            with open(os.path.join(d, "evidence_swing.json"), "w") as f:
                json.dump(ev, f)
            self.assertEqual(ws.strategies("swing"), ["donchian", "high52"])
            ev["synthetic"] = True                                               # synthetic evidence never gates
            with open(os.path.join(d, "evidence_swing.json"), "w") as f:
                json.dump(ev, f)
            self.assertEqual(ws.strategies("swing"), SWING_STRATEGIES)
            ev = dict(synthetic=False, strategies={n: dict(evidence=dict(grade="negative")) for n in SWING_STRATEGIES})
            with open(os.path.join(d, "evidence_swing.json"), "w") as f:
                json.dump(ev, f)
            self.assertEqual(ws.strategies("swing"), SWING_STRATEGIES)          # all rejected: observation mode


class TestPaper(unittest.TestCase):
    def test_completed_filter(self):
        sp = SyntheticProvider()
        d = date(2026, 1, 6)
        s = sp.daily("AAPL", date(2026, 1, 1), d)
        mid = datetime.combine(d, datetime.min.time(), cal.ET).replace(hour=12)
        self.assertNotIn(d, [cal.to_et(b.time).date() for b in completed(s, mid).bars])
        self.assertIn(d, [cal.to_et(b.time).date() for b in completed(s, at_close(d)).bars])
        i = sp.intraday("AAPL", "5m", 1, end=d)
        t = datetime.combine(d, datetime.min.time(), cal.ET).replace(hour=10, minute=2)
        self.assertEqual(len(completed(i, t).bars), 6)   # 09:30..09:55 finished by 10:02

    def test_synthetic_is_path_independent(self):
        a = SyntheticProvider(seed=3).daily("MSFT", date(2024, 1, 1), date(2025, 6, 30))
        b = SyntheticProvider(seed=3).daily("MSFT", date(2025, 6, 1), date(2025, 6, 30))
        self.assertEqual([x for x in a.bars if x.time >= b.bars[0].time], b.bars)

    def test_paper_lifecycle_swing(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.init()
            ws.config["fx"]["source"] = "fixed"
            sp = SyntheticProvider(seed=7)
            syms = ["AAPL", "MSFT", "JPM", "XOM", "KO", "NVDA", "META", "V"]
            days = list(cal.trading_days(date(2025, 9, 1), date(2025, 10, 31)))
            book = PaperBook(ws, "swing")
            with self.assertRaises(ValueError):          # synthetic refused by default
                book.create(sp, syms, now=at_close(days[0]))
            st = book.create(sp, syms, now=at_close(days[0]), allow_synthetic=True)
            self.assertTrue(st["synthetic"])
            self.assertAlmostEqual(st["portfolio"]["equity_ils"], st["portfolio"]["equity_usd"] * 3.3, delta=0.05)
            self.assertAlmostEqual(st["portfolio"]["equity_ils"], 20000 * (1 - 0.0025), delta=0.05)  # conversion cost
            for day in days[1:20]:
                book.step(sp, now=at_close(day), log=lambda *a: None)
            # reload from disk and continue: identical to never having stopped
            b2 = PaperBook(ws, "swing").load()
            for day in days[20:]:
                b2.step(sp, now=at_close(day), log=lambda *a: None)
            ref = PaperBook(ws, "swing")
            ref.dir = os.path.join(d, "paper", "ref")
            ref.create(sp, syms, now=at_close(days[0]), allow_synthetic=True)
            for day in days[1:]:
                ref.step(sp, now=at_close(day), log=lambda *a: None)
            self.assertEqual([t["entry_time"] for t in b2.engine.trades], [t["entry_time"] for t in ref.engine.trades])
            self.assertEqual(b2.status()["portfolio"]["equity_usd"], ref.status()["portfolio"]["equity_usd"])
            self.assertTrue(os.path.exists(os.path.join(d, "paper", "swing", "status.json")))
            # stepping again at the same time processes nothing new
            self.assertEqual(b2.step(sp, now=at_close(days[-1]), log=lambda *a: None)["bars"], 0)

    def test_paper_kill_switch_and_day_mode(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Workspace(d)
            ws.init()
            ws.config["risk"]["day"] = {"min_avg_dollar_volume": 0}
            ws.config["fx"]["source"] = "fixed"
            sp = SyntheticProvider(seed=9)
            days = list(cal.trading_days(date(2025, 10, 1), date(2025, 10, 31)))
            book = PaperBook(ws, "day")
            book.create(sp, ["AAPL", "MSFT", "NVDA", "AMD", "META", "JPM"], now=at_close(days[0]), allow_synthetic=True)
            for day in days[1:12]:
                book.step(sp, now=at_close(day), log=lambda *a: None)
            self.assertTrue(all(t["day_trade"] for t in book.engine.trades))
            self.assertEqual(book.status()["portfolio"]["positions"], [])     # never overnight
            open(ws.kill_switch, "w").close()
            n_before = len(book.engine.trades)
            for day in days[12:]:
                book.step(sp, now=at_close(day), log=lambda *a: None)
            self.assertEqual(len(book.engine.trades), n_before)                 # no new trades with kill switch
            self.assertTrue(book.status()["kill_switch"])


class TestUiServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ws = Workspace(cls.tmp.name)
        cls.ws.init()
        cls.calls = []
        actions = dict(scan=lambda m: cls.calls.append(("scan", m)) or {"opportunities": 0},
                       alert=lambda k, t, b: cls.calls.append(("alert", k)) or True,
                       paper_step=lambda m: cls.calls.append(("step", m)) or {"bars": 0})
        cls.httpd = serve(cls.ws, actions, "127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.tok = cls.ws.config["ui"]["token"]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.tmp.cleanup()

    def req(self, path, body=None, token=True):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="POST" if body is not None else "GET",
                                   data=json.dumps(body).encode() if body is not None else None,
                                   headers={"X-Token": self.tok} if token else {})
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                raw = resp.read()
                return resp.status, (json.loads(raw) if "json" in resp.headers.get("Content-Type", "") else raw)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_index_public_api_protected(self):
        code, body = self.req("/", token=False)
        self.assertEqual(code, 200)
        self.assertIn('dir="rtl"'.encode(), body)
        self.assertEqual(self.req("/api/overview", token=False)[0], 401)
        code, ov = self.req("/api/overview")
        self.assertEqual(code, 200)
        self.assertEqual(ov["budget"]["limit_ils"], 200)
        self.assertFalse(ov["synthetic_anywhere"])

    def test_kill_switch_toggle(self):
        self.assertEqual(self.req("/api/kill", {"on": True})[1]["kill_switch"], True)
        self.assertTrue(os.path.exists(self.ws.kill_switch))
        self.assertTrue(self.req("/api/overview")[1]["kill_switch"])
        self.req("/api/kill", {"on": False})
        self.assertFalse(os.path.exists(self.ws.kill_switch))

    def test_settings_validation(self):
        code, s = self.req("/api/settings", {"risk": {"swing": {"max_positions": 6, "evil": 1}}})
        self.assertEqual(code, 200)
        self.assertEqual(s["risk"]["swing"]["max_positions"], 6)
        self.assertNotIn("evil", Workspace(self.tmp.name).config["risk"]["swing"])
        code, _ = self.req("/api/settings", {"risk": {"swing": {"risk_per_trade_pct": 5}}})
        self.assertEqual(code, 500)    # rejected by validation

    def test_jobs_and_traversal(self):
        code, j = self.req("/api/scan/swing/run", {})
        self.assertEqual(code, 202)
        import time
        for _ in range(20):
            jobs = self.req("/api/jobs")[1]
            if jobs and jobs[-1]["state"] != "running":
                break
            time.sleep(0.1)
        self.assertIn(("scan", "swing"), self.calls)
        self.assertEqual(self.req("/reports/../config.json")[0], 404)
        self.assertEqual(self.req("/api/paper/swing")[1], {"exists": False})


if __name__ == "__main__":
    unittest.main()
