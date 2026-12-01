"""Hebrew mobile-first management UI: a small local web server (stdlib only).

Run on your PC:  python -m tradinglab ui     then open the printed URL on your phone (same Wi-Fi).
All /api calls need the workspace token (printed at start, stored in config.json).
"""
from __future__ import annotations

import json
import mimetypes
import os
import threading
import traceback
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Optional
from urllib.parse import parse_qs, unquote, urlparse

from ..backtest.research import load_evidence
from ..config import Workspace
from ..news.analyzer import load_cached
from ..strategies import STRATEGIES

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
RISK_EDITABLE = {"risk_per_trade_pct", "max_position_pct", "max_positions", "daily_loss_limit_pct",
                 "weekly_loss_limit_pct", "max_drawdown_halt_pct", "max_consecutive_losses", "max_trades_per_day",
                 "min_price", "min_avg_dollar_volume", "earnings_blackout", "block_high_news_risk"}


class Jobs:
    def __init__(self):
        self.jobs: Dict[str, dict] = {}
        self.lock = threading.Lock()

    def start(self, name: str, fn: Callable[[], object]) -> str:
        with self.lock:
            for j in self.jobs.values():
                if j["name"] == name and j["state"] == "running":
                    return j["id"]
            jid = uuid.uuid4().hex[:8]
            self.jobs[jid] = dict(id=jid, name=name, state="running", started=datetime.now().isoformat(timespec="seconds"))

        def run():
            try:
                res = fn()
                self.jobs[jid].update(state="done", result=res if isinstance(res, (dict, list, str, int)) else None)
            except Exception as e:  # report to UI, keep server alive
                self.jobs[jid].update(state="error", error=f"{type(e).__name__}: {e}",
                                      trace=traceback.format_exc()[-800:])
            self.jobs[jid]["finished"] = datetime.now().isoformat(timespec="seconds")
        threading.Thread(target=run, daemon=True).start()
        return jid


def _read_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return None   # half-written / corrupt file: treat as missing rather than break the page


def make_handler(ws: Workspace, actions: Dict[str, Callable], jobs: Jobs):
    token = ws.config["ui"].get("token")

    class H(BaseHTTPRequestHandler):
        server_version = "TradingLab/0.4"

        def log_message(self, fmt, *args):
            pass

        # -------------------------------------------------- plumbing
        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _authed(self, q) -> bool:
            if not token:
                return True
            got = self.headers.get("X-Token") or (q.get("token") or [None])[0]
            return got == token

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("body too large")
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        # -------------------------------------------------- routes
        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            path = u.path.rstrip("/") or "/"
            if path in ("/", "/index.html"):
                with open(os.path.join(STATIC, "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/manifest.webmanifest":
                with open(os.path.join(STATIC, "manifest.webmanifest"), "rb") as f:
                    return self._send(200, f.read(), "application/manifest+json")
            if not self._authed(q):
                return self._send(401, dict(error="unauthorized"))
            try:
                return self._get(path, q)
            except Exception as e:
                return self._send(500, dict(error=f"{type(e).__name__}: {e}"))

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._authed(q):
                return self._send(401, dict(error="unauthorized"))
            try:
                return self._post(u.path.rstrip("/"), self._body())
            except Exception as e:
                return self._send(500, dict(error=f"{type(e).__name__}: {e}"))

        def _get(self, path, q):
            parts = [unquote(p) for p in path.strip("/").split("/")]
            if path == "/api/overview":
                return self._send(200, overview(ws))
            if parts[:2] == ["api", "paper"] and len(parts) == 3:
                return self._send(200, _read_json(os.path.join(ws.home, "paper", parts[2], "status.json"))
                                  or dict(exists=False))
            if parts[:2] == ["api", "scan"] and len(parts) == 3:
                return self._send(200, _read_json(os.path.join(ws.home, "scans", f"latest_{parts[2]}.json"))
                                  or dict(opportunities=[], missing=True))
            if parts[:2] == ["api", "evidence"] and len(parts) == 3:
                return self._send(200, load_evidence(os.path.join(ws.home, f"evidence_{parts[2]}.json"))
                                  or dict(missing=True))
            if parts[:2] == ["api", "news"] and len(parts) == 3:
                sym = parts[2].upper()
                rep = load_cached(os.path.join(ws.home, "news"), sym)
                if rep is None and "news" in actions:
                    jid = jobs.start(f"news:{sym}", lambda: actions["news"](sym))
                    return self._send(202, dict(job=jid))
                return self._send(200, rep.__dict__ if rep else dict(missing=True))
            if path == "/api/reports":
                return self._send(200, list_reports(ws))
            if path == "/api/settings":
                return self._send(200, settings_view(ws))
            if path == "/api/strategies":
                return self._send(200, {n: dict(kind=c.kind, title_he=c.title_he, params=c.params)
                                        for n, c in STRATEGIES.items() if not n.startswith("script")})
            if path == "/api/jobs":
                return self._send(200, list(jobs.jobs.values())[-30:])
            if parts[0] == "reports" and len(parts) >= 2:
                base = os.path.realpath(os.path.join(ws.home, "reports"))
                fp = os.path.realpath(os.path.join(base, *parts[1:]))
                if not fp.startswith(base + os.sep) or not os.path.isfile(fp):
                    return self._send(404, dict(error="not found"))
                with open(fp, "rb") as f:
                    return self._send(200, f.read(), mimetypes.guess_type(fp)[0] or "application/octet-stream")
            return self._send(404, dict(error="not found"))

        def _post(self, path, body):
            parts = path.strip("/").split("/")
            if path == "/api/kill":
                on = bool(body.get("on"))
                if on:
                    with open(ws.kill_switch, "w", encoding="utf-8") as f:
                        f.write(datetime.now().isoformat())
                elif os.path.exists(ws.kill_switch):
                    os.remove(ws.kill_switch)
                if "alert" in actions:
                    actions["alert"]("kill", "מתג חירום", "הופעל — כל הפוזיציות ייסגרו בבר הבא" if on else "כובה")
                return self._send(200, dict(kill_switch=on))
            if path == "/api/settings":
                return self._send(200, update_settings(ws, body))
            if parts[:2] == ["api", "paper"] and len(parts) == 4 and parts[3] in ("step", "reset_halt", "create"):
                mode, act = parts[2], parts[3]
                key = f"paper_{act}"
                if key not in actions:
                    return self._send(400, dict(error=f"{key} unavailable"))
                return self._send(202, dict(job=jobs.start(f"{key}:{mode}", lambda: actions[key](mode))))
            if parts[:2] == ["api", "scan"] and len(parts) == 4 and parts[3] == "run":
                return self._send(202, dict(job=jobs.start(f"scan:{parts[2]}", lambda: actions["scan"](parts[2]))))
            if path == "/api/alerts/test":
                ok = actions["alert"]("test", "Trading Lab", "בדיקת התראה ✅ " + datetime.now().strftime("%H:%M:%S"))
                return self._send(200, dict(sent=bool(ok)))
            return self._send(404, dict(error="not found"))
    return H


def overview(ws: Workspace) -> dict:
    out = dict(version="0.4", now=datetime.now(timezone.utc).isoformat(), kill_switch=os.path.exists(ws.kill_switch),
               budget=ws.budget(), books={}, scans={}, evidence={})
    for mode in ("swing", "day"):
        st = _read_json(os.path.join(ws.home, "paper", mode, "status.json"))
        if st and st.get("exists"):
            pf = st.get("portfolio") or {}
            out["books"][mode] = dict(synthetic=st.get("synthetic"), equity_ils=pf.get("equity_ils"),
                                      start_ils=st.get("start_ils"), positions=len(pf.get("positions") or []),
                                      cash_settled_usd=pf.get("cash_settled_usd"),
                                      cash_unsettled_usd=pf.get("cash_unsettled_usd"),
                                      last_step=st.get("last_step"), last_bar=st.get("last_bar"),
                                      halted=(st.get("risk") or {}).get("halted"), trades=len(st.get("trades") or []),
                                      daily_equity=st.get("daily_equity"), sources=st.get("sources"))
        sc = _read_json(os.path.join(ws.home, "scans", f"latest_{mode}.json"))
        if sc:
            out["scans"][mode] = dict(created=sc.get("created"), count=len(sc.get("opportunities", [])),
                                      synthetic=sc.get("synthetic"), top=sc.get("opportunities", [])[:3])
        ev = load_evidence(os.path.join(ws.home, f"evidence_{mode}.json"))
        if ev:
            out["evidence"][mode] = dict(created=ev.get("created"), synthetic=ev.get("synthetic"),
                                         proven=[n for n, s in ev["strategies"].items()
                                                 if s["evidence"]["grade"] == "positive"],
                                         tested=len(ev["strategies"]))
    out["synthetic_anywhere"] = any(b.get("synthetic") for b in out["books"].values()) or any(
        s.get("synthetic") for s in out["scans"].values()) or any(e.get("synthetic") for e in out["evidence"].values())
    return out


def list_reports(ws: Workspace):
    base = os.path.join(ws.home, "reports")
    out = []
    if os.path.isdir(base):
        for d in sorted(os.listdir(base), reverse=True):
            s = _read_json(os.path.join(base, d, "summary.json"))
            if s:
                st = s.get("stats", {})
                out.append(dict(name=d, url=f"/reports/{d}/report.html", synthetic=s.get("synthetic"),
                                mode=st.get("mode"), return_pct=st.get("return_pct"), trades=st.get("trades"),
                                grade=(st.get("evidence") or {}).get("grade_he"), start=s.get("start"), end=s.get("end")))
    return out


def settings_view(ws: Workspace):
    c = ws.config
    a = dict(c["alerts"])
    if a.get("telegram_token"):
        a["telegram_token"] = "••••" + a["telegram_token"][-4:]
    return dict(risk={m: {k: v for k, v in ws.risk(m).__dict__.items() if k in RISK_EDITABLE} for m in ("swing", "day")},
                alerts=a, providers=c["providers"], commission=c["commission"], costs=c["costs"],
                start_ils=c["start_ils"], account=c["account"], budget=ws.budget())


def update_settings(ws: Workspace, body: dict) -> dict:
    c = ws.config
    for mode, vals in (body.get("risk") or {}).items():
        if mode not in ("swing", "day"):
            continue
        cur = dict(c["risk"].get(mode) or {})
        for k, v in vals.items():
            if k in RISK_EDITABLE:
                cur[k] = v
        c["risk"][mode] = cur
        ws.risk(mode)  # validate (raises on bad values)
    for k in ("ntfy_topic", "ntfy_server", "telegram_chat_id", "min_priority", "quiet_hours"):
        if k in (body.get("alerts") or {}):
            c["alerts"][k] = body["alerts"][k]
    tok = (body.get("alerts") or {}).get("telegram_token")
    if tok and not str(tok).startswith("••••"):
        c["alerts"]["telegram_token"] = tok
    ws.save()
    return settings_view(ws)


def serve(ws: Workspace, actions: Dict[str, Callable], host: str = "0.0.0.0", port: Optional[int] = None):
    jobs = Jobs()
    httpd = ThreadingHTTPServer((host, port if port is not None else ws.config["ui"]["port"]),
                                make_handler(ws, actions, jobs))
    httpd.jobs = jobs
    return httpd
