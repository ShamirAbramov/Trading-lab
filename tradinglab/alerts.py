"""Phone alerts: ntfy (free, no account — install the ntfy app and subscribe to your topic) and
Telegram bot (free). Plus a local log. Deduplication, priority threshold, quiet hours."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from typing import Callable, List, Optional

from .data.http import HttpClient, HttpError

PRIORITY = {"halt": 5, "kill": 5, "data_warning": 4, "entry": 4, "exit": 4, "signal": 3, "rejected": 2,
            "settlement": 1, "start": 2, "scan": 3, "summary": 3, "test": 3}
TAGS = {"entry": ["chart_with_upwards_trend"], "exit": ["moneybag"], "halt": ["rotating_light"],
        "signal": ["bell"], "data_warning": ["warning"], "scan": ["mag"], "test": ["white_check_mark"]}


class Notifier:
    name = "base"

    def send(self, title: str, body: str, priority: int = 3, tags: Optional[List[str]] = None) -> None:
        raise NotImplementedError


class NtfyNotifier(Notifier):
    name = "ntfy"

    def __init__(self, topic: str, server: str = "https://ntfy.sh", http: Optional[HttpClient] = None):
        if not topic or len(topic) < 8:
            raise ValueError("ntfy topic must be long and hard to guess (it acts as a password)")
        self.topic, self.server, self.http = topic, server.rstrip("/"), http or HttpClient()

    def send(self, title, body, priority=3, tags=None):
        # JSON publishing supports UTF-8 (Hebrew) titles; header-based publishing does not
        self.http.post_json(self.server + "/", dict(topic=self.topic, title=title, message=body,
                                                    priority=max(1, min(5, priority)), tags=tags or []))


class TelegramNotifier(Notifier):
    name = "telegram"

    def __init__(self, token: str, chat_id: str, http: Optional[HttpClient] = None):
        if not token or not chat_id:
            raise ValueError("telegram needs token and chat_id")
        self.token, self.chat_id, self.http = token, str(chat_id), http or HttpClient()

    def send(self, title, body, priority=3, tags=None):
        self.http.post_json(f"https://api.telegram.org/bot{self.token}/sendMessage",
                            dict(chat_id=self.chat_id, text=f"{title}\n{body}",
                                 disable_notification=priority < 4))


class FileNotifier(Notifier):
    name = "file"

    def __init__(self, path: str):
        self.path = path

    def send(self, title, body, priority=3, tags=None):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(time=datetime.now().isoformat(timespec="seconds"), title=title, body=body,
                                    priority=priority), ensure_ascii=False) + "\n")


class AlertHub:
    def __init__(self, notifiers: List[Notifier], min_priority: int = 3, quiet_hours=(23, 7),
                 state_path: Optional[str] = None, now: Callable[[], datetime] = datetime.now):
        self.notifiers, self.min_priority, self.quiet = notifiers, min_priority, quiet_hours
        self.state_path, self.now = state_path, now
        self.sent = set()
        if state_path and os.path.exists(state_path):
            with open(state_path, encoding="utf-8") as f:
                self.sent = set(json.load(f))
        self.errors: List[str] = []

    def _quiet(self) -> bool:
        if not self.quiet:
            return False
        a, b = self.quiet
        h = self.now().hour
        return (a <= h or h < b) if a > b else (a <= h < b)

    def notify(self, kind: str, title: str, body: str, key: Optional[str] = None, priority: Optional[int] = None) -> bool:
        pr = priority if priority is not None else PRIORITY.get(kind, 3)
        k = key or hashlib.sha1(f"{kind}|{title}|{body}".encode()).hexdigest()
        if k in self.sent:
            return False
        phone_ok = pr >= self.min_priority and not (self._quiet() and pr < 5)
        ok = False
        for n in self.notifiers:
            if not phone_ok and not isinstance(n, FileNotifier):
                continue   # quiet hours / low priority: local log only
            try:
                n.send(title, body, pr, TAGS.get(kind))
                ok = True
            except (HttpError, OSError) as e:
                self.errors.append(f"{n.name}: {e}")
        self.sent.add(k)
        self._save()
        return ok and (phone_ok or len(self.notifiers) == 1)

    def from_events(self, events: List[dict], prefix: str = "") -> int:
        n = 0
        for ev in events:
            title = f"{prefix}{ev.get('symbol') or 'Trading Lab'}"
            key = f"{ev.get('time')}|{ev.get('kind')}|{ev.get('symbol')}|{ev.get('message')}"
            n += self.notify(ev["kind"], title, ev["message"], key=key)
        return n

    def _save(self):
        if self.state_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
            with open(self.state_path, "w", encoding="utf-8") as f:
                json.dump(sorted(self.sent)[-5000:], f)


def hub_from_config(cfg: dict, log_path: str, state_path: Optional[str] = None,
                    http: Optional[HttpClient] = None) -> AlertHub:
    a = cfg.get("alerts", {})
    ns: List[Notifier] = [FileNotifier(log_path)]
    topic = a.get("ntfy_topic") or os.environ.get("NTFY_TOPIC")
    if topic:
        ns.append(NtfyNotifier(topic, a.get("ntfy_server") or "https://ntfy.sh", http))
    tok = a.get("telegram_token") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = a.get("telegram_chat_id") or os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        ns.append(TelegramNotifier(tok, chat, http))
    qh = a.get("quiet_hours")
    return AlertHub(ns, a.get("min_priority", 3), tuple(qh) if qh else None, state_path)
