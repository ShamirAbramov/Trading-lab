"""Phone alerts: ntfy (free, no account — install the ntfy app and subscribe to your topic) and
Telegram bot (free). Plus a local log. Deduplication, priority threshold, quiet hours."""
from __future__ import annotations

import hashlib
import time
import json
import os
import sys
from datetime import datetime, timezone
from typing import Callable, List, Optional

from .core.io import locked, read_json, write_json
from .data.http import HttpClient, HttpError


def _israel_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Jerusalem"))
    except Exception:
        from datetime import timedelta, timezone
        return datetime.now(timezone(timedelta(hours=2)))

PRIORITY = {"halt": 5, "kill": 5, "shock": 5, "regime": 4, "data_warning": 4, "entry": 4, "exit": 4, "signal": 3, "rejected": 2,
            "settlement": 1, "start": 2, "scan": 3, "summary": 3, "test": 3}
TAGS = {"entry": ["chart_with_upwards_trend"], "exit": ["moneybag"], "halt": ["rotating_light"], "shock": ["rotating_light"], "regime": ["warning"],
        "signal": ["bell"], "data_warning": ["warning"], "scan": ["mag"], "test": ["white_check_mark"]}


SITE = "https://shamirabramov.github.io/Trading-lab/"
# The phone is for things to ACT on. Only these kinds reach it by themselves; anything else (unproven strategies,
# paper-book chatter, scan lists) goes to the log and the app, unless the caller passes phone=True.
PHONE_KINDS = {"halt", "kill", "shock", "test"}


class Notifier:
    name = "base"

    def send(self, title: str, body: str, priority: int = 3, tags: Optional[List[str]] = None,
             extras: Optional[dict] = None) -> None:
        raise NotImplementedError


class NtfyNotifier(Notifier):
    name = "ntfy"

    def __init__(self, topic: str, server: str = "https://ntfy.sh", http: Optional[HttpClient] = None):
        if not topic or len(topic) < 8:
            raise ValueError("ntfy topic must be long and hard to guess (it acts as a password)")
        self.topic, self.server, self.http = topic, server.rstrip("/"), http or HttpClient()

    def send(self, title, body, priority=3, tags=None, extras=None):
        # JSON publishing supports UTF-8 (Hebrew) titles; header-based publishing does not
        msg = dict(topic=self.topic, title=title, message=body, priority=max(1, min(5, priority)), tags=tags or [])
        ex = extras or {}
        msg["click"] = ex.get("click") or SITE                     # tapping the alert opens the app
        if ex.get("actions"):                                      # up to 3 buttons under the alert
            msg["actions"] = [dict(action="view", label=a["label"], url=a["url"], clear=True) for a in ex["actions"][:3]]
        self.http.post_json(self.server + "/", msg)


class TelegramNotifier(Notifier):
    name = "telegram"

    def __init__(self, token: str, chat_id: str, http: Optional[HttpClient] = None):
        if not token or not chat_id:
            raise ValueError("telegram needs token and chat_id")
        self.token, self.chat_id, self.http = token, str(chat_id), http or HttpClient()

    def send(self, title, body, priority=3, tags=None, extras=None):
        link = (extras or {}).get("click")
        body = body + (f"\n{link}" if link else "")
        self.http.post_json(f"https://api.telegram.org/bot{self.token}/sendMessage",
                            dict(chat_id=self.chat_id, text=f"{title}\n{body}",
                                 disable_notification=priority < 4))


class FileNotifier(Notifier):
    name = "file"

    def __init__(self, path: str):
        self.path = path
        self.phone = None          # set by AlertHub: did this alert also go to the phone?
        self.error = None          # set by AlertHub: why a phone channel failed (None = no failure)

    def send(self, title, body, priority=3, tags=None, extras=None):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        rec = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), title=title, body=body, priority=priority)
        if self.phone is not None:
            rec["phone"] = self.phone
        if self.error:
            rec["phone_error"] = self.error
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class AlertHub:
    def __init__(self, notifiers: List[Notifier], min_priority: int = 3, quiet_hours=(23, 7),
                 state_path: Optional[str] = None, now: Callable[[], datetime] = _israel_now):
        self.notifiers, self.min_priority, self.quiet = notifiers, min_priority, quiet_hours
        self.state_path, self.now = state_path, now
        raw = read_json(state_path, {}) if state_path else {}
        self.sent = {k: 0 for k in raw} if isinstance(raw, list) else dict(raw or {})
        self.errors: List[str] = []

    def _quiet(self) -> bool:
        if not self.quiet:
            return False
        a, b = self.quiet
        h = self.now().hour
        return (a <= h or h < b) if a > b else (a <= h < b)

    def notify(self, kind: str, title: str, body: str, key: Optional[str] = None, priority: Optional[int] = None,
               tags: Optional[List[str]] = None, extras: Optional[dict] = None, phone: Optional[bool] = None) -> bool:
        pr = priority if priority is not None else PRIORITY.get(kind, 3)
        wanted = phone if phone is not None else kind in PHONE_KINDS
        k = key or hashlib.sha1(f"{kind}|{title}|{body}".encode()).hexdigest()
        if k in self.sent:
            return False
        if self.state_path:                          # sent meanwhile by the other cloud process?
            disk = read_json(self.state_path, {}) or {}
            if isinstance(disk, dict) and k in disk:
                self.sent[k] = disk[k]
                return False
        phone_ok = bool(wanted) and pr >= self.min_priority and not (self._quiet() and pr < 4)
        ok = phone_sent = False
        phones = [n for n in self.notifiers if not isinstance(n, FileNotifier)]
        failed = []
        # phone channels first, the local log last: the log (and the app's "sent to phone" list) records whether
        # the phone really got it, instead of only that it was meant to (a failed ntfy call used to look "sent").
        for n in phones + [n for n in self.notifiers if isinstance(n, FileNotifier)]:
            if isinstance(n, FileNotifier):
                n.phone = bool(phone_ok and phones and phone_sent)
                n.error = "; ".join(failed) if failed else None
            elif not phone_ok:
                continue   # quiet hours / low priority: local log only
            try:
                n.send(title, body, pr, tags or TAGS.get(kind), extras)
                ok = True
                phone_sent |= not isinstance(n, FileNotifier)
            except (HttpError, OSError) as e:
                self.errors.append(f"{n.name}: {e}")
                if not isinstance(n, FileNotifier):
                    failed.append(f"{n.name}: {str(e)[:160]}")
                    print(f"ALERT NOT DELIVERED ({n.name}): {title} | {e}", file=sys.stderr)
        if phone_sent or not phones or not phone_ok:
            self.sent[k] = time.time()   # delivered, deliberately suppressed, or no phone channel configured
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
            with locked(self.state_path):            # another process (watch / scan) may have saved meanwhile: merge
                disk = read_json(self.state_path, {}) or {}
                if isinstance(disk, dict):
                    for k, v in disk.items():
                        self.sent.setdefault(k, v)
                keep = dict(sorted(self.sent.items(), key=lambda kv: kv[1])[-5000:])   # oldest dropped first
                write_json(self.state_path, keep)


def hub_from_config(cfg: dict, log_path: str, state_path: Optional[str] = None,
                    http: Optional[HttpClient] = None) -> AlertHub:
    a = cfg.get("alerts", {})
    ns: List[Notifier] = [FileNotifier(log_path)]
    topic = os.environ.get("NTFY_TOPIC") or a.get("ntfy_topic")
    if topic:
        ns.append(NtfyNotifier(topic, a.get("ntfy_server") or "https://ntfy.sh", http))
    tok = os.environ.get("TELEGRAM_BOT_TOKEN") or a.get("telegram_token")
    chat = os.environ.get("TELEGRAM_CHAT_ID") or a.get("telegram_chat_id")
    if tok and chat:
        ns.append(TelegramNotifier(tok, chat, http))
    qh = a.get("quiet_hours")
    return AlertHub(ns, a.get("min_priority", 3), tuple(qh) if qh else None, state_path)
