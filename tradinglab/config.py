"""Workspace: one folder with config.json + all state (data cache, evidence, scans, paper book, reports)."""
from __future__ import annotations

import json
import os
import secrets
from copy import deepcopy
from dataclasses import fields
from datetime import date, timedelta
from typing import Optional

from .core.costs import CostModel
from .core.fx import FxSeries
from .engine.engine import EngineConfig
from .engine.risk import RiskConfig

DEFAULT_CONFIG = {
    "version": "0.4",
    "start_ils": 20000,
    "account": "cash",
    "providers": ["yahoo", "stooq"],          # order = fallback chain; add "alphavantage" with a free key
    "commission": "ibkr_fixed",
    "costs": {"slippage_bps": 2.0, "stop_slippage_bps": 5.0, "fx_spread_bps": 25.0},
    "fx": {"source": "boi", "fallback": 3.3},
    "universe": None,                         # None = built-in list; or path / comma list
    "risk": {"day": {}, "swing": {}},         # overrides of RiskConfig fields per mode
    "strategies": {"day": None, "swing": None},  # None = all 8
    "alerts": {"ntfy_server": "https://ntfy.sh", "ntfy_topic": None, "telegram_token": None,
               "telegram_chat_id": None, "min_priority": 3, "quiet_hours": None},
    "news": {"sec_user_agent": None, "rss": ["yahoo", "google"]},
    "ui": {"port": 8765, "token": None},
    "budget_ils_month": 200,
    "monthly_costs": [],                      # [{"name":..., "ils": 0, "approved": false}]
}


def _merge(base, over):
    out = deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class Workspace:
    def __init__(self, home: str):
        self.home = os.path.abspath(home)
        self.cfg_path = os.path.join(self.home, "config.json")
        self.config = deepcopy(DEFAULT_CONFIG)
        if os.path.exists(self.cfg_path):
            with open(self.cfg_path, encoding="utf-8") as f:
                self.config = _merge(DEFAULT_CONFIG, json.load(f))

    # paths
    def p(self, *parts) -> str:
        path = os.path.join(self.home, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    @property
    def kill_switch(self) -> str:
        return os.path.join(self.home, "KILL_SWITCH")

    def init(self) -> bool:
        os.makedirs(self.home, exist_ok=True)
        created = not os.path.exists(self.cfg_path)
        if created:
            self.config["ui"]["token"] = secrets.token_urlsafe(12)
            self.save()
        for d in ("cache", "data", "news", "reports", "scans", "paper"):
            os.makedirs(os.path.join(self.home, d), exist_ok=True)
        return created

    def save(self):
        os.makedirs(self.home, exist_ok=True)
        tmp = self.cfg_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.cfg_path)

    # builders
    def risk(self, mode: str) -> RiskConfig:
        r = RiskConfig.for_mode(mode)
        allowed = {f.name for f in fields(RiskConfig)}
        for k, v in (self.config["risk"].get(mode) or {}).items():
            if k in allowed:
                setattr(r, k, v)
        r.validate()
        return r

    def costs(self) -> CostModel:
        c = self.config["costs"]
        return CostModel.preset(self.config["commission"], **{k: v for k, v in c.items()
                                                             if k in {f.name for f in fields(CostModel)}})

    def fx(self, start: Optional[date] = None, end: Optional[date] = None, http=None) -> FxSeries:
        fx = self.config["fx"]
        if fx.get("source") == "boi":
            from .data.fx_boi import fetch_usd_ils
            end = end or date.today()
            return fetch_usd_ils(start or end - timedelta(days=3650), end, http, fallback=fx.get("fallback", 3.7))
        return FxSeries(fixed=fx.get("fallback", 3.7), source=f"fixed {fx.get('fallback', 3.7)} (config)")

    def engine_config(self, mode: str, fx: Optional[FxSeries] = None) -> EngineConfig:
        return EngineConfig(mode=mode, start_ils=self.config["start_ils"], costs=self.costs(),
                            fx=fx or FxSeries(fixed=self.config["fx"].get("fallback", 3.7),
                                              source="fixed (config fallback)"),
                            risk=self.risk(mode), account=self.config["account"],
                            kill_switch_path=self.kill_switch)

    def strategies(self, mode: str):
        """Configured list, else every strategy WITHOUT negative real-data evidence.
        If evidence rejects them all, keep all (observation mode) so live data keeps accumulating."""
        from .strategies import DAY_STRATEGIES, SWING_STRATEGIES
        if self.config["strategies"].get(mode):
            return self.config["strategies"][mode]
        allnames = DAY_STRATEGIES if mode == "day" else SWING_STRATEGIES
        ev = self.evidence(mode)
        if not ev or ev.get("synthetic"):
            keep = list(allnames)
        else:
            keep = [n for n in allnames if (ev["strategies"].get(n) or {}).get("evidence", {}).get("grade") != "negative"]
        bad = set(self.live_disabled(mode))            # failing in live tracking -> switched off automatically
        keep = [n for n in keep if n not in bad] or keep
        return keep or allnames

    def live_disabled(self, mode: str):
        """Strategies whose live signals clearly fail: >= 15 matured, losing on average, win rate < 40%.
        Matured = finished, or (swing) still open but at least 5 days old, marked to market — swing signals run up
        to 20 sessions, so waiting for them all to finish would keep a losing strategy trading for a month."""
        try:
            from datetime import datetime, timezone
            from . import tracking
            recs = tracking.load(self.home, mode)
        except Exception:
            return []
        now = datetime.now(timezone.utc)
        by = {}
        for r in recs:
            if r.get("status") == "closed" and r.get("ret_final") is not None:
                v = r["ret_final"]
            elif mode == "swing" and r.get("ret_now") is not None and r.get("entry_time"):
                try:
                    age = (now - datetime.fromisoformat(r["entry_time"])).days
                except ValueError:
                    continue
                if age < 5:
                    continue
                v = r["ret_now"]
            else:
                continue
            by.setdefault(r["strategy"], []).append(v)
        return [k for k, v in by.items()
                if len(v) >= 15 and sum(v) / len(v) < 0 and 100 * sum(x > 0 for x in v) / len(v) < 40]

    def evidence(self, mode: str):
        p = os.path.join(self.home, f"evidence_{mode}.json")
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def budget(self) -> dict:
        items = self.config.get("monthly_costs") or []
        used = sum(i.get("ils", 0) for i in items if i.get("approved"))
        return dict(limit_ils=self.config["budget_ils_month"], committed_ils=used,
                    remaining_ils=self.config["budget_ils_month"] - used, items=items,
                    note="כל מקורות הנתונים וההתראות שבשימוש הם חינמיים. אין רכישה ללא אישור.")
