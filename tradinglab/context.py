"""Live context: what is happening NOW and in the next days, not what happened in the past.

  * earnings calendar (free, nasdaq.com): who reports in the next trading days, and who reported last night /
    this morning (a real catalyst for today's move);
  * US economic calendar (free, nasdaq.com): CPI, Fed rate decisions, payrolls … days when the whole market jumps;
  * today's headlines per stock (already collected: Yahoo/Google RSS) with a sentiment score.
Every opportunity gets live tags and a small, capped score adjustment. The tags are stored in the live track
record, so we will MEASURE which live context actually helps — nothing here is assumed to work.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional

from .core import calendar as cal

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
     "Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
MAJOR = re.compile(r"\b(CPI|Consumer Price Index|Fed Interest Rate Decision|FOMC|Nonfarm Payrolls|Non-Farm Payrolls|"
                   r"PPI|Producer Price Index|GDP|Retail Sales|PCE|Core PCE|Unemployment Rate|Fed Chair|Powell|"
                   r"ISM Manufacturing|JOLTS)\b", re.I)
MAJOR_HE = [("Fed Interest Rate|FOMC", "החלטת ריבית בארה\"ב"), ("CPI|Consumer Price", "מדד המחירים לצרכן (אינפלציה)"),
            ("Payrolls", "דוח התעסוקה"), ("PPI|Producer Price", "מדד המחירים ליצרן"), ("PCE", "מדד PCE (אינפלציה)"),
            ("GDP", "תוצר (GDP)"), ("Retail Sales", "מכירות קמעונאיות"), ("Unemployment", "שיעור אבטלה"),
            ("Fed Chair|Powell", "נאום יו\"ר הפד"), ("ISM", "מדד ISM"), ("JOLTS", "משרות פנויות (JOLTS)")]


def _trading_days(start: date, n: int) -> List[date]:
    out, d = [], start
    while len(out) < n:
        if cal.is_trading_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def earnings(http, today: date, days: int = 6) -> Dict[str, dict]:
    """{symbol: {date, when, days}} for reports from the previous session through the next `days` sessions."""
    prev = today - timedelta(days=1)
    while not cal.is_trading_day(prev):
        prev -= timedelta(days=1)
    out = {}
    for d in [prev] + _trading_days(today, days):
        try:
            j = json.loads(http.get(f"https://api.nasdaq.com/api/calendar/earnings?date={d}", headers=H, ttl=6 * 3600).decode())
            rows = (j.get("data") or {}).get("rows") or []
        except Exception:
            continue
        for r in rows:
            sym = (r.get("symbol") or "").strip().upper()
            if not sym:
                continue
            when = {"time-pre-market": "pre", "time-after-hours": "after"}.get(r.get("time"), "unknown")
            out[sym] = dict(date=d.isoformat(), when=when, eps_forecast=r.get("epsForecast"))
    return out


def economic(http, today: date) -> List[dict]:
    """Major US economic releases today (time in GMT as given by the source)."""
    try:
        j = json.loads(http.get(f"https://api.nasdaq.com/api/calendar/economicevents?date={today}", headers=H, ttl=3600).decode())
        rows = (j.get("data") or {}).get("rows") or []
    except Exception:
        return []
    out = []
    for r in rows:
        name = r.get("eventName") or ""
        if (r.get("country") or "").lower().startswith("united states") and MAJOR.search(name):
            he = next((h for pat, h in MAJOR_HE if re.search(pat, name, re.I)), name)
            out.append(dict(name=name, he=he, gmt=r.get("gmt"), actual=r.get("actual"), consensus=r.get("consensus"),
                            previous=r.get("previous")))
    return out


def refresh(http, home: str, now: datetime) -> dict:
    """Fetch calendars (cached for hours) into lab/market/context.json."""
    from .core.io import write_json
    today = now.astimezone(cal.ET).date()
    doc = dict(updated=now.isoformat(), day=today.isoformat(), earnings=earnings(http, today), economic=economic(http, today))
    write_json(os.path.join(home, "market", "context.json"), doc, indent=None)
    return doc


def load(home: str) -> Optional[dict]:
    from .core.io import read_json
    return read_json(os.path.join(home, "market", "context.json"), None)


def _sessions_until(today: date, d: date) -> int:
    n, x = 0, today
    while x < d:
        x += timedelta(days=1)
        if cal.is_trading_day(x):
            n += 1
    return n


def news_today(news_fn, sym: str, now: datetime) -> Optional[dict]:
    rep = news_fn(sym) if news_fn else None
    if not rep:
        return None
    since = (now - timedelta(hours=24)).isoformat()
    hl = [h for h in rep.get("headlines") or [] if h.get("time", "") >= since]
    if not hl:
        return dict(n=0)
    s = [h.get("sentiment") or 0 for h in hl]
    return dict(n=len(hl), sentiment=round(sum(s) / len(s), 2), top=hl[0].get("title"))


def apply(opps: List[dict], mode: str, ctx: Optional[dict], news_fn, now: datetime) -> None:
    """Add live tags and a capped score adjustment (max +8 / -20) to every opportunity, in place."""
    if not opps:
        return
    today = now.astimezone(cal.ET).date()
    er = (ctx or {}).get("earnings") or {}
    macro = (ctx or {}).get("economic") or []
    for o in opps:
        tags, adj = [], 0.0
        e = er.get(o["symbol"])
        if e:
            d = date.fromisoformat(e["date"])
            if d < today or (d == today and e["when"] == "pre"):
                tags.append("דיווח רבעוני היום — יש סיבה לתנועה")
                o["live_catalyst"] = "earnings"
                adj += 5 if mode == "day" else 0
            else:
                n = _sessions_until(today, d)
                o["earnings_in"] = n
                tags.append("דוחות היום אחרי הסגירה" if n == 0 else f"דוחות בעוד {n} ימי מסחר")
                if mode == "swing" and n <= 3:
                    adj -= 15                          # holding through a report = a coin flip on the gap
        nt = news_today(news_fn, o["symbol"], now)
        if nt and nt.get("n"):
            o["news_24h"] = nt
            if nt["sentiment"] >= 0.3:
                tags.append("חדשות חיוביות היום")
                adj += 3
            elif nt["sentiment"] <= -0.3:
                tags.append("חדשות שליליות היום")
                adj -= 10
        if macro and mode == "day":
            tags.append("היום: " + ", ".join(sorted({m["he"] for m in macro})) + " — תנודתיות צפויה")
        if tags:
            o["live_tags"] = tags
        if adj:
            adj = max(-20.0, min(8.0, adj))
            o["live_adj"] = adj
            o["score"] = round(max(0.0, min(100.0, o["score"] + adj)), 1)
    opps.sort(key=lambda o: -o["score"])


def earnings_blackout_fn(home: str):
    """For the paper books: True when `sym` reports within the next 2 sessions (or reported this morning)."""
    ctx = load(home) or {}
    er = ctx.get("earnings") or {}

    def fn(sym, d):
        e = er.get(sym)
        if not e:
            return False
        ed = date.fromisoformat(e["date"])
        return d <= ed and _sessions_until(d, ed) <= 1
    return fn
