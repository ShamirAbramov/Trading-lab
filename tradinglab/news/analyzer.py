"""News & official-filings analysis -> per-symbol NewsReport with risk flags.

Point-in-time: `as_of` filters everything published after it, so the same logic can be
used inside backtests without look-ahead.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from typing import Dict, List, Optional

from .sentiment import score
from .sources import (DILUTION_FORMS, EIGHT_K_ITEMS, EdgarClient, Filing, FinnhubClient, Headline,
                      RssClient, SourceError)

UTC = timezone.utc


@dataclass
class NewsReport:
    symbol: str
    as_of: str
    risk_level: str = "unknown"             # low / medium / high / unknown
    risk_score: int = 0                     # negative = worse
    flags: List[dict] = field(default_factory=list)
    earnings_date: Optional[str] = None
    earnings_source: Optional[str] = None   # "confirmed" (calendar) or "estimate"
    sentiment: Optional[float] = None
    headlines: List[dict] = field(default_factory=list)
    filings: List[dict] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    summary_he: str = ""

    def blackout(self, day: date, days_before: int = 2, days_after: int = 1) -> bool:
        if not self.earnings_date:
            return False
        e = date.fromisoformat(self.earnings_date)
        return e - timedelta(days=days_before) <= day <= e + timedelta(days=days_after)


def estimate_next_earnings(filings: List[Filing], as_of: date) -> Optional[date]:
    """Last two 8-K item 2.02 dates -> project ~one quarter ahead. Labeled 'estimate'."""
    d = sorted({f.filed for f in filings if f.form.startswith("8-K") and "2.02" in f.items and f.filed <= as_of})
    if not d:
        return None
    nxt = d[-1] + timedelta(days=91)
    while nxt < as_of - timedelta(days=2):
        nxt += timedelta(days=91)
    return nxt


def analyze(symbol: str, filings: List[Filing], headlines: List[Headline], as_of: datetime,
            confirmed_earnings: Optional[List[date]] = None, lookback_days: int = 30) -> NewsReport:
    as_of_d = as_of.date()
    since = as_of_d - timedelta(days=lookback_days)
    fl = [f for f in filings if since <= f.filed <= as_of_d]
    hl = [h for h in headlines if as_of - timedelta(days=7) <= h.time <= as_of]
    rep = NewsReport(symbol.upper(), as_of.isoformat())
    risk = 0
    for f in fl:
        if f.form.startswith("8-K"):
            for it in f.items:
                if it in EIGHT_K_ITEMS:
                    he, key, w = EIGHT_K_ITEMS[it]
                    rep.flags.append(dict(key=key, he=he, date=f.filed.isoformat(), weight=w, url=f.url))
                    risk += w
        if f.form in DILUTION_FORMS:
            rep.flags.append(dict(key="dilution_risk", he=f"תשקיף/הנפקה ({f.form}) — סיכון דילול",
                                  date=f.filed.isoformat(), weight=-2, url=f.url))
            risk -= 2
        if f.form in ("NT 10-K", "NT 10-Q"):
            rep.flags.append(dict(key="late_filing", he="איחור בהגשת דוח", date=f.filed.isoformat(),
                                  weight=-2, url=f.url))
            risk -= 2
    insiders = sum(1 for f in fl if f.form == "4")
    if insiders:
        rep.flags.append(dict(key="insider_filings", he=f"{insiders} דיווחי בעלי עניין (טופס 4)",
                              date=None, weight=0, url=None))
    upcoming = sorted(d for d in (confirmed_earnings or []) if d >= as_of_d)
    if upcoming:
        rep.earnings_date, rep.earnings_source = upcoming[0].isoformat(), "confirmed"
    else:
        est = estimate_next_earnings(filings, as_of_d)
        if est:
            rep.earnings_date, rep.earnings_source = est.isoformat(), "estimate"
    if rep.earnings_date:
        days = (date.fromisoformat(rep.earnings_date) - as_of_d).days
        if 0 <= days <= 5:
            rep.flags.append(dict(key="earnings_soon", date=rep.earnings_date, weight=-1, url=None,
                                  he=f"דוחות בעוד {days} ימים ({'מאושר' if rep.earnings_source == 'confirmed' else 'הערכה'})"))
            risk -= 1
    scored = []
    for h in sorted(hl, key=lambda x: x.time, reverse=True)[:25]:
        s, hits = score(h.title + " " + h.summary[:200])
        scored.append(s)
        rep.headlines.append(dict(time=h.time.isoformat(), title=h.title, source=h.source, url=h.url,
                                  sentiment=round(s, 2), terms=hits))
    if scored:
        rep.sentiment = round(mean(scored), 3)
        if rep.sentiment <= -0.3:
            risk -= 1
            rep.flags.append(dict(key="negative_news", he="סנטימנט כותרות שלילי", date=None, weight=-1, url=None))
    rep.filings = [dict(form=f.form, filed=f.filed.isoformat(), items=f.items, url=f.url) for f in fl[:20]]
    rep.risk_score = risk
    rep.risk_level = "high" if risk <= -3 else "medium" if risk <= -1 else "low"
    parts = [f["he"] for f in rep.flags if f["weight"] < 0][:3]
    rep.summary_he = "; ".join(parts) if parts else "לא זוהו אירועי סיכון בדיווחים/כותרות"
    return rep


class NewsEngine:
    def __init__(self, edgar: Optional[EdgarClient] = None, rss: Optional[RssClient] = None,
                 finnhub: Optional[FinnhubClient] = None, cache_dir: Optional[str] = None):
        self.edgar, self.rss, self.finnhub, self.cache_dir = edgar, rss, finnhub, cache_dir

    def report(self, symbol: str, as_of: Optional[datetime] = None) -> NewsReport:
        as_of = as_of or datetime.now(UTC)
        errors, filings, heads, conf = [], [], [], None
        if self.edgar:
            try:
                filings = self.edgar.filings(symbol, since=as_of.date() - timedelta(days=400))
            except SourceError as e:
                errors.append(str(e))
        if self.rss:
            try:
                heads += self.rss.headlines(symbol)
            except SourceError as e:
                errors.append(str(e))
        if self.finnhub and self.finnhub.available():
            try:
                conf = [e["date"] for e in self.finnhub.earnings(symbol, as_of.date(), as_of.date() + timedelta(days=60))]
                heads += self.finnhub.company_news(symbol, as_of.date() - timedelta(days=7), as_of.date())
            except SourceError as e:
                errors.append(str(e))
        rep = analyze(symbol, filings, heads, as_of, conf)
        rep.errors = errors
        edgar_failed = bool(self.edgar) and any(str(e).startswith("edgar") for e in errors)
        if errors and not filings and not heads:
            rep.risk_level = "unknown"
            rep.summary_he = "מקורות החדשות לא זמינים כרגע"
        elif edgar_failed and rep.risk_level == "low":
            # headlines alone cannot clear a stock: without SEC filings (8-K, S-1/S-3, NT 10-K...) the risk is UNKNOWN
            rep.risk_level = "unknown"
            rep.summary_he = (rep.summary_he + " · " if rep.summary_he else "") + "דיווחי SEC לא נבדקו (המקור חסם/לא זמין)"
        if self.cache_dir:
            from ..core.io import write_json
            write_json(os.path.join(self.cache_dir, f"{symbol.upper()}.json"), asdict(rep), indent=1)
        return rep


def load_cached(cache_dir: str, symbol: str) -> Optional[NewsReport]:
    from ..core.io import read_json
    d = read_json(os.path.join(cache_dir, f"{symbol.upper()}.json"), None)
    try:
        return NewsReport(**d) if d else None
    except TypeError:
        return None
