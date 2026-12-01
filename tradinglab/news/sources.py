"""Free news / official-filing sources: SEC EDGAR, RSS feeds, Finnhub (free key, optional)."""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET_xml
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional
from urllib.parse import quote_plus

from ..data.http import HttpClient, HttpError

UTC = timezone.utc


class SourceError(Exception):
    pass


@dataclass
class Filing:
    symbol: str
    form: str
    filed: date
    accepted: Optional[str]
    items: List[str]
    description: str
    url: str


@dataclass
class Headline:
    symbol: str
    time: datetime
    title: str
    source: str
    url: str
    summary: str = ""


# ------------------------------------------------------------------ SEC EDGAR
EIGHT_K_ITEMS = {
    "1.01": ("הסכם מהותי", "material_agreement", 0),
    "1.02": ("סיום הסכם מהותי", "agreement_terminated", -1),
    "1.03": ("פשיטת רגל / כינוס", "bankruptcy", -3),
    "2.01": ("השלמת רכישה/מכירה", "acquisition_done", 0),
    "2.02": ("דוחות כספיים / תוצאות", "earnings", 0),
    "2.03": ("התחייבות פיננסית ישירה", "new_debt", -1),
    "2.05": ("עלויות יציאה / פיטורים", "restructuring", -1),
    "2.06": ("ירידת ערך מהותית", "impairment", -2),
    "3.01": ("הודעת מחיקה מהמסחר", "delisting", -3),
    "3.02": ("מכירת מניות לא רשומה", "unregistered_sale", -1),
    "4.01": ("החלפת רואה חשבון", "auditor_change", -1),
    "4.02": ("אי-הסתמכות על דוחות (Restatement)", "restatement", -3),
    "5.02": ("שינוי בהנהלה / דירקטוריון", "leadership_change", -1),
    "7.01": ("Regulation FD", "reg_fd", 0),
    "8.01": ("אירוע אחר", "other_event", 0),
}
DILUTION_FORMS = {"S-1", "S-3", "S-1/A", "S-3/A", "424B1", "424B2", "424B3", "424B4", "424B5", "F-1", "F-3"}


class EdgarClient:
    """https://www.sec.gov/edgar — free, needs a descriptive User-Agent with contact email, <=10 req/s."""

    def __init__(self, http: Optional[HttpClient] = None, user_agent: Optional[str] = None):
        ua = user_agent or os.environ.get("SEC_USER_AGENT") or "TradingLab research (set SEC_USER_AGENT to 'Name email')"
        self.http = http or HttpClient(user_agent=ua)
        self.hdr = {"User-Agent": ua}   # SEC requires a descriptive UA even when a shared client is passed in
        self._ciks: Optional[Dict[str, int]] = None

    def cik_map(self) -> Dict[str, int]:
        if self._ciks is None:
            try:
                js = self.http.get_json("https://www.sec.gov/files/company_tickers.json", headers=self.hdr, ttl=7 * 86400)
            except HttpError as e:
                raise SourceError(f"edgar tickers: {e}")
            self._ciks = {v["ticker"].upper(): int(v["cik_str"]) for v in js.values()}
        return self._ciks

    def cik(self, symbol: str) -> Optional[int]:
        m = self.cik_map()
        return m.get(symbol.upper()) or m.get(symbol.upper().replace("-", "."))

    def filings(self, symbol: str, since: Optional[date] = None) -> List[Filing]:
        cik = self.cik(symbol)
        if cik is None:
            return []  # ETFs / foreign filers without CIK in the map
        try:
            js = self.http.get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers=self.hdr, ttl=3600)
        except HttpError as e:
            raise SourceError(f"edgar submissions {symbol}: {e}")
        return self.parse_submissions(symbol, cik, js, since)

    @staticmethod
    def parse_submissions(symbol: str, cik: int, js: dict, since: Optional[date] = None) -> List[Filing]:
        r = js.get("filings", {}).get("recent", {})
        out = []
        for i, form in enumerate(r.get("form", [])):
            filed = date.fromisoformat(r["filingDate"][i])
            if since and filed < since:
                continue
            acc = r["accessionNumber"][i]
            doc = (r.get("primaryDocument") or [""] * (i + 1))[i]
            items = [x.strip() for x in ((r.get("items") or [""] * (i + 1))[i] or "").split(",") if x.strip()]
            out.append(Filing(symbol.upper(), form, filed, (r.get("acceptanceDateTime") or [None] * (i + 1))[i],
                              items, (r.get("primaryDocDescription") or [""] * (i + 1))[i] or "",
                              f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"))
        return out


# ------------------------------------------------------------------ RSS
def parse_rss(symbol: str, xml_bytes: bytes, source: str) -> List[Headline]:
    try:
        root = ET_xml.fromstring(xml_bytes)
    except ET_xml.ParseError as e:
        raise SourceError(f"rss parse: {e}")
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        if not title:
            continue
        pub = it.findtext("pubDate")
        try:
            t = parsedate_to_datetime(pub) if pub else None
            if t and t.tzinfo is None:
                t = t.replace(tzinfo=UTC)
        except (TypeError, ValueError):
            t = None
        out.append(Headline(symbol.upper(), t or datetime.now(UTC), title, source,
                            (it.findtext("link") or "").strip(), (it.findtext("description") or "").strip()[:500]))
    return out


RSS_FEEDS = {
    "yahoo": "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US",
    "google": "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en",
}


class RssClient:
    def __init__(self, http: Optional[HttpClient] = None, feeds: Optional[List[str]] = None):
        self.http = http or HttpClient(user_agent="Mozilla/5.0 TradingLab/0.4")
        self.feeds = feeds or ["yahoo", "google"]

    def headlines(self, symbol: str) -> List[Headline]:
        out, errs = [], []
        for name in self.feeds:
            url = RSS_FEEDS[name].format(symbol=symbol.upper(), q=quote_plus(f"{symbol.upper()} stock"))
            try:
                out += parse_rss(symbol, self.http.get(url, ttl=900), name)
            except (HttpError, SourceError) as e:
                errs.append(f"{name}: {e}")
        if not out and errs:
            raise SourceError("; ".join(errs))
        return out


# ------------------------------------------------------------------ Finnhub (free API key)
class FinnhubClient:
    def __init__(self, key: Optional[str] = None, http: Optional[HttpClient] = None):
        self.key = key or os.environ.get("FINNHUB_API_KEY")
        self.http = http or HttpClient()

    def available(self):
        return bool(self.key)

    def _get(self, path: str):
        if not self.key:
            raise SourceError("finnhub: set FINNHUB_API_KEY (free)")
        try:
            return self.http.get_json(f"https://finnhub.io/api/v1/{path}&token={self.key}", ttl=3600)
        except HttpError as e:
            raise SourceError(f"finnhub: {e}")

    def earnings(self, symbol: str, start: date, end: date) -> List[dict]:
        js = self._get(f"calendar/earnings?from={start}&to={end}&symbol={symbol.upper()}")
        return [dict(date=date.fromisoformat(e["date"]), hour=e.get("hour", ""), symbol=e.get("symbol"))
                for e in js.get("earningsCalendar", []) if e.get("date")]

    def company_news(self, symbol: str, start: date, end: date) -> List[Headline]:
        js = self._get(f"company-news?symbol={symbol.upper()}&from={start}&to={end}")
        return [Headline(symbol.upper(), datetime.fromtimestamp(n["datetime"], UTC), n.get("headline", ""),
                         f"finnhub:{n.get('source', '')}", n.get("url", ""), (n.get("summary") or "")[:500])
                for n in js if n.get("headline")]
