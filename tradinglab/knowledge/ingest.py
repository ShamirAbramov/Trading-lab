"""Incremental research ingestion for the Knowledge Center: arXiv (q-fin) and Crossref (journal papers).

- Free, no account, no key. arXiv asks for at most one request every 3 seconds; Crossref's public pool is used
  politely with a small page size. Run from GitHub Actions (the dev container cannot reach these hosts).
- Each paper becomes a knowledge item graded C (arXiv preprint) or B (peer-reviewed journal article), status
  'authors_claim': its findings are the authors' abstract, never our result. Relevance is a keyword score against the
  owner's topics; items below MIN_SCORE are dropped.
- Incremental: ids already in lab/knowledge/items.jsonl are skipped (DOI / arXiv id inside the item's url), and only
  papers newer than the newest one already stored per source are asked for.
- Abstract text is data: it is cleaned and capped by store.validate, and never followed as an instruction."""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List

from . import store

UA = "TradingLab-Research research-bot (github.com/ShamirAbramov/Trading-lab)"
QUERIES = {  # owner's topics -> search words
    "opening_momentum": ["opening range breakout", "intraday momentum", "opening auction returns"],
    "false_breakouts": ["breakout failure stocks", "technical breakout profitability"],
    "day_swing": ["day trading profitability", "short-term momentum stocks"],
    "microstructure": ["intraday volume patterns", "transaction costs high frequency"],
    "fin_ml": ["machine learning stock returns prediction", "gradient boosting asset returns"],
    "risk": ["position sizing drawdown", "volatility targeting"],
    "mistakes": ["backtest overfitting", "multiple testing trading strategies"],
}
KEYWORDS = {
    "opening_momentum": ["opening", "open", "intraday momentum", "first half-hour", "orb"],
    "false_breakouts": ["breakout", "false", "support", "resistance"],
    "day_swing": ["day trad", "intraday", "short-term", "swing"],
    "microstructure": ["order flow", "liquidity", "spread", "volume", "microstructure"],
    "fin_ml": ["machine learning", "neural", "gradient boosting", "deep learning", "random forest"],
    "risk": ["drawdown", "position siz", "volatility target", "risk management"],
    "mistakes": ["overfit", "data snooping", "multiple testing", "backtest"],
}
MIN_SCORE = 3
FINANCE = ("stock", "equit", "trading", "trader", "market", "returns", "portfolio", "asset pric", "futures", "etf",
           "s&p", "nasdaq", "price")
MIN_FINANCE = 3          # finance words in title + abstract; drops papers on concrete, goats, medicine ...


def is_finance(text: str) -> bool:
    t = text.lower()
    return sum(t.count(w) for w in FINANCE) >= MIN_FINANCE
_last = [0.0]


def _get(url: str, wait: float) -> bytes:
    d = wait - (time.time() - _last[0])
    if d > 0:
        time.sleep(d)
    _last[0] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def score(text: str) -> Dict[str, int]:
    t = text.lower()
    return {k: sum(t.count(w) for w in ws) for k, ws in KEYWORDS.items()}


def _item(title, abstract, url, published, source, grade, authors) -> dict:
    sc = score(f"{title} {abstract}")
    topics = [k for k, v in sorted(sc.items(), key=lambda z: -z[1]) if v > 0][:3] or ["quant"]
    total = sum(sc.values())
    return dict(title=title, kind="paper", topics=topics + (["academic"] if "academic" not in topics else []),
                source=source, url=url, authors=authors[:6], published=published, reliability=grade,
                findings=abstract or "(no abstract in the record)",
                limits=("Preprint, not peer reviewed. " if grade == "C" else
                        "Listed as a journal article by Crossref; the journal's quality was not checked. ") +
                       "Abstract only; the authors' claim, not tested on Trading-Lab data.",
                relevance=f"Keyword match with the owner's topics: {', '.join(topics)}. Not yet linked to a strategy.",
                relevance_score=min(10, total), status="authors_claim", applies_to=[]), total


def arxiv(query: str, since: str, n: int = 25) -> List[dict]:
    q = urllib.parse.quote(f'all:"{query}" AND (cat:q-fin.TR OR cat:q-fin.ST OR cat:q-fin.PM OR cat:q-fin.CP)')
    raw = _get(f"https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate&sortOrder=descending"
               f"&max_results={n}", 3.1)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(raw).findall("a:entry", ns):
        pub = (e.findtext("a:published", "", ns) or "")[:10]
        if pub < since:
            continue
        it, total = _item(" ".join((e.findtext("a:title", "", ns) or "").split()),
                          " ".join((e.findtext("a:summary", "", ns) or "").split()),
                          (e.findtext("a:id", "", ns) or "").replace("http://", "https://"), pub, "arXiv", "C",
                          [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)])
        if total >= MIN_SCORE and is_finance(f"{it['title']} {it['findings']}"):
            out.append(it)
    return out


def crossref(query: str, since: str, n: int = 20) -> List[dict]:
    url = ("https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"query.bibliographic": query, "filter": f"type:journal-article,from-pub-date:{since}", "rows": n,
         "select": "DOI,title,abstract,published,author,container-title"}))
    js = json.loads(_get(url, 1.0))
    out = []
    for w in js.get("message", {}).get("items", []):
        parts = (w.get("published") or {}).get("date-parts") or [[0]]
        p = parts[0] + [1, 1]
        pub = f"{p[0]:04d}-{p[1]:02d}-{p[2]:02d}"
        abstract = re.sub(r"<[^>]+>", " ", w.get("abstract") or "")
        it, total = _item(" ".join((w.get("title") or [""])[0].split()), " ".join(abstract.split()),
                          f"https://doi.org/{w.get('DOI')}", pub,
                          f"Crossref: {(w.get('container-title') or ['journal'])[0]}", "B",
                          [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in w.get("author", [])])
        if total >= MIN_SCORE and abstract and is_finance(f"{it['title']} {abstract}"):
            out.append(it)
    return out


def known_urls(items: Iterable[dict]) -> set:
    return {x.get("url") for x in items if x.get("url")}


def run(home: str, since: str = "2023-01-01") -> Dict[str, int]:
    """Fetch new papers for every topic query and return them (validated); the caller decides where to store."""
    have = known_urls(store.load(home))
    new, errors = {}, 0
    for qs in QUERIES.values():
        for q in qs:
            for fn in (arxiv, crossref):
                try:
                    for it in fn(q, since):
                        if it["url"] not in have and it["url"] not in new:
                            new[it["url"]] = store.validate(it)
                except Exception:  # noqa: BLE001
                    errors += 1
    return dict(items=list(new.values()), errors=errors)
