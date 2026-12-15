"""Incremental research ingestion for the Knowledge Center: arXiv (q-fin) and Crossref (journal papers).

- Free, no account, no key. arXiv asks for at most one request every 3 seconds; Crossref's public pool is used
  politely with a small page size. Run from GitHub Actions (the dev container cannot reach these hosts).
- Each paper becomes a knowledge item graded C (arXiv preprint) or B (peer-reviewed journal article), status
  'authors_claim': its findings are the authors' abstract, never our result. Relevance is a keyword score against the
  owner's topics; items below MIN_SCORE are dropped.
- Incremental: a checkpoint per source|query (lab/knowledge/ingest_state.json) holds the date of the last good
  pass; the next run asks only from then on. Dedup by normalised DOI / version-less arXiv id.
- Polite: fixed gap between calls, retries with backoff on 429/5xx (Retry-After honoured, capped), optional on-disk
  cache. Each item keeps its URL, version, licence, Crossref retraction/correction status and retrieval date.
- Abstract text is data: it is cleaned and capped by store.validate, and never followed as an instruction."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Callable, Dict, Iterable, List, Optional, Tuple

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
RETRY_CODES = (429, 500, 502, 503, 504)
MAX_TRIES = 4
MAX_WAIT = 120.0


def _cache_path(cache_dir: str, url: str) -> str:
    return os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest() + ".bin")


def _get(url: str, wait: float, cache_dir: Optional[str] = None, ttl: float = 86400.0,
         opener: Callable = None, sleep: Callable = time.sleep) -> bytes:
    """GET with a fixed gap between calls, retries with backoff on 429/5xx/network errors (honouring Retry-After,
    capped at MAX_WAIT) and an optional on-disk cache keyed by URL (default one day)."""
    if cache_dir:
        cp = _cache_path(cache_dir, url)
        if os.path.exists(cp) and time.time() - os.path.getmtime(cp) < ttl:
            with open(cp, "rb") as f:
                return f.read()
    opener = opener or urllib.request.urlopen
    err = None
    for i in range(MAX_TRIES):
        d = wait - (time.time() - _last[0])
        if d > 0:
            sleep(d)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with opener(req, timeout=60) as r:
                body = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES:
                raise
            err = e
            ra = (e.headers or {}).get("Retry-After") if hasattr(e, "headers") else None
            try:
                back = float(ra)
            except (TypeError, ValueError):
                back = wait * (2 ** (i + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
            back = wait * (2 ** (i + 1))
        if i < MAX_TRIES - 1:
            sleep(min(MAX_WAIT, back))
    else:
        raise err
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = _cache_path(cache_dir, url) + ".tmp"
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, _cache_path(cache_dir, url))
    return body


_ARX = re.compile(r"arxiv\.org/abs/([^\s?#]+?)(v\d+)?$", re.I)
_DOI = re.compile(r"(10\.\d{4,9}/\S+)", re.I)


def norm_id(url: str) -> Tuple[str, str]:
    """Stable dedup key from an item's URL: ('doi:<lowercase doi>' | 'arxiv:<id without version>' | 'url:...',
    version). Two records of one paper (another arXiv version, http vs https, DOI case) get the same key."""
    u = (url or "").strip()
    m = _ARX.search(u)
    if m:
        return "arxiv:" + m.group(1).lower(), (m.group(2) or "").lower()
    m = _DOI.search(u)
    if m:
        return "doi:" + urllib.parse.unquote(m.group(1)).lower().rstrip("."), ""
    return "url:" + u.lower().replace("http://", "https://").rstrip("/"), ""


def known_ids(items: Iterable[dict]) -> set:
    out = set()
    for x in items:
        if x.get("url") or x.get("ext_id"):
            out.add(x.get("ext_id") or norm_id(x.get("url") or "")[0])
        out.update(a for a in (x.get("aliases") or []) if ":" in a)
    return out


def crossref_status(w: dict) -> str:
    """'retracted' / 'corrected' / 'current' from Crossref's updated-by records (Retraction Watch data), when present."""
    kinds = {str(u.get("type", "")).lower() for u in (w.get("updated-by") or []) if isinstance(u, dict)}
    if kinds & {"retraction", "withdrawal", "removal"}:
        return "retracted"
    if kinds & {"correction", "erratum", "corrigendum", "expression_of_concern", "expression-of-concern"}:
        return "corrected"
    return "current"


def score(text: str) -> Dict[str, int]:
    t = text.lower()
    return {k: sum(t.count(w) for w in ws) for k, ws in KEYWORDS.items()}


def _item(title, abstract, url, published, source, grade, authors, version="", license_="", record_status="current",
          doi=""):
    own = norm_id(url)[0]
    ext = norm_id("https://doi.org/" + doi)[0] if doi else own     # a journal DOI wins over the preprint id
    aliases = sorted({store.make_id(title, source, own), own} - {store.make_id(title, source, ext), ext}) if ext != own else []
    sc = score(f"{title} {abstract}")
    topics = [k for k, v in sorted(sc.items(), key=lambda z: -z[1]) if v > 0][:3] or ["quant"]
    total = sum(sc.values())
    lim = ("Preprint, not peer reviewed. " if grade == "C" else
           "Listed as a journal article by Crossref; the journal's quality was not checked. ")
    if record_status == "retracted":
        lim = "RETRACTED according to Crossref. " + lim
    elif record_status == "corrected":
        lim = "A correction or notice exists according to Crossref. " + lim
    return dict(title=title, kind="paper", topics=topics + (["academic"] if "academic" not in topics else []),
                source=source, url=url, authors=authors[:6], published=published, reliability=grade,
                findings=abstract or "(no abstract in the record)",
                limits=lim + "Abstract only; the authors' claim, not tested on Trading-Lab data.",
                relevance=f"Keyword match with the owner's topics: {', '.join(topics)}. Not yet linked to a strategy.",
                relevance_score=min(10, total), status="metadata_only", applies_to=[],
                ext_id=ext, version=version or None, license=license_ or None, aliases=aliases,
                record_status=record_status), total


def parse_arxiv(raw: bytes, since: str) -> List[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(raw).findall("a:entry", ns):
        pub = (e.findtext("a:published", "", ns) or "")[:10]
        if pub < since:
            continue
        url = (e.findtext("a:id", "", ns) or "").replace("http://", "https://")
        ext, ver = norm_id(url)
        doi = (e.findtext("{http://arxiv.org/schemas/atom}doi") or "").strip()
        it, total = _item(" ".join((e.findtext("a:title", "", ns) or "").split()),
                          " ".join((e.findtext("a:summary", "", ns) or "").split()),
                          url, pub, "arXiv", "C",
                          [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)], version=ver,
                          doi=doi)          # the arXiv API record carries no licence
        if total >= MIN_SCORE and is_finance(f"{it['title']} {it['findings']}"):
            out.append(it)
    return out


def parse_crossref(js: dict) -> List[dict]:
    out = []
    for w in js.get("message", {}).get("items", []):
        parts = (w.get("published") or {}).get("date-parts") or [[0]]
        p = (parts[0] or [0]) + [1, 1]
        pub = f"{p[0]:04d}-{p[1]:02d}-{p[2]:02d}"
        abstract = re.sub(r"<[^>]+>", " ", w.get("abstract") or "")
        lic = next((x.get("URL") for x in (w.get("license") or []) if isinstance(x, dict) and x.get("URL")), "")
        it, total = _item(" ".join((w.get("title") or [""])[0].split()), " ".join(abstract.split()),
                          f"https://doi.org/{w.get('DOI')}", pub,
                          f"Crossref: {(w.get('container-title') or ['journal'])[0]}", "B",
                          [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in w.get("author", [])],
                          license_=lic, record_status=crossref_status(w))
        if total >= MIN_SCORE and abstract and is_finance(f"{it['title']} {abstract}"):
            out.append(it)
    return out


def arxiv(query: str, since: str, n: int = 25, cache_dir: Optional[str] = None) -> List[dict]:
    q = urllib.parse.quote(f'all:"{query}" AND (cat:q-fin.TR OR cat:q-fin.ST OR cat:q-fin.PM OR cat:q-fin.CP)')
    raw = _get(f"https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate&sortOrder=descending"
               f"&max_results={n}", 3.1, cache_dir)
    return parse_arxiv(raw, since)


def crossref(query: str, since: str, n: int = 20, cache_dir: Optional[str] = None) -> List[dict]:
    # No 'select': it rejects unknown field names, and we read optional fields (license, updated-by) when present.
    url = ("https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"query.bibliographic": query, "filter": f"type:journal-article,from-pub-date:{since}", "rows": n}))
    return parse_crossref(json.loads(_get(url, 1.0, cache_dir)))


def state_path(home: str) -> str:
    return os.path.join(home, "knowledge", "ingest_state.json")


def load_state(home: str) -> Dict[str, str]:
    p = state_path(home)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_state(home: str, state: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(state_path(home)), exist_ok=True)
    tmp = state_path(home) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, sort_keys=True, indent=1)
    os.replace(tmp, state_path(home))


def run(home: str, since: str = "2023-01-01", cache_dir: Optional[str] = None,
        fetchers: Optional[Dict[str, Callable]] = None, today: Optional[str] = None) -> Dict[str, object]:
    """Fetch new papers for every topic query. Checkpoint per source|query: the date of the last successful pass,
    so the next run asks only from that date on (the overlap day is caught by dedup). A failed query keeps its old
    checkpoint. Dedup key: normalised DOI / version-less arXiv id. Returns validated items, the new state, errors;
    the caller decides where to store them."""
    from datetime import date as _date
    today = today or _date.today().isoformat()
    fetchers = fetchers or {"arxiv": arxiv, "crossref": crossref}
    state = dict(load_state(home))
    stored = store.load(home)
    have = known_ids(stored)
    by_key = {}
    for x in stored:
        for k in [x.get("ext_id") or norm_id(x.get("url") or "")[0]] + [a for a in (x.get("aliases") or []) if ":" in a]:
            by_key[k] = x
    new, upd, errors = {}, {}, 0
    for qs in QUERIES.values():
        for q in qs:
            for name, fn in fetchers.items():
                key = f"{name}|{q}"
                frm = max(since, state.get(key, since))
                try:
                    got = fn(q, frm, cache_dir=cache_dir)
                except Exception:  # noqa: BLE001
                    errors += 1
                    continue
                for it in got:
                    keys = [it.get("ext_id") or norm_id(it["url"])[0]] + [a for a in (it.get("aliases") or []) if ":" in a]
                    old = next((by_key[k] for k in keys if k in by_key), None)
                    if old is not None:
                        # a known work: only metadata that can really change is carried over (title, version,
                        # retraction, licence); our review status and text stay as they are.
                        ch = {k: it.get(k) for k in ("title", "version", "record_status", "license")
                              if it.get(k) and it.get(k) != old.get(k)}
                        if ch and old["id"] not in upd:
                            u = dict(old, **ch)
                            if ch.get("record_status") == "retracted" and not u["limits"].startswith("RETRACTED"):
                                u["limits"] = "RETRACTED according to Crossref. " + u["limits"]
                            upd[old["id"]] = store.validate(u)
                        continue
                    if keys[0] not in new:
                        new[keys[0]] = store.validate(dict(it, retrieved=it.get("retrieved") or today))
                state[key] = today
    return dict(items=list(new.values()), updates=list(upd.values()), state=state, errors=errors)
