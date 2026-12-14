"""Knowledge items: validation, JSONL store, SQLite FTS5 index, search and per-trade lookup."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import date
from typing import Dict, Iterable, List, Optional

from . import RELIABILITY, TOPICS

FIELDS = ("id", "title", "kind", "topics", "source", "url", "authors", "published", "retrieved", "reliability",
          "findings", "limits", "relevance", "relevance_score", "applies_to", "status", "evidence",
          "ext_id", "version", "license", "record_status", "claim_basis", "first_seen", "revisions", "aliases")
STATUSES = ("authors_claim", "tested_here", "metadata_only", "reviewed")
# What a claim rests on (item 27 of the 41-item list): theory and outside evidence are never mixed with our own tests.
CLAIM_BASIS = ("tested_here", "external_evidence", "theory", "metadata_only")
VOLATILE = ("retrieved", "revisions", "first_seen", "aliases")      # bookkeeping, not content
REVISION_KEYS = ("title", "version", "record_status", "license", "findings")
KINDS = ("paper", "book", "method", "own_experiment", "dataset", "library", "practice")
REQUIRED = ("title", "kind", "topics", "source", "published", "reliability", "findings", "limits", "relevance")
_INSTR = re.compile(r"(ignore (all|previous|the above)|you are now|system prompt|disregard|as an ai)", re.I)


def path(home: str) -> str:
    return os.path.join(home, "knowledge", "items.jsonl")


def make_id(title: str, source: str, ext_id: Optional[str] = None) -> str:
    """Stable identity. A paper with a DOI or arXiv id is identified by it, so a revised title or a second provider
    (Crossref and arXiv) cannot create a second record; anything else by title + source."""
    if ext_id and ext_id.split(":", 1)[0] in ("doi", "arxiv"):
        return "k-" + hashlib.sha1(ext_id.lower().encode()).hexdigest()[:10]
    return "k-" + hashlib.sha1(f"{title.strip().lower()}|{source.strip().lower()}".encode()).hexdigest()[:10]


def claim_basis(it: dict) -> str:
    if it.get("claim_basis") in CLAIM_BASIS:
        return it["claim_basis"]
    if it.get("kind") == "own_experiment" or it.get("status") == "tested_here":
        return "tested_here"
    if it.get("status") == "metadata_only":
        return "metadata_only"
    if it.get("kind") in ("method", "practice", "book") and it.get("reliability") == "D":
        return "theory"
    return "external_evidence"


def trade_eligible(it: dict) -> bool:
    """May this item reach trade-facing lookups? Not when retracted, and not while it is unreviewed ingested metadata."""
    return it.get("record_status") != "retracted" and it.get("status") != "metadata_only"


def content(it: dict) -> dict:
    return {k: v for k, v in it.items() if k not in VOLATILE and k != "id"}


def clean_text(s: str, n: int = 2000) -> str:
    """Outside text is data: collapse whitespace, cap length, neutralise lines that read like instructions to a model."""
    s = " ".join(str(s or "").split())[:n]
    return _INSTR.sub("[removed]", s)


def validate(it: dict) -> dict:
    miss = [k for k in REQUIRED if not it.get(k)]
    if miss:
        raise ValueError(f"knowledge item missing {miss}: {it.get('title')}")
    if it["reliability"] not in RELIABILITY:
        raise ValueError(f"reliability must be one of {RELIABILITY}")
    if it["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    bad = [t for t in it["topics"] if t not in TOPICS]
    if bad:
        raise ValueError(f"unknown topics {bad}")
    if it["reliability"] == "A" and it["kind"] == "own_experiment" and not it.get("evidence"):
        raise ValueError("grade A from our own data needs an evidence run id")
    if it.get("status") and it["status"] not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    out = {k: it.get(k) for k in FIELDS}
    out["id"] = out["id"] or make_id(it["title"], it["source"], it.get("ext_id"))
    out["retrieved"] = out["retrieved"] or date.today().isoformat()
    out["first_seen"] = out["first_seen"] or out["retrieved"]
    out["revisions"] = out["revisions"] or []
    for k in ("findings", "limits", "relevance", "title"):
        out[k] = clean_text(out[k], 3000 if k == "findings" else 1500)
    out["status"] = out["status"] or ("tested_here" if it["kind"] == "own_experiment" else "authors_claim")
    out["claim_basis"] = claim_basis(out)
    return out


def load(home: str) -> List[dict]:
    p = path(home)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def upsert(home: str, items: Iterable[dict], today: Optional[str] = None) -> int:
    """Add or update items by canonical id. Returns how many changed in CONTENT: a refresh that only moves the
    retrieval date is not a change. When the content of a known work changes (new title, version, retraction,
    abstract), the earlier values are kept in `revisions` and `first_seen` stays. The only writer of items.jsonl."""
    today = today or date.today().isoformat()
    cur = {x["id"]: x for x in load(home)}
    alias = {a: x["id"] for x in cur.values() for a in (x.get("aliases") or [])}
    n = 0
    for it in items:
        v = validate(it)
        if not it.get("retrieved"):
            v["retrieved"] = today
        if not it.get("first_seen"):
            v["first_seen"] = v["retrieved"]
        key = v["id"] if v["id"] in cur else alias.get(v["id"], v["id"])
        old = cur.get(key)
        if old is None:
            cur[key] = v
            n += 1
            continue
        v["id"] = key
        v["first_seen"] = old.get("first_seen") or old.get("retrieved") or v["first_seen"]
        v["aliases"] = sorted(set((old.get("aliases") or []) + (v.get("aliases") or [])))
        v["revisions"] = list(old.get("revisions") or [])
        if content(v) == content(old):
            continue
        changed = {k: old.get(k) for k in REVISION_KEYS if old.get(k) != v.get(k)}
        if changed:
            v["revisions"].append(dict(until=today, **changed))
        cur[key] = v
        n += 1
    if n:
        os.makedirs(os.path.dirname(path(home)), exist_ok=True)
        tmp = path(home) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for x in sorted(cur.values(), key=lambda x: (x["reliability"], x["published"] or "", x["id"])):
                f.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tmp, path(home))
    return n


def index(items: List[dict]) -> sqlite3.Connection:
    """In-memory FTS5 index (built on demand, never written to disk)."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE k USING fts5(id UNINDEXED, title, findings, limits, relevance, topics, applies, "
               "source, tokenize='porter unicode61')")
    db.executemany("INSERT INTO k VALUES (?,?,?,?,?,?,?,?)",
                   [(x["id"], x["title"], x["findings"], x["limits"], x["relevance"], " ".join(x["topics"]),
                     " ".join(x.get("applies_to") or []), x["source"]) for x in items])
    return db


def known_at(it: dict, as_of: Optional[str]) -> bool:
    """Point in time (item 32): an item exists for a decision only if it was published AND we had it by `as_of`."""
    if not as_of:
        return True
    pub = (it.get("published") or "")[:10]
    seen = (it.get("first_seen") or it.get("retrieved") or "")[:10]
    return bool(pub) and pub <= as_of[:10] and (not seen or seen <= as_of[:10])


def search(items: List[dict], query: str = "", topics: Optional[List[str]] = None, min_reliability: str = "D",
           limit: int = 10, include_unreviewed: bool = False, as_of: Optional[str] = None,
           include_retracted: bool = False) -> List[dict]:
    items = [x for x in items if (include_retracted or x.get("record_status") != "retracted")
             and (include_unreviewed or x.get("status") != "metadata_only") and known_at(x, as_of)]
    by = {x["id"]: x for x in items}
    allowed = set(RELIABILITY[:RELIABILITY.index(min_reliability) + 1])
    if query.strip():
        db = index(items)
        q = " OR ".join(f'"{w}"' for w in re.findall(r"[\w\-]+", query) if len(w) > 1)
        try:
            ids = [r[0] for r in db.execute("SELECT id FROM k WHERE k MATCH ? ORDER BY bm25(k) LIMIT 200", (q,))]
        except sqlite3.OperationalError:
            ids = []
        cand = [by[i] for i in ids]
    else:
        cand = sorted(items, key=lambda x: (x["reliability"], -(x.get("relevance_score") or 0)))
    out = [x for x in cand if x["reliability"] in allowed and (not topics or set(topics) & set(x["topics"]))]
    return out[:limit]


def for_trade(items: List[dict], strategy: str, tags: Iterable[str] = (), limit: int = 5,
              as_of: Optional[str] = None) -> List[dict]:
    """Knowledge relevant to a trade under analysis: items that name the strategy or its family, then items on the
    trade's scenario tags. Best grade first. Never retracted or unreviewed items; with `as_of`, only what was known
    at that date."""
    tags = list(tags)
    items = [x for x in items if trade_eligible(x) and known_at(x, as_of)]
    hit = [x for x in items if strategy in (x.get("applies_to") or [])]
    more = search(items, " ".join([strategy] + [t.replace("ctx_", "").replace("post_", "") for t in tags]), limit=20)
    seen, out = set(), []
    for x in sorted(hit, key=lambda x: x["reliability"]) + more:
        if x["id"] not in seen:
            seen.add(x["id"])
            out.append(x)
    return out[:limit]


def hypotheses(items: List[dict]) -> List[Dict[str, str]]:
    """Untested claims (grade B/C) that apply to our strategies -> hypotheses for the research lab to test.
    Text is the item's own relevance line; nothing is run here."""
    return [dict(item=x["id"], text_he=x["relevance"], source=x["source"]) for x in items
            if x["status"] == "authors_claim" and x["reliability"] in ("B", "C") and x.get("applies_to")
            and trade_eligible(x)]
