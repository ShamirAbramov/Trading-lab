"""Long-term, point-in-time decision journal.

Why a journal and not one JSON file: agents.json keeps only the last 400 reviews and rewrites them; nothing there
says what was known when, which model/prompt version decided, or why a trade was skipped. Here every record is
appended once and never edited:

  kind     signal | review | decision | trade | reject | outcome | missed | lesson | experiment
  key      the thing it is about (e.g. "tase-2026-12-14-ESLT"); one key collects a decision, its reviews and its outcome
  t_event  when the decision was made / the signal fired (ISO, UTC)
  t_known  when this record's content became known. For an outcome that is the exit time, not the signal time.
  market, symbol, strategy, side
  features numbers known at t_event only (never a result)
  context  market state, data-quality verdict, news flags known at t_event
  agents   {name: {stance, confidence, reason_he, model, latency_ms}}
  decision {action, ...}
  versions {brain, model, prompt, strategy}
  result   (outcome records only) {ret_pct, pnl_ils, exit_reason, cost_pct}

Point-in-time rule (owner: "אין להזין למודל מידע שהתגלה לאחר מועד ההחלטה"): every read takes `as_of` and drops
any record with t_known > as_of. A case's outcome is attached only if the outcome itself was known by `as_of`.

Storage: lab/memory/journal-YYYY-MM.jsonl (by t_event month) + lab/memory/ids.json (ids already written).
Records are kept small (reasons clipped) so a month stays well under a few MB.
"""
from __future__ import annotations

import glob
import json
import math
import os
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

from ..core.io import read_json, write_json

KINDS = ("signal", "review", "decision", "trade", "reject", "outcome", "missed", "lesson", "experiment")
DECISION_KINDS = ("signal", "review", "decision", "trade", "reject")
REASON_MAX = 200


class LookAheadError(ValueError):
    """A record known after the replay time reached a decision."""


def _dir(home: str) -> str:
    return os.path.join(home, "memory")


def _iso(t) -> str:
    if isinstance(t, datetime):
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.astimezone(timezone.utc).isoformat(timespec="seconds")
    s = str(t or "")
    if not s:
        return ""
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return s
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc).isoformat(timespec="seconds")


def rec_id(kind: str, key: str, extra: str = "") -> str:
    return f"{kind}:{key}" + (f":{extra}" if extra else "")


def _clean(rec: dict) -> dict:
    """Clip long text so the journal stays small; numbers and keys untouched."""
    ags = rec.get("agents") or {}
    for a in ags.values():
        if isinstance(a, dict) and isinstance(a.get("reason_he"), str):
            a["reason_he"] = a["reason_he"][:REASON_MAX]
    d = rec.get("decision") or {}
    for k in ("reason_he", "why"):
        if isinstance(d.get(k), str):
            d[k] = d[k][:REASON_MAX * 2]
    return rec


def append(home: str, recs: Iterable[dict]) -> int:
    """Append new records (skips ids already written). Returns how many were added."""
    os.makedirs(_dir(home), exist_ok=True)
    ids_path = os.path.join(_dir(home), "ids.json")
    ids = set(read_json(ids_path) or [])
    by_file: Dict[str, List[str]] = {}
    added = 0
    for r in recs:
        if r.get("kind") not in KINDS or not r.get("key"):
            raise ValueError(f"bad record: kind={r.get('kind')} key={r.get('key')}")
        r = dict(r)
        r["t_event"] = _iso(r.get("t_event"))
        r["t_known"] = _iso(r.get("t_known") or r["t_event"])
        if not r["t_event"] or not r["t_known"]:
            raise ValueError(f"record {r['key']} needs t_event")
        if r["t_known"] < r["t_event"] and r["kind"] == "outcome":
            raise LookAheadError(f"outcome {r['key']} known before its event")
        r.setdefault("id", rec_id(r["kind"], r["key"]))
        if r["id"] in ids:
            continue
        ids.add(r["id"])
        month = r["t_event"][:7]
        by_file.setdefault(month, []).append(json.dumps(_clean(r), ensure_ascii=False, separators=(",", ":")))
        added += 1
    for month, lines in by_file.items():
        with open(os.path.join(_dir(home), f"journal-{month}.jsonl"), "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    if added:
        write_json(ids_path, sorted(ids))
    return added


def load(home: str, as_of: Optional[str] = None, kinds: Optional[Iterable[str]] = None) -> List[dict]:
    """All records known by `as_of` (inclusive), oldest event first. as_of=None means now (everything)."""
    as_of = _iso(as_of) if as_of else None
    ks = set(kinds) if kinds else None
    out = []
    for p in sorted(glob.glob(os.path.join(_dir(home), "journal-*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue                      # a half-written line after a crash: skip it, keep the rest
                if ks and r.get("kind") not in ks:
                    continue
                if as_of and r.get("t_known", "") > as_of:
                    continue
                out.append(r)
    out.sort(key=lambda r: (r.get("t_event", ""), r.get("t_known", "")))
    return out


def cases(home: str, as_of: Optional[str] = None, market: Optional[str] = None) -> List[dict]:
    """One row per key: the latest decision-type record merged with its review(s), plus the outcome if it was known
    by `as_of`. Each case keeps `t_event` of its first record."""
    recs = load(home, as_of)
    by: Dict[str, dict] = {}
    for r in recs:
        if market and r.get("market") != market:
            continue
        k = r["key"]
        c = by.setdefault(k, dict(key=k, market=r.get("market"), symbol=r.get("symbol"), strategy=r.get("strategy"),
                                  side=r.get("side"), t_event=r["t_event"], features={}, context={}, agents={},
                                  decision={}, versions={}, kinds=[], result=None, t_result=None))
        c["kinds"].append(r["kind"])
        if r["kind"] == "outcome":
            c["result"], c["t_result"] = r.get("result"), r["t_known"]
            continue
        for f in ("features", "context", "agents", "decision", "versions"):
            if r.get(f):
                c[f].update(r[f])
        for f in ("strategy", "side", "symbol", "market"):
            c[f] = c.get(f) or r.get(f)
    out = list(by.values())
    if as_of:
        a = _iso(as_of)
        for c in out:
            if c["t_result"] and c["t_result"] > a:            # belt and braces: load() already dropped it
                raise LookAheadError(c["key"])
    return out


def assert_point_in_time(items: List[dict], as_of: str) -> None:
    """Raise if anything handed to a model at `as_of` was known later."""
    a = _iso(as_of)
    for it in items:
        for f in ("t_known", "t_result", "t_event"):
            if it.get(f) and it[f] > a:
                raise LookAheadError(f"{it.get('key')}: {f}={it[f]} > as_of {a}")


# ------------------------------------------------------------------ similar past cases
def _num_features(c: dict) -> Dict[str, float]:
    out = {}
    for k, v in (c.get("features") or {}).items():
        if isinstance(v, bool):
            out[k] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)) and math.isfinite(v):
            out[k] = float(v)
    return out


def similar(home: str, features: Dict[str, float], as_of: str, k: int = 10, market: Optional[str] = None,
            strategy: Optional[str] = None, side: Optional[str] = None, min_shared: int = 2) -> dict:
    """The k closest past cases with a KNOWN result by `as_of`, by standardized distance on the numeric features the
    query shares with them. Returns winners and losers separately (owner: "הצג גם מקרים שהצליחו וגם מקרים שנכשלו")
    and an honest summary. Small samples are labelled as such."""
    a = _iso(as_of)
    pool = [c for c in cases(home, a, market) if c["result"] and c["result"].get("ret_pct") is not None
            and c["t_event"] < a and (not strategy or c.get("strategy") == strategy)
            and (not side or c.get("side") == side)]
    q = {kk: float(v) for kk, v in features.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
         and math.isfinite(v)}
    keys = sorted(q)
    if not pool or not keys:
        return dict(as_of=a, n_pool=len(pool), cases=[], winners=[], losers=[], summary=dict(n=0), note="no past cases")
    stats = {}
    for kk in keys:
        xs = [_num_features(c).get(kk) for c in pool]
        xs = [x for x in xs if x is not None]
        if len(xs) >= 2:
            mu = sum(xs) / len(xs)
            sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) or 1.0
            stats[kk] = (mu, sd)
    scored = []
    for c in pool:
        f = _num_features(c)
        shared = [kk for kk in stats if kk in f]
        if len(shared) < min(min_shared, len(stats)):
            continue
        d = math.sqrt(sum(((f[kk] - q[kk]) / stats[kk][1]) ** 2 for kk in shared) / len(shared))
        scored.append((d, c))
    scored.sort(key=lambda x: (x[0], x[1]["t_event"]))
    top = scored[:k]
    rows = [dict(key=c["key"], symbol=c["symbol"], day=c["t_event"][:10], strategy=c.get("strategy"),
                 distance=round(d, 3), ret_pct=c["result"]["ret_pct"], exit_reason=c["result"].get("exit_reason"),
                 decision=(c.get("decision") or {}).get("action")) for d, c in top]
    rets = [r["ret_pct"] for r in rows]
    summ = dict(n=len(rets), wins=sum(1 for x in rets if x > 0),
                avg_ret_pct=round(sum(rets) / len(rets), 3) if rets else None,
                small_sample=len(rets) < 20)
    return dict(as_of=a, n_pool=len(pool), cases=rows, winners=[r for r in rows if r["ret_pct"] > 0],
                losers=[r for r in rows if r["ret_pct"] <= 0], summary=summ,
                note="fewer than 20 cases: shows what happened, proves nothing" if summ["small_sample"] else "")


def stats(home: str) -> dict:
    recs = load(home)
    by_kind: Dict[str, int] = {}
    for r in recs:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(_dir(home), "journal-*.jsonl")))
    return dict(records=len(recs), by_kind=by_kind, bytes=size,
                first=recs[0]["t_event"] if recs else None, last=recs[-1]["t_event"] if recs else None)
