"""`python -m tradinglab brain ingest|eval|run|stats|similar` (read-only on the trading files)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from . import enabled, evaluate, ingest, memory


def cmd(a) -> None:
    if not enabled():
        print(json.dumps(dict(brain="off")))
        return
    home = a.home
    if a.action == "ingest":
        print(json.dumps(ingest.run(home)))
    elif a.action in ("eval", "run"):
        added = ingest.run(home) if a.action == "run" else None
        doc = evaluate.run(home, as_of=a.as_of)
        print(json.dumps(dict(added=added, cases=doc["cases"], with_result=doc["with_result"],
                              agents={k: v["status"] for k, v in doc["agents"].items()},
                              ai_vs_rules=doc["ai_vs_rules"]["verdict"]), ensure_ascii=False))
    elif a.action == "stats":
        print(json.dumps(memory.stats(home), ensure_ascii=False))
    elif a.action == "similar":
        cs = {c["key"]: c for c in memory.cases(home)}
        c = cs.get(a.key)
        if not c:
            raise ValueError(f"no case {a.key}")
        as_of = a.as_of or c["t_event"]
        print(json.dumps(memory.similar(home, c["features"], as_of, market=c.get("market")), ensure_ascii=False, indent=1))


def add_parser(sub, common) -> None:
    p = sub.add_parser("brain", help="AI memory + agent evaluation (record only)")
    common(p, False, False)
    p.add_argument("action", choices=["ingest", "eval", "run", "stats", "similar"])
    p.add_argument("--as-of", dest="as_of", help="ISO time: see only what was known then")
    p.add_argument("--key", help="case key for `similar`")
    p.set_defaults(fn=cmd)
