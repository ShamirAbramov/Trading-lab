"""Item 13: every decision says exactly which memory, weights, prompts and models produced it, and can be replayed.

- prompt_hash()      hash of every desk prompt (analysts, debate, judge, the JSON rule). A changed prompt = a new hash.
- weights_snapshot() the decision manager's agent weights at that decision (computed from the journal as of the
                     signal), with a hash; the registry lab/brain_versions.json keeps each distinct snapshot once,
                     with when it was first and last used, so any decision can be recomputed with its own weights.
- stamp()            the full version record put on a decision: brain, decision manager, desk version, prompt hash,
                     models, weights hash, the as-of time, how many journal records were known then, score weights
                     and whether those were tested.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Dict, Optional

from ..core.io import read_json, write_json
from . import VERSION


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def prompt_hash() -> str:
    from .. import agents
    return _h(dict(analysts=agents.ANALYSTS, json_rule=agents.JSON_RULE, judge=agents.JUDGE_SYSTEM,
                   debate=agents.DEBATE, models=[agents.MODEL_FAST, agents.MODEL_JUDGE]))


def weights_snapshot(weights: Dict[str, dict]) -> dict:
    w = {k: round(float(v.get("weight") or 0.0), 4) for k, v in sorted((weights or {}).items())}
    return dict(weights=w, hash=_h(w))


def _path(home: str) -> str:
    return os.path.join(home, "brain_versions.json")


def register_weights(home: str, snap: dict, as_of: str, now: Optional[datetime] = None) -> None:
    doc = read_json(_path(home)) or dict(weights={})
    e = doc["weights"].get(snap["hash"])
    t = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    if e is None:
        doc["weights"][snap["hash"]] = dict(weights=snap["weights"], first_as_of=as_of, last_as_of=as_of, first_seen=t, uses=1)
    else:
        e["uses"] = e.get("uses", 0) + 1
        e["last_as_of"] = max(e.get("last_as_of") or "", as_of)
    write_json(_path(home), doc)


def stamp(home: str, weights: Dict[str, dict], as_of: str, journal_known: int) -> dict:
    from .. import agents
    from . import decision, score
    snap = weights_snapshot(weights)
    try:
        register_weights(home, snap, as_of)
    except OSError:
        pass
    return dict(brain=VERSION, decision=decision.VERSION, desk=agents.DESK_VERSION, prompts=prompt_hash(),
                models=[agents.MODEL_FAST, agents.MODEL_JUDGE], weights=snap["hash"], as_of=as_of,
                journal_known=journal_known, score_weights=_h(dict(provisional=score.WEIGHTS, tested=score.TESTED)),
                score_weights_tested=sorted(score.TESTED))


def weights_for(home: str, h: str) -> Optional[dict]:
    return ((read_json(_path(home)) or {}).get("weights") or {}).get(h)
