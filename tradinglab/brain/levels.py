"""Stage 4: four authority levels per agent (owner, section 10). Virtual money only, never real money.

  1  observe   look, analyse, record                            (every agent starts here)
  2  advise    its recommendation is shown, changes nothing     needs MIN[2] results and not "harmful"
  3  limited   may influence a SEPARATE virtual account          needs MIN[3] results, "proven" (interval above 0),
                                                                 positive after cost, stable in most weeks
  4  manage    may run a separate virtual account within the     needs MIN[4] results, proven in BOTH halves of its
               hard limits                                       record (not one lucky stretch), steadier weeks
Rules:
- Thirty good trades are not enough (owner): the bars above are deliberately higher, and level 3+ need the
  bootstrap interval of the contribution above 0.
- At most one level up per update; down as far as needed at once (harmful -> 1; interval not above 0 -> at most 2).
- Every change is logged with its numbers and can be undone (revert()). A manual revert holds until the record changes.
- Hard limits (stop, risk per trade, daily loss stop, half the account per stock) are never part of an agent's
  authority. REAL_MONEY is False and is checked: no level ever means real money.
This module only computes and records levels (lab/brain_levels.json). The separate virtual accounts that levels
3-4 would act on are a later stage; until then a level is a label with its evidence, nothing more.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..core.io import read_json, write_json
from . import evaluate, memory

REAL_MONEY = False
NAMES_HE = {1: "צפייה ותיעוד", 2: "המלצות בלי השפעה", 3: "השפעה מוגבלת על חשבון וירטואלי נפרד",
            4: "ניהול חשבון וירטואלי נפרד בתוך המגבלות"}
MIN = {2: 20, 3: 80, 4: 200}
STABLE = {3: 0.6, 4: 0.7}
MIN_WEEKS = {3: 4, 4: 8}


def _path(home):
    return os.path.join(home, "brain_levels.json")


def earned(rows: List[dict], score: dict) -> int:
    """The highest level this record supports (ignoring the one-step rule)."""
    assert REAL_MONEY is False
    n, st = score.get("calls") or 0, score.get("status")
    if st == "harmful" or n < MIN[2]:
        return 1
    lvl = 2
    ci = score.get("contribution_ci")
    stab = score.get("stability") or 0
    if n >= MIN[3] and st == "proven" and ci and ci[0] > 0 and (score.get("contribution_pct") or 0) > 0 \
            and stab >= STABLE[3] and (score.get("weeks") or 0) >= MIN_WEEKS[3]:
        lvl = 3
        if n >= MIN[4] and stab >= STABLE[4] and (score.get("weeks") or 0) >= MIN_WEEKS[4]:
            half = sorted(rows, key=lambda r: r["t"])
            a, b = half[:len(half) // 2], half[len(half) // 2:]
            if all(evaluate.score_agent(x)["contribution_ci"] and evaluate.score_agent(x)["contribution_ci"][0] > 0
                   for x in (a, b)):
                lvl = 4
    return lvl


def update(home: str, now: Optional[datetime] = None, as_of: Optional[str] = None) -> List[dict]:
    now = now or datetime.now(timezone.utc)
    doc = read_json(_path(home)) or dict(agents={}, log=[])
    recs = evaluate.agent_records(memory.cases(home, as_of))
    changes = []
    for name, rows in sorted(recs.items()):
        sc = evaluate.score_agent(rows)
        cur = (doc["agents"].get(name) or {}).get("level", 1)
        hold = (doc["agents"].get(name) or {}).get("manual_hold_calls")
        target = earned(rows, sc)
        new = cur + 1 if target > cur else target if target < cur else cur
        if hold is not None and sc["calls"] <= hold:            # a manual revert holds until there is new evidence
            new = min(new, cur)
        ev = dict(calls=sc["calls"], status=sc["status"], contribution_pct=sc["contribution_pct"],
                  contribution_ci=sc["contribution_ci"], stability=sc["stability"], weeks=sc["weeks"])
        if new != cur:
            ch = dict(time=now.isoformat(timespec="seconds"), agent=name, old=cur, new=new, why="record", evidence=ev)
            doc["log"].append(ch)
            changes.append(ch)
        doc["agents"][name] = dict(level=new, name_he=NAMES_HE[new], earned=target, evidence=ev,
                                   manual_hold_calls=hold if hold is not None and sc["calls"] <= hold else None,
                                   since=(changes[-1]["time"] if changes and changes[-1]["agent"] == name else
                                          (doc["agents"].get(name) or {}).get("since")))
    doc["rules"] = dict(min_results=MIN, stability=STABLE, min_weeks=MIN_WEEKS, real_money=REAL_MONEY,
                        one_step_up=True)
    doc["updated"] = now.isoformat(timespec="seconds")
    write_json(_path(home), doc)
    return changes


def revert(home: str, agent: str, to_level: int, reason: str, now: Optional[datetime] = None) -> dict:
    """Undo a level change by hand. It holds until the agent has new results."""
    if to_level not in NAMES_HE:
        raise ValueError("level must be 1-4")
    now = now or datetime.now(timezone.utc)
    doc = read_json(_path(home)) or dict(agents={}, log=[])
    a = doc["agents"].setdefault(agent, dict(level=1))
    ch = dict(time=now.isoformat(timespec="seconds"), agent=agent, old=a.get("level", 1), new=to_level,
              why="manual: " + reason[:200])
    a.update(level=to_level, name_he=NAMES_HE[to_level], manual_hold_calls=(a.get("evidence") or {}).get("calls", 0),
             since=ch["time"])
    doc["log"].append(ch)
    write_json(_path(home), doc)
    return ch


def level(home: str, agent: str) -> int:
    return ((read_json(_path(home)) or {}).get("agents") or {}).get(agent, {}).get("level", 1)
