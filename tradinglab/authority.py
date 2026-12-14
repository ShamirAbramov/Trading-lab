"""Agents earn real authority over the PAPER robot on their own record (owner 14.12: "שיקבלו עצמאות").

Every agent starts as an adviser that only records. It gets authority by itself, with no approval step, once its
record on real paper trades beats the robot's plain rule, and loses it again by itself when it falls behind:

- "desk" (the AI desk: judge + purchasing agent + risk manager) sizes Tel Aviv trades. Judged only on what happened
  AFTER its decision (the robot had already entered at the open): edge per trade = (its size multiple - 1) x the
  return from its decision to the exit.
- "break_even" / "trailing" (the trade-management agent): how to protect an open trade. Judged against the plain
  rule (stop + New York price) on the same trades, replayed on 5-minute bars. At most one of them holds authority.

Rules: at least GRAD_MIN trades; promoted when the average edge over the last GRAD_MIN trades is >= GRAD_EDGE and the
agent's own result is positive; demoted when that average drops below 0. Changes take effect from the next trading
day. Hard limits (stop, 2% per trade, daily loss stop, half the account per stock) always stay. Paper trading only.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from statistics import mean
from typing import Dict, List, Optional

from .core.io import read_json, write_json

GRAD_MIN = 30          # trades with a result before an agent can get authority
GRAD_EDGE = 0.05       # % per trade better than the robot's plain rule
# Audit 14.12 (outside review, stage 4): authority now also needs
#  - statistical support: the 95% bootstrap lower bound of the edge over the last GRAD_MIN trades must be above 0
#  - version control: only trades made since the agent's current version count (a new prompt or rule = a new record)
#  - the comparison after costs: extra size the desk buys costs COST_PCT per round trip on the extra part
# Hard risk limits (stop, 2% per trade, half the account per stock, daily loss stop) are applied after any agent
# decision in tase.desk_size / risk_size and are never part of an agent's authority.
VERSION_SINCE = {"desk": "2026-12-14", "break_even": "2026-12-14", "trailing": "2026-12-14"}   # 14.12: playbook + prompts
COST_PCT = 0.2
BOOT = 2000
AGENTS_HE = {"desk": "סוכני ה-AI (שופט, רכש וסיכונים)", "break_even": "מנהל העסקה: סטופ לנקודת הכניסה",
             "trailing": "מנהל העסקה: שומר חצי מהרווח"}


def _path(home):
    return os.path.join(home, "authority.json")


def state(home: str) -> dict:
    return read_json(_path(home)) or {"agents": {}}


def active(home: str, name: str) -> bool:
    return (state(home).get("agents") or {}).get(name, {}).get("status") == "active"


def manager(home: str) -> Optional[str]:
    """The trade-management method that holds authority, if any."""
    ag = state(home).get("agents") or {}
    return next((k for k in ("break_even", "trailing") if (ag.get(k) or {}).get("status") == "active"), None)


def desk_rows(home: str, since: str = "") -> List[tuple]:
    """(edge, own) per Tel Aviv trade the desk decided on since `since`, oldest first, after the cost of any extra size."""
    days = (read_json(os.path.join(home, "tase.json")) or {}).get("days") or {}
    out = []
    for d in sorted(days):
        if d < since:
            continue
        for t in days[d].get("trades") or []:
            if t.get("ret_at_review") is None or t.get("desk_mult") is None:
                continue
            after = t["ret_pct"] - t["ret_at_review"]
            extra = max(0.0, t["desk_mult"] - 1) * COST_PCT
            out.append(((t["desk_mult"] - 1) * after - extra, t["desk_mult"] * after - extra))
    return out


def manager_rows(home: str, kind: str, since: str = "") -> List[tuple]:
    days = (read_json(os.path.join(home, "desk.json")) or {}).get("days") or {}
    out = []
    for d in sorted(days):
        if d < since:
            continue
        for v in (days[d].get("trade_manager") or {}).values():
            base = v.get("plain_pct", v.get("robot_pct"))
            if v.get(kind + "_pct") is None or base is None:
                continue
            out.append((v[kind + "_pct"] - base, v[kind + "_pct"]))
    return out


def lower_bound(xs: List[float], q: float = 0.05) -> Optional[float]:
    """Bootstrap lower bound (5th percentile) of the mean; fixed seed so the decision is reproducible."""
    if len(xs) < 2:
        return None
    import random
    rnd = random.Random(14122026)
    ms = sorted(mean(rnd.choices(xs, k=len(xs))) for _ in range(BOOT))
    return ms[int(q * BOOT)]


def _judge(rows: List[tuple], was_active: bool) -> dict:
    last = rows[-GRAD_MIN:]
    edge = mean(e for e, _ in last) if last else None
    own = sum(o for _, o in last) if last else None
    lb = lower_bound([e for e, _ in last]) if len(last) >= GRAD_MIN else None
    if len(rows) < GRAD_MIN:
        status = "shadow"
    elif was_active:
        status = "active" if edge >= 0 else "shadow"
    else:
        status = "active" if edge >= GRAD_EDGE and own > 0 and lb is not None and lb > 0 else "shadow"
    return dict(status=status, trades=len(rows), edge_pct=round(edge, 3) if edge is not None else None,
                lower_bound_pct=round(lb, 3) if lb is not None else None, need=max(0, GRAD_MIN - len(rows)))


def update(home: str, now: Optional[datetime] = None) -> List[dict]:
    """Recompute every agent's status. Returns the changes (promoted / demoted) for an alert."""
    now = now or datetime.now(timezone.utc)
    doc = state(home)
    ag = doc.setdefault("agents", {})
    changes = []
    rows = {"desk": desk_rows(home, VERSION_SINCE["desk"]),
            "break_even": manager_rows(home, "break_even", VERSION_SINCE["break_even"]),
            "trailing": manager_rows(home, "trailing", VERSION_SINCE["trailing"])}
    new = {k: _judge(v, (ag.get(k) or {}).get("status") == "active") for k, v in rows.items()}
    both = [k for k in ("break_even", "trailing") if new[k]["status"] == "active"]
    if len(both) == 2:                                    # only one way to manage a trade: keep the better one
        worse = min(both, key=lambda k: new[k]["edge_pct"])
        new[worse]["status"] = "shadow"
    for k, v in new.items():
        old = (ag.get(k) or {}).get("status", "shadow")
        if v["status"] != old:
            v["since"] = now.isoformat(timespec="seconds")
            changes.append(dict(agent=k, name_he=AGENTS_HE[k], status=v["status"], edge_pct=v["edge_pct"]))
            doc.setdefault("log", []).append(dict(time=v["since"], **changes[-1]))
        else:
            v["since"] = (ag.get(k) or {}).get("since")
        ag[k] = dict(v, name_he=AGENTS_HE[k])
    doc["rules"] = dict(min_trades=GRAD_MIN, min_edge_pct=GRAD_EDGE, needs_lower_bound_above_0=True,
                        cost_pct=COST_PCT, version_since=VERSION_SINCE)
    doc["updated"] = now.isoformat(timespec="seconds")
    write_json(_path(home), doc)
    return changes


def desk_reviews(home: str, day: str) -> Dict[str, dict]:
    """Today's Tel Aviv desk decisions for the robot: {symbol: {"at": time, "mult": size multiple}}."""
    from .agents import BUY_BASE_ILS, final_size
    out = {}
    for r in ((read_json(os.path.join(home, "agents.json")) or {}).get("reviews") or {}).values():
        if r.get("market") != "tase" or r.get("day") != day or not r.get("reviewed_at") or "buy" not in r:
            continue
        out[r["symbol"]] = dict(at=r["reviewed_at"], mult=round(min(1.5, final_size(r) / BUY_BASE_ILS), 3))
    return out
