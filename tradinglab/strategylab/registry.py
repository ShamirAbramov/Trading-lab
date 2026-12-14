"""Strategy lifecycle (spec section 13): research -> historical -> independent -> virtual -> evaluation -> approved.

Each strategy version is identified by a hash of its written rule and parameters. A changed rule is a NEW version that
starts again at research; old versions and their results are kept, and `rollback` makes an earlier version the
current one again. The registry only records and decides stages from measured results; it never edits trading
rules by itself, and 'approved' means approved for controlled VIRTUAL use only (no real money anywhere).

Gates (all after costs, R = return net of fees / (risk + fees)):
  research -> historical    >= 300 development trades simulated
  historical -> independent walk-forward out-of-sample expectancy >= 0.03R, 95% day-bootstrap lower bound > 0,
                            still > 0 at 0.3% round-trip fees, both halves of the period > 0,
                            and FDR-adjusted p < 0.10 across all configurations tested
  independent -> virtual    hold-out (never used to build or choose) expectancy > 0 with one-sided p < 0.10
  virtual -> evaluation     >= 40 virtual (forward paper) trades
  evaluation -> approved    >= 100 virtual trades, 95% lower bound of expectancy > 0
Demotion to research: a virtual/evaluation/approved version whose last 40 virtual trades average < 0 with a 90% upper
bound below 0, or any stage when a re-run of the historical gate fails. Every change is written to `history`."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Dict, List, Optional

STAGES = ["research", "historical", "independent", "virtual", "evaluation", "approved", "rejected"]
STAGE_HE = {"research": "מחקר", "historical": "עבר בדיקה היסטורית", "independent": "עבר בדיקה עצמאית",
            "virtual": "מסחר וירטואלי", "evaluation": "הערכת ביצועים", "approved": "מאושר לשימוש וירטואלי מבוקר",
            "rejected": "נפסל"}


def version_of(rule: str, params: Optional[dict] = None, code_rev: str = "") -> str:
    h = hashlib.sha256(json.dumps(dict(rule=rule, params=params or {}, code=code_rev), sort_keys=True).encode())
    return h.hexdigest()[:10]


def empty() -> dict:
    return dict(updated=None, strategies={}, history=[])


def _now(now: Optional[str]) -> str:
    return now or datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(reg: dict, sid: str, ver: str, frm: str, to: str, why: str, now: Optional[str]):
    reg["history"].append(dict(at=_now(now), strategy=sid, version=ver, from_stage=frm, to_stage=to, why=why))


def ensure(reg: dict, sid: str, rule: str, params: Optional[dict] = None, he: str = "", family: str = "",
           code_rev: str = "", now: Optional[str] = None) -> dict:
    """Register (or find) the current version of a strategy. A new rule text = a new version at 'research'."""
    ver = version_of(rule, params, code_rev)
    s = reg["strategies"].setdefault(sid, dict(current=None, versions={}, he=he, family=family))
    s["he"], s["family"] = he or s.get("he", ""), family or s.get("family", "")
    if ver not in s["versions"]:
        s["versions"][ver] = dict(rule=rule, params=params or {}, stage="research", results={}, reasons=[],
                                  created=_now(now))
        _log(reg, sid, ver, "", "research", "new version", now)
    if s["current"] != ver:
        s["previous"] = s["current"]
        s["current"] = ver
    return s["versions"][ver]


def _set(reg, sid, ver, stage, why, now):
    v = reg["strategies"][sid]["versions"][ver]
    if v["stage"] != stage:
        _log(reg, sid, ver, v["stage"], stage, why, now)
        v["stage"] = stage
    v["reasons"] = [why]


def historical_gate(r: Optional[dict]) -> (bool, str):
    if not r or r.get("n", 0) < 300:
        return False, f"מעט מדי עסקאות במחקר ({(r or {}).get('n', 0)} < 300)"
    fails = []
    if not r.get("exp_r", -1) >= 0.03:
        fails.append(f"תוחלת {r.get('exp_r'):+.3f}R מתחת ל-0.03R")
    if not r.get("ci_lo", -1) > 0:
        fails.append(f"רווח הסמך התחתון {r.get('ci_lo'):+.3f}R לא מעל 0")
    if not r.get("fee30", -1) > 0:
        fails.append("לא רווחית בעלות 0.3%")
    if not (r.get("h1", -1) > 0 and r.get("h2", -1) > 0):
        fails.append("לא חיובית בשני חצאי התקופה")
    if not r.get("p_fdr", 1) < 0.10:
        fails.append(f"לא מובהקת אחרי תיקון לריבוי ניסויים (p={r.get('p_fdr')})")
    return (not fails), "; ".join(fails) or "עברה את הבדיקה ההיסטורית"


def independent_gate(r: Optional[dict]) -> (bool, str):
    if not r or r.get("n", 0) < 50:
        return False, "אין מספיק עסקאות בתקופה העצמאית"
    if r.get("exp_r", -1) > 0 and r.get("p", 1) < 0.10:
        return True, f"חיובית בתקופה העצמאית ({r['exp_r']:+.3f}R)"
    return False, f"לא חיובית בתקופה העצמאית ({r.get('exp_r', 0):+.3f}R, p={r.get('p')})"


def apply_research(reg: dict, sid: str, dev: Optional[dict], hold: Optional[dict], now: Optional[str] = None,
                   config: str = "") -> str:
    """Move the current version through the historical and independent gates from a research run."""
    s = reg["strategies"][sid]
    ver = s["current"]
    v = s["versions"][ver]
    v["results"]["dev"] = dev
    v["results"]["holdout"] = hold
    v["results"]["config"] = config
    if v["stage"] in ("virtual", "evaluation", "approved"):
        ok, why = historical_gate(dev)
        if not ok:
            _set(reg, sid, ver, "research", "הוחזרה למחקר: " + why, now)
        return reg["strategies"][sid]["versions"][ver]["stage"]
    ok, why = historical_gate(dev)
    if not ok:
        _set(reg, sid, ver, "rejected" if dev and dev.get("n", 0) >= 300 else "research", why, now)
        return v["stage"]
    _set(reg, sid, ver, "historical", why, now)
    ok, why2 = independent_gate(hold)
    if ok:
        _set(reg, sid, ver, "independent", why2, now)
    else:
        v["reasons"] = [why, why2]
    return v["stage"]


def apply_virtual(reg: dict, sid: str, rs: List[float], now: Optional[str] = None) -> str:
    """Forward paper results (R per closed virtual trade, oldest first) for the current version."""
    import random
    from statistics import mean
    s = reg["strategies"][sid]
    ver = s["current"]
    v = s["versions"][ver]
    v["results"]["virtual"] = dict(n=len(rs), exp_r=round(mean(rs), 4) if rs else None)
    st = v["stage"]
    if st not in ("independent", "virtual", "evaluation", "approved"):
        return st
    if st == "independent":
        _set(reg, sid, ver, "virtual", "מתחילה מסחר וירטואלי", now)
        st = "virtual"
    last = rs[-40:]
    if len(last) >= 40:
        rnd = random.Random(7)
        boots = sorted(mean(rnd.choice(last) for _ in last) for _ in range(1000))
        if mean(last) < 0 and boots[900] < 0:
            _set(reg, sid, ver, "research", f"הביצועים הוירטואליים הידרדרו (40 אחרונות {mean(last):+.3f}R)", now)
            return "research"
    if st == "virtual" and len(rs) >= 40:
        _set(reg, sid, ver, "evaluation", f"{len(rs)} עסקאות וירטואליות", now)
        st = "evaluation"
    if st == "evaluation" and len(rs) >= 100:
        rnd = random.Random(11)
        boots = sorted(mean(rnd.choice(rs) for _ in rs) for _ in range(1000))
        if boots[25] > 0:
            _set(reg, sid, ver, "approved", f"{len(rs)} עסקאות, תוחלת {mean(rs):+.3f}R, גבול תחתון מעל 0", now)
    return reg["strategies"][sid]["versions"][ver]["stage"]


def rollback(reg: dict, sid: str, to_version: Optional[str] = None, now: Optional[str] = None) -> str:
    s = reg["strategies"][sid]
    target = to_version or s.get("previous")
    if not target or target not in s["versions"]:
        raise ValueError("no earlier version to roll back to")
    cur = s["current"]
    s["previous"], s["current"] = cur, target
    _log(reg, sid, target, f"version {cur}", f"version {target}", "rollback", now)
    return target


def active(reg: dict, stages=("virtual", "evaluation", "approved")) -> Dict[str, str]:
    return {sid: s["current"] for sid, s in reg["strategies"].items()
            if s["current"] and s["versions"][s["current"]]["stage"] in stages}


def summary_he(reg: dict) -> List[dict]:
    out = []
    for sid, s in sorted(reg["strategies"].items()):
        v = s["versions"][s["current"]]
        dev = (v.get("results") or {}).get("dev") or {}
        hold = (v.get("results") or {}).get("holdout") or {}
        out.append(dict(id=sid, he=s.get("he", ""), family=s.get("family", ""), version=s["current"],
                        stage=v["stage"], stage_he=STAGE_HE[v["stage"]], reasons=v.get("reasons", []),
                        config=(v.get("results") or {}).get("config", ""),
                        dev_n=dev.get("n"), dev_exp_r=dev.get("exp_r"), dev_ci=[dev.get("ci_lo"), dev.get("ci_hi")],
                        hold_n=hold.get("n"), hold_exp_r=hold.get("exp_r")))
    return out
