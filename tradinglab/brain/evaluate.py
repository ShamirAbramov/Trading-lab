"""Measure every agent on the journal, and AI vs rules-only on the same signals (owner, section 9).

For each agent with a stance (bull / bear) on cases whose result is known:
- calls, hit rate (bull on a winner, bear on a loser)
- contribution: average result when it said bull minus when it said bear (after cost; results are already net),
  with a 95% bootstrap interval. This is what "adds value" means here: following it would have picked better trades.
- losses avoided: sum of the losses on trades it said bear on;  winners wrongly rejected: sum of gains it said bear on
- by market state (regime) and by week (stability: share of weeks where its bull trades beat its bear trades)
- calls, average latency and model, when recorded
- status: "proven" only if the interval's lower end is above 0 with at least MIN_PROVEN calls; "harmful" if the upper
  end is below 0; otherwise "not proven". A small record is never called proven.

AI vs rules: the rule takes every signal; the AI takes only the ones its judge approved (or sizes them by its
multiple). Same signals, same results, same costs, so the difference is the AI's doing.
"""
from __future__ import annotations

import os
import random
from datetime import datetime
from statistics import mean
from typing import Dict, List, Optional

from ..core.io import write_json
from . import memory

MIN_PROVEN = 30
BOOT = 2000


def _ci(xs: List[float], seed: int = 7) -> Optional[tuple]:
    if len(xs) < 5:
        return None
    rnd = random.Random(seed)
    ms = sorted(mean(rnd.choices(xs, k=len(xs))) for _ in range(BOOT))
    return round(ms[int(0.025 * BOOT)], 3), round(ms[int(0.975 * BOOT)], 3)


def _diff_ci(a: List[float], b: List[float], seed: int = 7) -> Optional[tuple]:
    if len(a) < 3 or len(b) < 3:
        return None
    rnd = random.Random(seed)
    ms = sorted(mean(rnd.choices(a, k=len(a))) - mean(rnd.choices(b, k=len(b))) for _ in range(BOOT))
    return round(ms[int(0.025 * BOOT)], 3), round(ms[int(0.975 * BOOT)], 3)


def _week(t: str) -> str:
    d = datetime.fromisoformat(t[:10])
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


LATE_MIN = 5.0   # a review more than this many minutes after the entry cannot take credit for the whole trade


def judged_return(c: dict) -> Optional[float]:
    """The result an AI voice is judged on, like for like with what it could have changed:
    - a review that came after the entry (review_lag_min > LATE_MIN): only the return from the review on
      (ret_from_review); if that is unknown, the case is NOT used (None)
    - otherwise the whole trade's net result."""
    res = c.get("result") or {}
    if res.get("ret_pct") is None:
        return None
    lag = (c.get("context") or {}).get("review_lag_min")
    if lag is not None and lag > LATE_MIN:
        v = res.get("ret_from_review")
        return float(v) if v is not None else None
    return float(res["ret_pct"])


def agent_records(cs: List[dict]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for c in cs:
        res = judged_return(c)
        if res is None:
            continue
        for name, a in (c.get("agents") or {}).items():
            st = (a or {}).get("stance")
            if st not in ("bull", "bear"):
                continue
            out.setdefault(name, []).append(dict(stance=st, ret=float(res), t=c["t_event"], market=c.get("market"),
                                                 regime=(c.get("context") or {}).get("regime") or "unknown",
                                                 latency_ms=a.get("latency_ms"), model=a.get("model")))
    return out


def score_agent(rows: List[dict]) -> dict:
    bull = [r["ret"] for r in rows if r["stance"] == "bull"]
    bear = [r["ret"] for r in rows if r["stance"] == "bear"]
    right = sum(1 for r in rows if (r["stance"] == "bull") == (r["ret"] > 0))
    contrib = round(mean(bull) - mean(bear), 3) if bull and bear else None
    ci = _diff_ci(bull, bear)
    by_regime = {}
    for reg in sorted({r["regime"] for r in rows}):
        rr = [r for r in rows if r["regime"] == reg]
        b1 = [r["ret"] for r in rr if r["stance"] == "bull"]
        b0 = [r["ret"] for r in rr if r["stance"] == "bear"]
        by_regime[reg] = dict(n=len(rr), bull_avg=round(mean(b1), 3) if b1 else None,
                              bear_avg=round(mean(b0), 3) if b0 else None)
    weeks = {}
    for r in rows:
        weeks.setdefault(_week(r["t"]), []).append(r)
    wk_ok = wk_n = 0
    for rr in weeks.values():
        b1 = [r["ret"] for r in rr if r["stance"] == "bull"]
        b0 = [r["ret"] for r in rr if r["stance"] == "bear"]
        if b1 and b0:
            wk_n += 1
            wk_ok += mean(b1) > mean(b0)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    if ci and len(rows) >= MIN_PROVEN and ci[0] > 0:
        status = "proven"
    elif ci and len(rows) >= MIN_PROVEN and ci[1] < 0:
        status = "harmful"
    else:
        status = "not_proven"
    return dict(calls=len(rows), right_pct=round(100 * right / len(rows), 1) if rows else None,
                bull_n=len(bull), bear_n=len(bear),
                bull_avg_pct=round(mean(bull), 3) if bull else None, bear_avg_pct=round(mean(bear), 3) if bear else None,
                contribution_pct=contrib, contribution_ci=ci,
                losses_avoided_pct=round(-sum(x for x in bear if x < 0), 3),
                winners_rejected_pct=round(sum(x for x in bear if x > 0), 3),
                by_regime=by_regime, weeks=wk_n, weeks_bull_beat_bear=wk_ok,
                stability=round(wk_ok / wk_n, 2) if wk_n else None,
                avg_latency_ms=round(mean(lat)) if lat else None,
                models=sorted({r["model"] for r in rows if r.get("model")}),
                status=status, need=max(0, MIN_PROVEN - len(rows)))


def ai_vs_rules(cs: List[dict]) -> dict:
    """Like for like: the same signals the AI judge saw, each measured on the SAME return for both arms (judged_return:
    from the judge's decision on when it came after the entry). rules = take all; ai = take approved. Cases where the
    return from the decision is unknown are left out of both arms and counted."""
    seen = [c for c in cs if (c.get("result") or {}).get("ret_pct") is not None and "judge" in (c.get("agents") or {})]
    rows = [c for c in seen if judged_return(c) is not None]
    allr = [judged_return(c) for c in rows]
    appr = [judged_return(c) for c in rows if c["agents"]["judge"].get("stance") == "bull"]
    rej = [judged_return(c) for c in rows if c["agents"]["judge"].get("stance") == "bear"]
    out = dict(n=len(rows), left_out_late_no_price=len(seen) - len(rows),
               basis="return from the AI decision on (same for both arms)", rules=dict(n=len(allr), sum_pct=round(sum(allr), 3), avg_pct=round(mean(allr), 3) if allr else None),
               ai=dict(n=len(appr), sum_pct=round(sum(appr), 3), avg_pct=round(mean(appr), 3) if appr else None),
               rejected=dict(n=len(rej), sum_pct=round(sum(rej), 3), avg_pct=round(mean(rej), 3) if rej else None))
    out["ai_minus_rules_sum_pct"] = round(out["ai"]["sum_pct"] - out["rules"]["sum_pct"], 3)
    out["ci_approved_minus_rejected"] = _diff_ci(appr, rej)
    lo, hi = out["ci_approved_minus_rejected"] or (None, None)
    enough = len(rows) >= MIN_PROVEN
    out["verdict"] = ("ai_better" if enough and lo is not None and lo > 0 else
                      "ai_worse" if enough and hi is not None and hi < 0 else "not_proven")
    out["note"] = ("same signals, same results, same costs; the difference is what the judge kept or dropped"
                   + ("" if len(rows) >= MIN_PROVEN else f"; only {len(rows)} results so far, need {MIN_PROVEN}"))
    return out


MIN_WEEKS = 20


MAX_OPEN = 1        # one paper account, 100% of it per trade: a second signal while one is open cannot be booked
MANAGER_ACTIONS = {"enter": True, "wait": False, "reject": False}


def _ai_takes(c: dict) -> Optional[bool]:
    """The AI policy's own action. The decision manager REPLACES the judge's approve/reject once it decides
    (decision.action enter/wait/reject); before that the AI book is the desk judge (bull = take)."""
    act = (c.get("decision") or {}).get("action")
    if act in MANAGER_ACTIONS:
        return MANAGER_ACTIONS[act]
    j = (c.get("agents") or {}).get("judge")
    if j is None:
        return None
    return j.get("stance") == "bull"


def _policy_return(c: dict) -> Optional[float]:
    """Like judged_return, but a late review with no price from the review on stays in: the AI could not change a
    trade it reviewed after the fact at a known price, so BOTH books carry the whole trade (difference 0) instead of
    the case dropping out of the denominator."""
    r = judged_return(c)
    if r is None and (c.get("result") or {}).get("ret_pct") is not None:
        return float(c["result"]["ret_pct"])
    return r


def _held_until(c: dict) -> str:
    return c.get("t_result") or f"{c['t_event'][:10]}T23:59:59+00:00"


def paired_policy(cs: List[dict]) -> dict:
    """R2 / item 11: policy against policy, not approved against rejected. Two paper books on the same signals, the
    same account and the same costs: RULES takes every signal it has capital for; AI takes the ones its policy takes
    (the decision manager's action once it decides, else the desk judge) and holds cash otherwise (a skip earns 0).
    One account at 100% per trade: while a book holds a position (until the result is known, else the end of that
    day) it cannot book another, so two simultaneous signals never sum two full returns. Late reviews: judged from
    the review on; with no price from the review on, both books carry the whole trade. The unit of evidence is the
    calendar week: weekly differences are resampled as blocks, nothing is called better before MIN_WEEKS weeks."""
    rows = sorted((c for c in cs if _ai_takes(c) is not None and _policy_return(c) is not None),
                  key=lambda c: c["t_event"])
    weeks: Dict[str, list] = {}
    busy = {"rules": "", "ai": ""}
    skipped = {"rules": 0, "ai": 0}
    for c in rows:
        r = _policy_return(c)
        w = weeks.setdefault(_week(c["t_event"]), [0.0, 0.0, 0])
        w[2] += 1
        for book, takes in (("rules", True), ("ai", _ai_takes(c))):
            if not takes:
                continue
            if busy[book] and busy[book] > c["t_event"]:
                skipped[book] += 1
                continue
            busy[book] = _held_until(c)
            w[0 if book == "rules" else 1] += r
    diffs = [v[1] - v[0] for _, v in sorted(weeks.items())]
    ci = _ci(diffs, seed=17) if len(diffs) >= 5 else None
    out = dict(weeks=len(weeks), signals=len(rows), need_weeks=MIN_WEEKS, max_open=MAX_OPEN,
               skipped_no_capital=skipped,
               rules_total_pct=round(sum(v[0] for v in weeks.values()), 3),
               ai_total_pct=round(sum(v[1] for v in weeks.values()), 3),
               mean_weekly_diff_pct=round(mean(diffs), 4) if diffs else None, ci_weekly_diff=ci,
               weeks_ai_better=sum(1 for d in diffs if d > 0), weeks_ai_worse=sum(1 for d in diffs if d < 0),
               by_week={k: dict(rules=round(v[0], 3), ai=round(v[1], 3), n=v[2]) for k, v in sorted(weeks.items())[-12:]})
    if len(weeks) < MIN_WEEKS or not ci:
        out["verdict"] = "not_proven"
        out["why_he"] = f"רק {len(weeks)} שבועות עם סיגנלים, צריך לפחות {MIN_WEEKS}"
    elif ci[0] > 0:
        out["verdict"], out["why_he"] = "ai_better", "ה-AI הרוויח יותר מהחוקים ברוב השבועות, ורווח הסמך מעל אפס"
    elif ci[1] < 0:
        out["verdict"], out["why_he"] = "ai_worse", "ה-AI הרוויח פחות מהחוקים, ורווח הסמך מתחת לאפס"
    else:
        out["verdict"], out["why_he"] = "not_proven", "אין הבדל מובהק בין ה-AI לחוקים"
    return out


def _weights_at(cs: List[dict], t: str) -> Dict[str, float]:
    """Decision-manager weights from the cases whose results were known before t (point in time)."""
    known = [c for c in cs if c.get("t_result") and c["t_result"] <= t]
    out = {}
    for name, rows in agent_records(known).items():
        sc = score_agent(rows)
        ci = sc.get("contribution_ci")
        out[name] = max(0.0, ci[0]) if sc["status"] == "proven" and ci else 0.0
    return out


def _policy_take(c: dict, w: Dict[str, float], drop: Optional[str] = None) -> bool:
    """The decision manager's rule on recorded stances: weighted vote of proven agents; none proven -> take (rule)."""
    net, used = 0.0, False
    for name, a in (c.get("agents") or {}).items():
        if name == drop or name == "judge":
            continue
        ww = w.get(name, 0.0)
        if ww and a.get("stance") in ("bull", "bear"):
            used = True
            conf = float(a.get("confidence") or 50) / 100
            net += ww * conf * (1 if a["stance"] == "bull" else -1)
    return net > 0 if used else True


def ablation(cs: List[dict]) -> dict:
    """Item 15: does each agent actually help? Same signals, same returns (judged_return), weekly blocks.
    - drop_one: the decision manager with all agents vs the same manager without agent X (weights recomputed point
      in time at the start of each week). Positive = the policy is better WITH the agent.
    - follow_only: take a signal only when agent X said bull, vs taking every signal (rules). Positive = X's bull
      calls pick better trades than taking everything.
    An agent "helps" only with MIN_WEEKS weeks and a block interval above 0."""
    rows = sorted((c for c in cs if judged_return(c) is not None and c.get("agents")), key=lambda c: c["t_event"])
    names = sorted({k for c in rows for k in c["agents"] if k != "judge"})
    wk_w: Dict[str, Dict[str, float]] = {}
    for c in rows:
        wk = _week(c["t_event"])
        if wk not in wk_w:
            wk_w[wk] = _weights_at(cs, c["t_event"])

    def weekly(take) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for c in rows:
            wk = _week(c["t_event"])
            out[wk] = out.get(wk, 0.0) + (judged_return(c) if take(c, wk) else 0.0)
        return out

    def compare(a: Dict[str, float], b: Dict[str, float]) -> dict:
        ks = sorted(set(a) | set(b))
        d = [a.get(k, 0.0) - b.get(k, 0.0) for k in ks]
        ci = _ci(d, seed=23) if len(d) >= 5 else None
        verdict = ("helps" if len(ks) >= MIN_WEEKS and ci and ci[0] > 0 else
                   "hurts" if len(ks) >= MIN_WEEKS and ci and ci[1] < 0 else "not_proven")
        return dict(weeks=len(ks), total_diff_pct=round(sum(d), 3), weeks_better=sum(1 for x in d if x > 0),
                    weeks_worse=sum(1 for x in d if x < 0), ci_weekly=ci, verdict=verdict)

    full = weekly(lambda c, wk: _policy_take(c, wk_w[wk]))
    rules = weekly(lambda c, wk: True)
    out = dict(signals=len(rows), weeks=len(full), need_weeks=MIN_WEEKS,
               manager_vs_rules=compare(full, rules), drop_one={}, follow_only={})
    for n in names:
        out["drop_one"][n] = compare(full, weekly(lambda c, wk, n=n: _policy_take(c, wk_w[wk], drop=n)))
        out["follow_only"][n] = compare(weekly(lambda c, wk, n=n: (c["agents"].get(n) or {}).get("stance") == "bull"), rules)
    if "judge" in {k for c in rows for k in c["agents"]}:
        out["follow_only"]["judge"] = compare(weekly(lambda c, wk: (c["agents"].get("judge") or {}).get("stance") == "bull"), rules)
    return out


def agents_at(home: str, as_of: str) -> dict:
    """Only what the decision manager needs (each agent's status and contribution interval) as of a moment, cached.
    The record can only change when a new result becomes known, so the cache key is the number of results known by
    as_of and the latest time one became known. Keeps decisions fast as the journal grows (item 38 runtime)."""
    from ..core.io import read_json, write_json
    outs = memory.load(home, as_of, kinds=["outcome"])
    key = f"{len(outs)}|{max((o['t_known'] for o in outs), default='')}"
    path = os.path.join(home, "memory", "eval_cache.json")
    cache = read_json(path) or {}
    if key in cache:
        return dict(cache[key], cached=True)
    cs = memory.cases(home, as_of)
    doc = dict(agents={k: score_agent(v) for k, v in sorted(agent_records(cs).items())},
               with_result=sum(1 for c in cs if c.get("result")))
    for a in doc["agents"].values():
        a.pop("by_regime", None)
    cache[key] = doc
    if len(cache) > 60:
        cache = dict(list(cache.items())[-60:])
    try:
        write_json(path, cache)
    except OSError:
        pass
    return doc


def run(home: str, as_of: Optional[str] = None, save: bool = True) -> dict:
    cs = memory.cases(home, as_of)
    recs = agent_records(cs)
    agents = {k: score_agent(v) for k, v in sorted(recs.items())}
    ranking = sorted(agents, key=lambda k: (agents[k]["status"] != "proven",
                                            -(agents[k]["contribution_pct"] if agents[k]["contribution_pct"] is not None else -99)))
    doc = dict(as_of=as_of, cases=len(cs), with_result=sum(1 for c in cs if c.get("result")),
               agents=agents, ranking=ranking, ai_vs_rules=ai_vs_rules(cs), paired_policy=paired_policy(cs),
               memory=memory.stats(home),
               rules=dict(min_proven=MIN_PROVEN, interval="95% bootstrap", results_are="after cost"))
    if save:
        write_json(os.path.join(home, "brain.json"), doc)
    return doc
