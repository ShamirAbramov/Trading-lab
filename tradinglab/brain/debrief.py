"""Stage 3: automatic debrief after every closed trade (owner, section 4). RECORD ONLY.

For each case in the journal with a result and no debrief yet, using only what the journal holds:
  justified       was the entry backed by the information then (rule fired, data not blocked, not expired,
                  proven agents not against it)?
  timing          early / late / unknown, from the path (best and worst move) when it is known
  execution       slippage between the signal level and the fill, when known
  stop_fit        the stop vs the stock's normal move, when known
  fees_flipped    the trade made money before costs and lost after them
  agents_right / agents_wrong   who called it, by stance vs result
  cause           "fault" (a data or system problem), "bad_decision" (the rules said no and it went in anyway, or it
                  was entered on blocked/expired data), "normal_risk" (rules followed, the loss stayed within the stop),
                  "good" (made money)
Owner: "אין להסיק שהחלטה הייתה שגויה רק משום שהעסקה הפסידה" -> a loss with the rules followed is "normal_risk".
Each lesson is stored as a HYPOTHESIS (kind "lesson", status "hypothesis"), never as a trading rule.
"""
from __future__ import annotations

from typing import List, Optional

from . import memory

FAULT_EXITS = {"carry_over", "error", "kill_switch", "stale"}
LESSONS = {   # key -> the hypothesis text; the research lab maps keys to tests (lab.LESSON_TESTS)
    "fees_flipped": "העמלות הפכו עסקה מרוויחה להפסדית: לבדוק סף מינימלי של מרחק סטופ ביחס לעלות",
    "late": "כמעט אין תנועה לטובתנו אחרי הכניסה: לבדוק אם מאפייני הסיגנל מנבאים מיצוי",
    "early": "המחיר הלך מיד נגדנו: לבדוק אם המתנה לנר אישור הייתה משפרת",
    "tight_stop": "הסטופ קטן מהתנודה הרגילה: לבדוק סטופ ביחס לתנודתיות",
    "fault": "תקלה ולא החלטה: לבדוק את הסיבה הטכנית",
}
COST_PCT = {"tase": 0.35, "us": 0.25}


def debrief_case(c: dict) -> dict:
    res = c.get("result") or {}
    ret = float(res["ret_pct"])
    dec = c.get("decision") or {}
    ctx = c.get("context") or {}
    feats = c.get("features") or {}
    dq = ctx.get("data_quality")
    agents = c.get("agents") or {}
    win = ret > 0
    right = sorted(k for k, a in agents.items() if a.get("stance") in ("bull", "bear") and (a["stance"] == "bull") == win)
    wrong = sorted(k for k, a in agents.items() if a.get("stance") in ("bull", "bear") and (a["stance"] == "bull") != win)
    manager = dec.get("manager_action")
    justified = not (dq == "block" or manager == "reject" or dec.get("expired"))
    cost = res.get("cost_pct") if res.get("cost_pct") is not None else COST_PCT.get(c.get("market"), 0.25)
    gross = ret + float(cost)
    fees_flipped = gross > 0 >= ret
    mfe, mae = res.get("mfe_pct"), res.get("mae_pct")
    risk = feats.get("risk_pct") or feats.get("stop_pct")
    timing = "unknown"
    if mfe is not None and mae is not None and risk:
        if mae <= -0.8 * risk and ret <= 0 and mfe < 0.3 * risk:
            timing = "early"                       # went straight against us: the move had not started
        elif mfe < 0.2 * risk and ret <= 0:
            timing = "late"                        # almost no move our way after entry: the move was already done
        else:
            timing = "ok"
    slip = feats.get("fill_slip_pct")
    stop_fit = None
    if feats.get("stop_pct") is not None and feats.get("vol_pct"):
        r = feats["stop_pct"] / feats["vol_pct"]
        stop_fit = "tight" if r < 1 else "wide" if r > 4 else "ok"
    exit_reason = res.get("exit_reason")
    if exit_reason in FAULT_EXITS:
        cause = "fault"
    elif not justified:
        cause = "bad_decision"
    elif win:
        cause = "good"
    else:
        cause = "normal_risk"
    keys = [k for k, on in (("fees_flipped", fees_flipped), ("late", timing == "late"), ("early", timing == "early"),
                            ("tight_stop", stop_fit == "tight" and not win), ("fault", cause == "fault")) if on]
    lessons = [LESSONS[k] for k in keys]
    return dict(key=c["key"], symbol=c.get("symbol"), market=c.get("market"), strategy=c.get("strategy"),
                ret_pct=ret, gross_pct=round(gross, 3), cause=cause, justified=justified, timing=timing,
                slip_pct=slip, stop_fit=stop_fit, fees_flipped=fees_flipped, agents_right=right, agents_wrong=wrong,
                exit_reason=exit_reason, hypotheses_he=lessons, lesson_keys=keys)


def run(home: str, as_of: Optional[str] = None) -> List[dict]:
    """Debrief every closed case not debriefed yet; store each as a hypothesis record. Returns the new ones."""
    done = {r["key"] for r in memory.load(home, kinds=["lesson"])}
    out, recs = [], []
    for c in memory.cases(home, as_of):
        if not c.get("result") or c["result"].get("ret_pct") is None or not c.get("t_result"):
            continue
        if "trade" not in c["kinds"] and "signal" not in c["kinds"]:
            continue
        k = "debrief:" + c["key"]
        if k in done:
            continue
        d = debrief_case(c)
        out.append(d)
        recs.append(dict(kind="lesson", key=k, t_event=c["t_event"], t_known=c["t_result"], market=c.get("market"),
                         symbol=c.get("symbol"), strategy=c.get("strategy"),
                         decision=dict(action="debrief", status="hypothesis", cause=d["cause"]), debrief=d))
    if recs:
        memory.append(home, recs)
    return out


def summary(home: str, as_of: Optional[str] = None, last: int = 30) -> dict:
    ls = [r.get("debrief") or {} for r in memory.load(home, as_of, kinds=["lesson"]) if r.get("debrief")]
    by = {}
    for d in ls:
        by[d.get("cause")] = by.get(d.get("cause"), 0) + 1
    hyp, keyed = {}, {}
    for d in ls:
        for h in d.get("hypotheses_he") or []:
            hyp[h] = hyp.get(h, 0) + 1
        for k in d.get("lesson_keys") or []:
            keyed[k] = keyed.get(k, 0) + 1
    return dict(n=len(ls), by_cause=by, fees_flipped=sum(1 for d in ls if d.get("fees_flipped")), lesson_counts=keyed,
                hypotheses=[dict(he=h, seen=n, status="hypothesis") for h, n in sorted(hyp.items(), key=lambda x: -x[1])],
                recent=ls[-last:])
