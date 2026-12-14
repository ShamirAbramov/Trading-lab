"""Stage 3: the decision manager (owner, section 2). Replaces "approve / reject" with a reasoned decision. RECORD ONLY.

It takes the desk's review (every analyst's stance), the data-quality verdict, similar past cases and the measured
record of each agent (brain.json), and writes:
  action           enter | wait | reject   (hold / exit are for open trades, see manage())
  strategy, reasons_he, support, against, contradictions, missing
  scenario_up / scenario_down, entry, invalidation (where the idea is wrong), risk_pct
  expected_net_pct only when the similar cases are many enough and their interval excludes 0; else None + why
  quality_score 0-100 (score.py) with its full breakdown. It is NOT a probability of success.
  expires_at       after this time the decision is void ("אל תבצע עסקה על סמך ניתוח שהגיע באיחור")
  weights          how much each voice counted, and why

Rules (no simple majority vote):
- An agent's stance counts only if evaluate.py marked it "proven"; its weight is the lower end of its contribution
  interval. "not_proven" agents are shown but weigh 0. "harmful" agents weigh 0 and are flagged.
- No proven agent -> the manager does not invent an edge: it follows the strategy's own rule, and says so.
- Data-quality "block" -> wait. Expired -> reject. Doing nothing is a legitimate decision.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Dict, Optional

from . import score as scoring

VERSION = "decision-1"
EXPIRY_MIN = {"tase": 60, "us": 15}
MIN_EXPECTED_N = 30


def _t(s: str) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def weights(evaluation: Optional[dict]) -> Dict[str, dict]:
    out = {}
    for name, a in ((evaluation or {}).get("agents") or {}).items():
        ci = a.get("contribution_ci")
        st = a.get("status")
        w = max(0.0, ci[0]) if st == "proven" and ci else 0.0
        out[name] = dict(weight=round(w, 3), status=st, calls=a.get("calls"),
                         why="מוכח: משקל לפי הגבול התחתון של התרומה" if w > 0 else
                         "מזיק: לא נספר" if st == "harmful" else f"לא הוכח עדיין ({a.get('calls') or 0} קריאות עם תוצאה): לא נספר")
    return out


def _expected(similar: Optional[dict]) -> tuple:
    if not similar or not similar.get("n"):
        return None, "אין מקרים דומים עם תוצאה"
    n = similar["n"]
    if n < MIN_EXPECTED_N or similar.get("ci") is None:
        return None, f"רק {n} מקרים דומים, לא מספיק כדי להעריך תוחלת"
    lo, hi = similar["ci"]
    if lo <= 0 <= hi:
        return None, "התוחלת של המקרים הדומים לא שונה מאפס"
    return similar.get("avg_pct"), f"ממוצע {n} מקרים דומים אחרי עלויות"


def decide(review: dict, setup: dict, evaluation: Optional[dict] = None, similar: Optional[dict] = None,
           data_quality: Optional[dict] = None, now: Optional[datetime] = None) -> dict:
    market = review.get("market") or "us"
    sig = review.get("signal_time")
    now = now or (_t(review["reviewed_at"]) if review.get("reviewed_at") else _t(sig))
    expires = _t(sig) + timedelta(minutes=EXPIRY_MIN.get(market, 15)) if sig else None
    w = weights(evaluation)
    reports = dict(review.get("reports") or {})
    support, against, missing, contra = [], [], [], []
    net = 0.0
    used = {}
    for name, rep in reports.items():
        st, conf = rep.get("stance"), float(rep.get("confidence") or 50) / 100
        line = dict(agent=name, role_he=rep.get("role_he"), confidence=rep.get("confidence"), reason_he=rep.get("reason_he"))
        if st == "bull":
            support.append(line)
        elif st == "bear":
            against.append(line)
        else:
            missing.append(dict(agent=name, he=f"{rep.get('role_he') or name}: ניטרלי / אין מספיק מידע"))
        ww = (w.get(name) or {}).get("weight", 0.0)
        if ww and st in ("bull", "bear"):
            net += ww * conf * (1 if st == "bull" else -1)
            used[name] = ww
    strong_bull = [s["agent"] for s in support if (s["confidence"] or 0) >= 60]
    strong_bear = [s["agent"] for s in against if (s["confidence"] or 0) >= 60]
    if strong_bull and strong_bear:
        contra.append(dict(bull=strong_bull, bear=strong_bear, he="אנליסטים בטוחים בעצמם חלוקים"))
    if not (review.get("ml") or {}).get("prob"):
        missing.append(dict(agent="ml", he="אין הערכת למידת מכונה"))
    if not similar or not similar.get("n"):
        missing.append(dict(agent="memory", he="אין מקרים דומים עם תוצאה"))
    dq = (data_quality or {}).get("verdict") or "unknown"
    if dq in ("unknown", "too_early"):
        missing.append(dict(agent="data", he="איכות הנתונים לא נבדקה עד הסוף"))

    long = review.get("side") != "short"
    price, stop, target = setup.get("price"), setup.get("stop"), setup.get("target")
    risk_pct = round(abs(price - stop) / price * 100, 3) if price and stop else None
    exp, exp_why = _expected(similar)

    reasons = []
    if expires and now > expires:
        action = "reject"
        reasons.append(f"האיתות פג ב-{expires.strftime('%H:%M')} UTC: לא נכנסים על ניתוח שהגיע באיחור")
    elif dq == "block":
        action = "wait"
        reasons.append("הנתונים לא אמינים כרגע (" + "; ".join(i.get("he", "") for i in (data_quality or {}).get("issues") or []) + ")")
    elif not used:
        action = "enter"
        reasons.append("אף סוכן עוד לא הוכיח ערך, אז ההחלטה לפי כלל האסטרטגיה עצמו")
    elif net > 0:
        action = "enter"
        reasons.append("הסוכנים שהוכיחו ערך תומכים בעסקה")
    elif net < 0:
        action = "reject"
        reasons.append("הסוכנים שהוכיחו ערך נגד העסקה")
    else:
        action = "wait"
        reasons.append("הסוכנים שהוכיחו ערך מאוזנים: אין יתרון ברור")
    if contra:
        reasons.append("יש סתירה בין אנליסטים: " + ", ".join(contra[0]["bull"]) + " מול " + ", ".join(contra[0]["bear"]))

    sc = scoring.score(dict(data_quality=dq, setup=setup, side=review.get("side"), similar=similar, reports=reports,
                            weights=w, market=market))
    return dict(
        action=action, strategy=setup.get("strategy_key") or review.get("strategy"), reasons_he=reasons,
        support=support, against=against, contradictions=contra, missing=missing,
        entry=price, invalidation=stop, scenario_up=dict(price=target, he="מגיע ליעד") if target else None,
        scenario_down=dict(price=stop, he="נוגע בסטופ: הרעיון בטל") if stop else None,
        risk_pct=risk_pct, expected_net_pct=exp, expected_why_he=exp_why,
        quality_score=sc["score"], score_parts=sc["parts"], score_note_he=sc["note_he"],
        expires_at=expires.isoformat(timespec="seconds") if expires else None,
        weights=w, net_vote=round(net, 4), data_quality=dq, long=long,
        expired=bool(expires and now > expires),
        mode="record_only", version=VERSION)


def manage(position: dict, price: float, now: datetime, plan: dict) -> dict:
    """An open trade (owner, section 1 'trade manager'): hold / exit / partial / move stop. Never adds risk.
    position: entry, stop, side; plan: target, expires_at (end of the trading window) and the entry reasons'
    invalidation level. Pure rules, record only."""
    long = position.get("side", "long") != "short"
    e, s = float(position["entry"]), float(position["stop"])
    r = abs(e - s) or 1e-9
    move = (price - e) if long else (e - price)
    rmult = move / r
    out = dict(r_multiple=round(rmult, 2), action="hold", new_stop=None, reasons_he=[])
    if (long and price <= s) or (not long and price >= s):
        out.update(action="exit", reasons_he=["המחיר בסטופ: הרעיון בטל"])
        return out
    inv = plan.get("invalidation")
    if inv is not None and ((long and price < inv) or (not long and price > inv)):
        out.update(action="exit", reasons_he=["התנאי שבגללו נכנסנו כבר לא מתקיים"])
        return out
    if plan.get("expires_at") and now >= _t(plan["expires_at"]):
        out.update(action="exit", reasons_he=["נגמר חלון הזמן של העסקה"])
        return out
    tgt = plan.get("target")
    if tgt and ((long and price >= tgt) or (not long and price <= tgt)):
        out.update(action="exit", reasons_he=["הגיע ליעד"])
        return out
    if rmult >= 1.0:
        new = e + (0.5 * move if long else -0.5 * move)            # trail: keep half the gain, only ever tighter
        if (long and new > s) or (not long and new < s):
            out.update(action="partial", new_stop=round(new, 4),
                       reasons_he=["רווח של R אחד לפחות: מימוש חלקי ושמירה על חצי מהרווח"])
    return out


def ci_for(rets) -> Optional[tuple]:
    xs = [float(x) for x in rets]
    if len(xs) < 5:
        return None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = 1.96 * sd / math.sqrt(len(xs))
    return round(m - h, 3), round(m + h, 3)
