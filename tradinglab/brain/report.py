"""Daily and weekly AI report (owner's spec, section 14): what the AI saw, decided and learned, in plain Hebrew, with
numbers only from the journal and the research files. Record only: nothing here changes a trade.

Daily: signals the desk reviewed today (by market), the decision manager's actions, results known today, data-quality
issues, the lessons today's closed trades produced, and AI vs rules (always with the number of weeks behind it).
Weekly adds: agents proven / not proven, the research lab, and the model research files (lab/research/*.json).
Written to lab/reports/ai-day-latest.json and lab/reports/ai-week-latest.json (+ .md for reading).
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from ..core.io import read_json, write_json
from . import evaluate, memory

IL = ZoneInfo("Asia/Jerusalem")
RESEARCH = (("model_lab.json", "מודל ניו יורק (D1)"), ("train_us_frozen.json", "סף קבוע מראש (D5)"),
            ("score_lab.json", "ציון 0-100 (D3)"), ("tase_quality.json", "איכות נתוני ת\"א (D2)"),
            ("tase_skip_clean.json", "דילוג ת\"א על נתונים נקיים"), ("meta_tase.json", "מודל משני ת\"א (D5)"),
            ("calibration.json", "כיול (סעיף 10)"))


def _in(t: Optional[str], a: datetime, b: datetime) -> bool:
    if not t:
        return False
    x = datetime.fromisoformat(t.replace("Z", "+00:00"))
    return a <= x < b


def _research(home: str) -> List[dict]:
    out = []
    for f, name in RESEARCH:
        d = read_json(os.path.join(home, "research", f))
        if not d:
            continue
        line = None
        if f == "model_lab.json":
            vs = d.get("variants") or {}
            best = max(vs, key=lambda k: vs[k].get("mean_weekly_gain_R") or -9) if vs else None
            if best:
                v = vs[best]
                line = (f"הטוב ביותר {best}: שיפור {v.get('mean_weekly_gain_R')}R לעסקה, "
                        f"השליש העליון עדיין {v.get('top_third_net_R')}R")
        elif f in ("train_us_frozen.json",):
            v = (d.get("variants") or [{}])[0]
            line = f"שיפור {v.get('mean_week_gain')}R לעסקה, מה שנשמר {v.get('kept_avg')}R"
        elif f == "score_lab.json":
            he = dict(A_provisional="משקלים זמניים", B_fitted="משקלים שנבדקו", C_radar="ציון הרדאר", D_model="מודל")
            line = f"זוכה: {he.get(d.get('winner'), 'אף אחד')}"
        elif f == "tase_quality.json":
            line = (f"{round(100 * (d.get('share_flagged') or 0), 1)}% דוגמאות פגומות, "
                    + ("צריך מסנן" if d.get("verdict") == "filter_needed" else "אין צורך במסנן"))
        elif f == "tase_skip_clean.json":
            line = f"דילוג על נתונים נקיים {((d.get('clean') or {}).get('skip20') or {}).get('avg')}% לעסקה"
        elif f == "meta_tase.json":
            line = ", ".join(f"{v.get('kind')} " + ("עוזר" if v.get("verdict") == "helps" else "לא עוזר")
                             for v in d.get("variants") or [])
        elif f == "calibration.json":
            line = "המודל לא מכויל, משמש רק לדירוג"
        out.append(dict(file=f, name_he=name, line_he=line))
    return out


def build(home: str, period: str = "day", now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    il = now.astimezone(IL)
    if period == "week":
        start_il = (il - timedelta(days=(il.weekday() + 1) % 7)).replace(hour=0, minute=0, second=0,
                                                                         microsecond=0)        # Israeli week: Sunday
    else:
        start_il = il.replace(hour=0, minute=0, second=0, microsecond=0)
    a, b = start_il.astimezone(timezone.utc), now
    cs = memory.cases(home, as_of=now.isoformat())
    seen = [c for c in cs if _in(c["t_event"], a, b)]
    reviewed = [c for c in seen if c.get("agents")]
    acts: Dict[str, int] = {}
    for c in reviewed:
        k = (c.get("decision") or {}).get("action") or "none"
        acts[k] = acts.get(k, 0) + 1
    closed = [c for c in cs if _in(c.get("t_result"), a, b) and (c.get("result") or {}).get("ret_pct") is not None]
    rets = [float(c["result"]["ret_pct"]) for c in closed]
    dq: Dict[str, int] = {}
    for c in seen:
        v = (c.get("context") or {}).get("data_quality")
        v = v.get("verdict") if isinstance(v, dict) else v
        if v:
            dq[v] = dq.get(v, 0) + 1
    lessons: Dict[str, int] = {}
    for r in memory.load(home, now.isoformat(), kinds=["lesson"]):
        if _in(r.get("t_known"), a, b):
            for k in (r.get("debrief") or {}).get("lesson_keys") or []:
                lessons[k] = lessons.get(k, 0) + 1
    pp = evaluate.paired_policy(cs)
    doc = dict(period=period, from_il=start_il.isoformat(timespec="minutes"), to_il=il.isoformat(timespec="minutes"),
               signals=len(seen), by_market={m: sum(1 for c in seen if c.get("market") == m) for m in ("us", "tase")},
               reviewed=len(reviewed), actions=acts, closed=len(closed),
               closed_avg_pct=round(sum(rets) / len(rets), 3) if rets else None,
               closed_wins=sum(1 for r in rets if r > 0), data_quality=dq, lessons=lessons,
               ai_vs_rules=dict(verdict=pp.get("verdict"), weeks=pp.get("weeks"), need_weeks=pp.get("need_weeks"),
                                why_he=pp.get("why_he")))
    if period == "week":
        bj = read_json(os.path.join(home, "brain.json")) or {}
        ag = bj.get("agents") or {}
        doc["agents"] = dict(proven=sorted(k for k, v in ag.items() if (v or {}).get("status") == "proven"),
                             total=len(ag))
        doc["lab"] = (bj.get("lab") or {}).get("counts")
        doc["research"] = _research(home)
    doc["text_he"] = text_he(doc)
    return doc


def text_he(d: dict) -> str:
    title = "דוח AI יומי" if d["period"] == "day" else "דוח AI שבועי"
    lines = [f"{title} ({d['from_il'][:10]})", ""]
    lines.append(f"- **סיגנלים:** {d['signals']} (ניו יורק {d['by_market']['us']}, ת\"א {d['by_market']['tase']}), "
                 f"מהם {d['reviewed']} נבדקו על ידי הצוות.")
    if d["actions"]:
        names = dict(enter="להיכנס", wait="לחכות", reject="לדחות", track="רק מעקב", none="בלי החלטה")
        lines.append("- **החלטות:** " + ", ".join(f"{names.get(k, k)} {v}" for k, v in sorted(d["actions"].items())))
    if d["closed"]:
        lines.append(f"- **תוצאות שנסגרו:** {d['closed']}, ממוצע {d['closed_avg_pct']}%, {d['closed_wins']} ברווח.")
    if d["data_quality"]:
        lines.append("- **איכות נתונים:** " + ", ".join(f"{k} {v}" for k, v in d["data_quality"].items()))
    if d["lessons"]:
        from .debrief import LESSONS
        top = sorted(d["lessons"].items(), key=lambda kv: -kv[1])[:3]
        lines.append("- **לקחים:** " + "; ".join(f"{LESSONS.get(k, k)} ({n})" for k, n in top))
    av = d["ai_vs_rules"]
    lines.append(f"- **AI מול חוקים:** {av.get('why_he') or av.get('verdict')}.")
    if d["period"] == "week":
        ag = d.get("agents") or {}
        lines.append(f"- **סוכנים שהוכיחו ערך:** {len(ag.get('proven') or [])} מתוך {ag.get('total', 0)}.")
        for r in d.get("research") or []:
            if r.get("line_he"):
                lines.append(f"- **{r['name_he']}:** {r['line_he']}")
    lines += ["", "כסף וירטואלי בלבד. שום דבר כאן לא משנה עסקה."]
    return "\n".join(lines)


def write(home: str, period: str = "day", now: Optional[datetime] = None) -> dict:
    d = build(home, period, now)
    base = os.path.join(home, "reports", f"ai-{period}-latest")
    write_json(base + ".json", d)
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write(d["text_he"] + "\n")
    return d
