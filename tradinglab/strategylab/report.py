"""Turn research-run output ('SL {json}' lines in an Actions log) into lab/strategy_lab.json for the app, and move
every strategy through the lifecycle registry (registry.py) from its measured results.

python -m tradinglab.strategylab.report LOG [LOG ...] --home lab"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Dict, List

from . import registry as rg

FAMILY_HE = {"opening": "מומנטום בפתיחה", "intraday": "מומנטום במהלך היום", "reversal": "שינויי מגמה",
             "swing": "סווינג"}
ACCOUNT_HE = {"A": "A · הרובוט הקיים (מומנטום בפתיחה) בלי שינוי", "B": "B · שיטות משודרגות לפי חוקים",
              "C": "C · משודרגות + סינון מודל נתונים (AI)", "D": "D · בחירת שיטה ויציאה דינמית (AI)",
              "E": "ייחוס · כל השיטות פועלות תמיד"}


def parse(paths: List[str]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                i = line.find("SL {")
                if i < 0:
                    continue
                try:
                    o = json.loads(line[i + 3:])
                except ValueError:
                    continue
                out[o["tag"]] = o["data"]
    return out


def _spec_rows():
    from .strategies import SPECS
    rows = [dict(id=s["id"], family=s["family"], he=s["he"], rule=s["rule"], side=s["side"], existing=s["existing"])
            for s in SPECS]
    sw = {"sw_high52": ("פריצת שיא 52 שבועות", "close > previous 252-day high, volume >= 1.5x 50-day avg; stop 2 ATR14"),
          "sw_momentum": ("מומנטום רב-יומי", "20-day return >= 15%, close > previous 20-day high, > SMA50; stop 2 ATR14"),
          "sw_pullback": ("תיקון בתוך מגמה עולה", "close > SMA200, SMA50 rising, 3 down closes, close >= SMA50; stop 2.5 ATR14"),
          "sw_pead": ("סחיפה אחרי אירוע (דוחות, קירוב)", "gap >= 5%, volume >= 3x avg, close in top half; stop event low"),
          "sw_pead_pb": ("המשך מגמה אחרי דוחות (קירוב)", "<=10 days after event: 2 down closes then close > prior high; stop event low"),
          "sw_vcp": ("התכווצות תנודתיות", "ATR10 <= 0.6 ATR50, within 5% of 252-day high, close > 10-day high; stop 10-day low"),
          "sw_rs": ("עוצמה יחסית (במקום מומנטום סקטוריאלי)", "63-day return beats SPY by 15 pts, close > 20-day high, SPY > SMA50; stop 2 ATR14")}
    rows += [dict(id=k, family="swing", he=v[0], rule=v[1], side=1, existing="") for k, v in sw.items()]
    return rows


def clean(o):
    """NaN/inf -> None so the app's JSON.parse accepts the file."""
    import math
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def build(res: Dict[str, object], home: str, now: str = None) -> dict:
    now = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
    rpath = os.path.join(home, "strategy_registry.json")
    reg = json.load(open(rpath)) if os.path.exists(rpath) else rg.empty()
    res = clean(res)
    wf_dev = res.get("strategy_wf_dev") or {}
    wf_hold = res.get("strategy_holdout") or {}
    sw_dev = res.get("swing_wf_dev") or {}
    sw_hold = res.get("swing_holdout") or {}
    for s in _spec_rows():
        rg.ensure(reg, s["id"], s["rule"], he=s["he"], family=s["family"], now=now)
        dev = wf_dev.get(s["id"]) or sw_dev.get(s["id"])
        hold = wf_hold.get(s["id"]) or sw_hold.get(s["id"])
        if dev is None and hold is None:
            continue
        rg.apply_research(reg, s["id"], dev, hold, now=now, config=(dev or {}).get("last_config", ""))
    reg["updated"] = now
    with open(rpath, "w", encoding="utf-8") as fh:
        json.dump(clean(reg), fh, ensure_ascii=False, indent=1, allow_nan=False)
    table = rg.summary_he(reg)
    spec = {s["id"]: s for s in _spec_rows()}
    for r in table:
        r["rule"] = spec.get(r["id"], {}).get("rule", "")
        r["existing"] = spec.get(r["id"], {}).get("existing", "")
        r["family_he"] = FAMILY_HE.get(r["family"], r["family"])
    acc = {}
    for key, tag in (("dev", "accounts_dev_walkforward"), ("holdout", "accounts_holdout")):
        a = (res.get(tag) or {}).get("accounts") or {}
        acc[key] = {k: dict(name_he=ACCOUNT_HE[k], **{x: v.get(x) for x in (
            "trades", "net_return_pct", "end", "win", "exp_r", "pf", "max_dd_pct", "sharpe", "sortino",
            "max_loss_streak", "capital_use_pct", "fees_ils", "avg_win_ils", "avg_loss_ils")},
            ci=[(v.get("all_signals") or {}).get("ci_lo"), (v.get("all_signals") or {}).get("ci_hi")],
            mc=v.get("mc"), by_strategy=v.get("by_strategy"), n_by_strategy=v.get("n_by_strategy"))
                    for k, v in a.items()}
    passed = [r for r in table if r["stage"] in ("historical", "independent", "virtual", "evaluation", "approved")]
    doc = dict(updated=now, note_he=("מחקר על נתוני דקה חינמיים (Hugging Face) של כ-2,400 מניות אמריקאיות. "
                                     "רק מניות שקיימות היום (הטיית שורדים, מחמיאה ללונג). פיתוח 2023 עד 6.2025, "
                                     "בדיקה עצמאית 7.2025 עד 10.2026. עלות 0.25% לעסקה הלוך-חזור. כסף וירטואלי בלבד."),
               strategies=table, accounts=acc, phase=res.get("phase"), filters=res.get("filters_dev"),
               movers=res.get("movers"), precursors={k: v for k, v in (res.get("precursors") or {}).items()
                                                     if k != "lift_dev"},
               precursor_lift=(res.get("precursors") or {}).get("lift_dev"),
               loaded=res.get("loaded"), passed=[r["id"] for r in passed],
               history=reg["history"][-60:])
    doc["conclusion_he"] = conclusion(doc)
    with open(os.path.join(home, "strategy_lab.json"), "w", encoding="utf-8") as fh:
        json.dump(clean(doc), fh, ensure_ascii=False, indent=1, allow_nan=False)
    return doc


def add_forward(home: str, now: str = None) -> dict:
    """After each tracked day: forward record per strategy into strategy_lab.json, the registry's virtual stage for
    strategies that passed the hold-out, and the forward virtual accounts B/C/D (lab/strategy_accounts.json).
    B/C/D trade only strategies at stage 'virtual' or later, with the configuration chosen in research; until one
    gets there they hold cash, which is the honest result ("no suitable strategy = no trade")."""
    import glob
    now = now or datetime.now(timezone.utc).isoformat(timespec="seconds")
    lab_p = os.path.join(home, "strategy_lab.json")
    lab = json.load(open(lab_p)) if os.path.exists(lab_p) else {}
    rpath = os.path.join(home, "strategy_registry.json")
    reg = json.load(open(rpath)) if os.path.exists(rpath) else rg.empty()
    # Historical "forward" days selected post-close movers or lacked an immutable roster.
    # Preserve those records, but they cannot promote a strategy or generate new paper accounting.
    from datetime import date
    from . import forward_universe
    import math
    verified, excluded, values = [], [], {}
    for path in sorted(glob.glob(os.path.join(home, "strategy_track", "*.json"))):
        day = os.path.basename(path)[:-5]
        if day.endswith(".partial"):
            continue
        try:
            doc = json.load(open(path))
            cohort = forward_universe.load(home, date.fromisoformat(day))
        except (ValueError, OSError):
            excluded.append(day); continue
        if (not cohort or doc.get("day") != day or doc.get("universe_status") != "FROZEN_PREOPEN"
            or doc.get("roster_digest") != cohort["digest"] or doc.get("coverage_complete") is not True
            or doc.get("engine_digest") != cohort["engine_digest"]
            or doc.get("strategy_versions") != cohort["strategy_versions"]
            or doc.get("symbols") != len(cohort["symbols"]) or doc.get("done") != len(cohort["symbols"])
            or doc.get("missing") != 0):
            excluded.append(day); continue
        rows = doc.get("signals") or []
        keys = [(r.get("symbol"), r.get("strategy")) for r in rows]
        if len(keys) != len(set(keys)) or any(sym not in cohort["symbols"] for sym,_ in keys):
            excluded.append(day); continue
        verified.append((day,doc))
        # Old versions remain valid observations but cannot qualify a different current rule.
        current_versions=forward_universe.strategy_versions(home)
        if doc["engine_digest"] != forward_universe.engine_digest():
            continue
        for row in rows:
            sid=row["strategy"]
            if not current_versions.get(sid) or doc["strategy_versions"].get(sid) != current_versions[sid]:
                continue
            for cfg,x in (row.get("results") or {}).items():
                r = x.get("R")
                if isinstance(r,(int,float)) and not isinstance(r,bool) and math.isfinite(r):
                    values.setdefault(row["strategy"],{}).setdefault(cfg,[]).append(r)
    fwd = {}
    for sid,cfgs in values.items():
        rs=cfgs.get("b:fixed2r",[])
        fwd[sid]=dict(n=len(rs),avg_r=round(sum(rs)/len(rs),4) if rs else None,
                      wins=sum(r>0 for r in rs))
    for sid in rg.active(reg, ("independent", "virtual", "evaluation", "approved")):
        cfg=(reg["strategies"][sid]["versions"][reg["strategies"][sid]["current"]].get("results") or {}).get("config") or "b:fixed2r"
        rs=values.get(sid,{}).get(cfg,[])
        if rs:
            rg.apply_virtual(reg,sid,rs,now=now)
    acc_p = os.path.join(home, "strategy_accounts.json")
    acc = json.load(open(acc_p)) if os.path.exists(acc_p) else dict(start_ils=20000.0, accounts={
        k: dict(equity=20000.0, trades=[], days=[]) for k in "BCD"})
    for day,doc in verified:
        for k, a in acc["accounts"].items():
            if day in a["days"]:
                continue
            a["days"].append(day)
            act = rg.active(reg)
            picks = []
            for r in doc.get("signals", []):
                if (r["strategy"] not in act or doc["engine_digest"] != forward_universe.engine_digest()
                    or doc["strategy_versions"].get(r["strategy"]) != act[r["strategy"]]):
                    continue
                cur = reg["strategies"][r["strategy"]]["versions"][act[r["strategy"]]]
                cfg = (cur.get("results") or {}).get("config") or "b:fixed2r"
                x = r["results"].get(cfg)
                if x:
                    picks.append((r, x))
            picks.sort(key=lambda t: t[1].get("fill_min", 0))
            open_, taken = [], set()
            for r, x in picks:                       # 0.5% risk, max 3 open, one per stock, like the research accounts
                open_ = [o for o in open_ if o > x.get("fill_min", 0)]
                if len(open_) >= 3 or r["symbol"] in taken:
                    continue
                taken.add(r["symbol"])
                open_.append(x.get("exit_min", 384))
                pnl = round(0.005 * a["equity"] * x["R"], 2)
                a["equity"] = round(a["equity"] + pnl, 2)
                a["trades"].append(dict(day=day, symbol=r["symbol"], strategy=r["strategy"], R=x["R"], pnl_ils=pnl))
            a["trades"] = a["trades"][-300:]
    with open(rpath, "w", encoding="utf-8") as fh:
        json.dump(clean(reg), fh, ensure_ascii=False, indent=1, allow_nan=False)
    with open(acc_p, "w", encoding="utf-8") as fh:
        json.dump(clean(acc), fh, ensure_ascii=False, indent=1, allow_nan=False)
    if lab:
        lab["forward"] = dict(days=len(verified), excluded_unverified_days=len(excluded),
                              evidence_status="FROZEN_PREOPEN_COMPLETE_ONLY", by_strategy=fwd, updated=now,
                              accounts={k: dict(equity=a["equity"], trades=len(a["trades"]),
                                                last=a["trades"][-5:]) for k, a in acc["accounts"].items()})
        lab["strategies"] = rg.summary_he(reg) if not lab.get("strategies") else [
            dict(r, **{k: v for k, v in x.items() if k in ("stage", "stage_he", "reasons")})
            for r in lab["strategies"] for x in rg.summary_he(reg) if x["id"] == r["id"]]
        with open(lab_p, "w", encoding="utf-8") as fh:
            json.dump(clean(lab), fh, ensure_ascii=False, indent=1, allow_nan=False)
    return dict(forward_strategies=len(fwd), verified_days=len(verified),
                excluded_unverified_days=len(excluded))


def conclusion(doc: dict) -> str:
    p = doc["passed"]
    if not p:
        return ("אף שיטה לא הוכיחה רווח אחרי עלויות בבדיקה מחוץ למדגם. ממשיכים מחקר בכסף וירטואלי בלבד, "
                "ושום שיטה לא מקבלת כסף וירטואלי של חשבון B עד שתעבור את כל השלבים.")
    return f"{len(p)} שיטות עברו את הבדיקה ההיסטורית מחוץ למדגם: {', '.join(p)}. הן עדיין לא הוכחו במסחר וירטואלי."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--home", default="lab")
    a = ap.parse_args()
    doc = build(parse(a.logs), a.home)
    print(doc["conclusion_he"])


if __name__ == "__main__":
    main()
