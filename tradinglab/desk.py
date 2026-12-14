"""More agents for the Tel Aviv robot, RECORD-ONLY (owner 14.12 "חסרים לי עוד סוכנים").

None of them changes a trade. Each writes what it saw and what it would have done to lab/desk.json, so after a few
weeks the record shows whether it would have helped. Paper trading only.

- market_state  (morning, rules): how nervous the market is (VIX and the S&P 500's last day) before Tel Aviv opens.
- portfolio     (during the day, rules): how concentrated today's trades are (same sector, same direction) and how
                 much it would have cut.
- trade_manager (evening, rules): two other ways to manage an open trade, replayed on today's 5-minute bars:
                 "break-even" (once +1%, the stop moves to the entry) and "trailing" (once +1%, keep at least half the
                 best gain). Compared with what the robot really did.
- lessons       (evening, one Gemini call a day, rules if no key): a short summary of the day and one lesson; the
                 desk's history analyst can read it later.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional

from .core.io import read_json, write_json

# The desk's 13 roles (owner 14.12 "13 סוכנים"): who does what, and whether it decides or only records.
ROSTER = [
    ("chart", "סורק גרפים", "קורא את הגרף והפער של כל סיגנל", "מייעץ לשופט"),
    ("news", "סוכן חדשות", "סורק חדשות ודוחות על כל מניה לפני הפתיחה ובזמן הסיגנל", "רושם ומייעץ"),
    ("reports", "מנתח דוחות", "דירוגי אנליסטים, יעדים ודוחות קרובים", "מייעץ לשופט"),
    ("market", "אנליסט שוק", "מצב השוק לפני הפתיחה (רגוע / עצבני / פאניקה) ורוחב השוק", "רושם ומייעץ"),
    ("risk_view", "אנליסט סיכון", "כמה מסוכנת העסקה הזו לעומת התנועה הרגילה של המניה", "מייעץ לשופט"),
    ("history", "אנליסט היסטוריה", "איך אותו מצב הלך בעבר, כולל למידת מכונה", "מייעץ לשופט"),
    ("debate", "צוות ויכוח", "חוקר שורי וחוקר דובי מתווכחים על כל עסקה", "מייעץ לשופט"),
    ("judge", "השופט (קונצנזוס)", "שוקל את כל הקולות ומחליט לאשר או לדחות", "צובר סמכות לבד"),
    ("budget", "סוכן רכש ותקציב", "כמה כסף לשים בעסקה, ופיזור בין סקטורים", "צובר סמכות לבד"),
    ("risk", "מנהל סיכונים", "סטופ לכל עסקה, עד 2% הפסד לעסקה ועצירה יומית ב-2%", "מחליט תמיד"),
    ("sim", "מכונת הדמיה", "מריצה כל עסקה 5,000 פעמים: מה הסיכוי ליעד לפני הסטופ", "רושם"),
    ("timing", "סוכן כניסה ויציאה", "בודק על נרות של דקה באיזה נר להיכנס, ומתי לשמור רווח", "רושם, צובר סמכות לבד"),
    ("execution", "סוכן ביצוע וסיכום", "שולח פקודות לחשבון הדמו, התראות לטלפון וסיכום יומי עם לקח", "מבצע"),
]
MC_PATHS = 5000

SECTORS = {"TSEM": "chips", "NVMI": "chips", "CAMT": "chips",
           "NICE": "software", "FORTY": "software", "PERI": "software",
           "AUDC": "comms", "ALLT": "comms", "GILT": "comms",
           "ESLT": "defense", "TEVA": "pharma", "ICL": "chemicals", "ORA": "energy", "ENLT": "energy"}
SECTOR_HE = {"chips": "שבבים", "software": "תוכנה", "comms": "תקשורת", "defense": "ביטחון", "pharma": "פארמה",
             "chemicals": "כימיקלים", "energy": "אנרגיה", "other": "אחר"}
PORT_MAX_SECTOR = 0.6     # more than 60% of the day's money in one sector (with 2+ trades) is flagged
MANAGE_START = 1.0        # % gain after which the trade manager starts protecting the trade


def _path(home):
    return os.path.join(home, "desk.json")


def _doc(home) -> dict:
    return read_json(_path(home)) or {"days": {}}


def _save(home, doc):
    doc["roster"] = [dict(key=k, name=n, role=r, mode=m) for k, n, r, m in ROSTER]
    days = doc.get("days") or {}
    for k in sorted(days)[:-90]:
        days.pop(k)
    write_json(_path(home), doc)


def market_state(provider, d: date) -> Optional[dict]:
    """VIX close and the S&P 500 (SPY) last daily move before day d."""
    try:
        vix = [b for b in provider.daily("^VIX", d - timedelta(days=10), d).bars if b.time.date() < d]
        spy = [b for b in provider.daily("SPY", d - timedelta(days=10), d).bars if b.time.date() < d]
    except Exception:
        return None
    if not vix or len(spy) < 2:
        return None
    v, chg = vix[-1].close, 100 * (spy[-1].close / spy[-2].close - 1)
    label = "פאניקה" if v >= 30 or chg <= -3 else "עצבני" if v >= 20 or chg <= -1.5 else "רגוע"
    return dict(vix=round(v, 1), spy_pct=round(chg, 2), label=label)


def portfolio(live: Dict[str, dict]) -> dict:
    """How concentrated today's Tel Aviv trades are."""
    money: Dict[str, float] = {}
    sides = set()
    for t in live.values():
        sec = SECTORS.get(t["symbol"], "other")
        money[sec] = money.get(sec, 0.0) + (t.get("size_ils") or 0)
        sides.add(t.get("side"))
    tot = sum(money.values())
    out = dict(trades=len(live), sectors={SECTOR_HE[k]: round(v) for k, v in money.items()}, warnings=[], would_cut_ils=0)
    if len(live) < 2 or not tot:
        return out
    top, top_m = max(money.items(), key=lambda kv: kv[1])
    if top_m / tot > PORT_MAX_SECTOR:
        cut = top_m - PORT_MAX_SECTOR * tot
        out["would_cut_ils"] = round(cut)
        out["warnings"].append(f"{round(100 * top_m / tot)}% מהכסף של היום ב{SECTOR_HE[top]}. הייתי מוריד ₪{cut:,.0f}.")
    if len(sides) == 1 and len(live) >= 3:
        out["warnings"].append("כל העסקאות היום באותו כיוון, כלומר הימור אחד גדול על השוק.")
    return out


def _manage(bars, o: float, long: bool, stop: Optional[float], tgt: Optional[float], kind: str) -> Optional[float]:
    """Replay one trade with another way to manage it. Returns % (before cost)."""
    if not bars or not o:
        return None
    sign = 1 if long else -1
    floor = -(stop or 100.0)                              # % from the entry at which it is closed
    best = 0.0
    for b in bars:
        lo = 100 * ((b.low if long else b.high) / o - 1) * sign
        hi = 100 * ((b.high if long else b.low) / o - 1) * sign
        if lo <= floor:
            return floor
        if tgt is not None and hi >= tgt:
            return tgt
        best = max(best, hi)
        if best >= MANAGE_START and kind != "plain":
            floor = max(floor, 0.0 if kind == "break_even" else best / 2)
    return 100 * (bars[-1].close / o - 1) * sign


def trade_manager(provider, day: str, plan: List[dict], live: Dict[str, dict]) -> Dict[str, dict]:
    from zoneinfo import ZoneInfo
    il = ZoneInfo("Asia/Jerusalem")
    rows = {r["symbol"]: r for r in plan}
    out = {}
    for sym, t in live.items():
        r = rows.get(sym) or {}
        try:
            bars = [b for b in provider.intraday(t["ta"], "5m", 2).bars if b.time.astimezone(il).date().isoformat() == day]
        except Exception:
            continue
        if not bars:
            continue
        o, long = bars[0].open, t["side"] == "קנייה"
        tgt_raw = r.get("implied_raw")
        tgt = abs(100 * (tgt_raw / o - 1)) if tgt_raw else None
        res = {k: _manage(bars, o, long, t.get("stop_pct"), tgt, k) for k in ("plain", "break_even", "trailing")}
        out[sym] = dict(name=t.get("name"), robot_pct=t.get("ret_pct"),
                        **{k + "_pct": (round(v, 3) if v is not None else None) for k, v in res.items()},
                        **entry_timing(bars, t, tgt_raw))
    return out


def monte_carlo(provider, t: dict, plan_row: dict, n: int = MC_PATHS, seed: int = 7) -> Optional[dict]:
    """Run the trade n times on random 5-minute moves drawn from this stock's last ~20 days (made neutral: no up or
    down drift, only its normal size of moves). Odds of reaching the New York price first, the stop first, or
    neither by the close (17:25)."""
    import random
    from zoneinfo import ZoneInfo
    il = ZoneInfo("Asia/Jerusalem")
    try:
        bars = provider.intraday(t["ta"], "5m", 30).bars
    except Exception:
        return None
    rets, prev = [], None
    for b in bars:
        d = b.time.astimezone(il).date()
        if prev is not None and prev[0] == d and prev[1] and b.close:
            rets.append(b.close / prev[1] - 1)
        prev = (d, b.close)
    if len(rets) < 200:
        return None
    mu = sum(rets) / len(rets)
    rets = [r - mu for r in rets]
    o = t["open"]
    long = t["side"] == "קנייה"
    tgt = abs(100 * (t["implied"] / o - 1))
    stop = t.get("stop_pct") or 5.0
    steps = 88                                           # 10:00 to 17:25 in 5-minute bars
    rnd = random.Random(seed)
    hit_t = hit_s = 0
    ends = []
    for _ in range(n):
        x = 0.0
        res = None
        for _ in range(steps):
            x += 100 * rnd.choice(rets) * (1 if long else -1)
            if x <= -stop:
                res = "stop"
                break
            if x >= tgt:
                res = "target"
                break
        if res == "stop":
            hit_s += 1
        elif res == "target":
            hit_t += 1
        else:
            ends.append(x)
    exp = (hit_t * tgt - hit_s * stop + sum(ends)) / n
    return dict(paths=n, target_pct=round(100 * hit_t / n, 1), stop_pct=round(100 * hit_s / n, 1),
                neither_pct=round(100 * len(ends) / n, 1), expected_pct=round(exp, 3),
                target_dist_pct=round(tgt, 2), stop_dist_pct=round(stop, 2))


def news_scan(report_fn, plan: List[dict], day: str) -> Dict[str, dict]:
    """Before the open: new headlines, filings and risk flags for each planned stock (its New York listing)."""
    out = {}
    for r in plan:
        if r.get("skip"):
            continue
        try:
            rep = report_fn(r["symbol"])
        except Exception:
            continue
        rep = rep if isinstance(rep, dict) else rep.__dict__
        since = r.get("us_day") or day
        new = [h for h in (rep.get("headlines") or []) if (h.get("time") or "")[:10] >= since]
        ed = rep.get("earnings_date")
        soon = bool(ed and day <= ed <= (date.fromisoformat(day) + timedelta(days=3)).isoformat())
        out[r["symbol"]] = dict(name=r.get("name"), new=len(new), titles=[(h.get("title") or "")[:140] for h in new[:3]],
                                flags=[f.get("he") for f in (rep.get("flags") or []) if (f.get("weight") or 0) < 0][:3],
                                earnings_soon=soon, risk=rep.get("risk_level"))
    return out


def entry_timing(bars, t: dict, tgt_raw: Optional[float]) -> Dict[str, Optional[float]]:
    """What the plain rule would have made entering at 10:05 or 10:15 instead of the open (same stop and target)."""
    out = {}
    long = t["side"] == "קנייה"
    for k, name in ((1, "at_1005_pct"), (3, "at_1015_pct")):
        if len(bars) <= k or not bars[k].open:
            out[name] = None
            continue
        e = bars[k].open
        tgt = 100 * (tgt_raw / e - 1) * (1 if long else -1) if tgt_raw else None
        if tgt is not None and tgt <= 0:
            out[name] = None                             # the gap had already closed: no trade
            continue
        v = _manage(bars[k:], e, long, t.get("stop_pct"), tgt, "plain")
        out[name] = round(v, 3) if v is not None else None
    return out


def _rule_lesson(trades: List[dict], st: Optional[dict], port: dict, mgr: Dict[str, dict]) -> dict:
    if not trades:
        return dict(summary_he="לא היו היום עסקאות בתל אביב.", lesson_he="", by="rules")
    tot = sum(t.get("pnl_ils") or 0 for t in trades)
    wins = sum((t.get("ret_pct") or 0) > 0 for t in trades)
    stops = sum(t.get("exit") in ("stop", "day_stop") for t in trades)
    s = f"{len(trades)} עסקאות, {wins} ברווח, סה\"כ {'+' if tot >= 0 else '-'}₪{abs(tot):,.0f}."
    if stops:
        s += f" {stops} נעצרו על ידי מנהל הסיכונים."
    lesson = ""
    be = [v["break_even_pct"] - (v["robot_pct"] or 0) for v in mgr.values() if v.get("break_even_pct") is not None]
    if be and abs(sum(be)) > 0.2:
        lesson = f"הזזת סטופ לנקודת הכניסה הייתה {'משפרת' if sum(be) > 0 else 'מקלקלת'} היום."
    if port.get("warnings"):
        lesson = (lesson + " " + port["warnings"][0]).strip()
    return dict(summary_he=s, lesson_he=lesson, by="rules")


def lessons(llm, day: str, trades: List[dict], st: Optional[dict], port: dict, mgr: Dict[str, dict]) -> dict:
    base = _rule_lesson(trades, st, port, mgr)
    if not trades or llm is None or not getattr(llm, "available", False):
        return base
    from .agents import MODEL_FAST
    facts = dict(day=day, market=st, portfolio=port, trade_manager=mgr,
                 trades=[{k: t.get(k) for k in ("name", "side", "gap_diff", "ret_pct", "exit", "stop_pct", "pnl_ils")}
                         for t in trades])
    system = ("You review one day of a paper-trading robot on the Tel Aviv stock exchange (gap to the New York price). "
              "Be factual and short; do not invent facts; do not promise profits. Write Hebrew. Reply with JSON only: "
              '{"summary_he": "2 sentences on what happened", "lesson_he": "1 sentence: one concrete thing to watch"}')
    try:
        js = json.loads(llm.ask(MODEL_FAST, system, json.dumps(facts, ensure_ascii=False), 400))
        if js.get("summary_he"):
            return dict(summary_he=str(js["summary_he"])[:400], lesson_he=str(js.get("lesson_he") or "")[:300],
                        by="gemini")
    except Exception:
        pass
    return base


def run_morning(home: str, provider, day: str) -> Optional[dict]:
    st = market_state(provider, date.fromisoformat(day))
    if st:
        doc = _doc(home)
        doc["days"].setdefault(day, {})["market"] = st
        _save(home, doc)
    return st


def run_live(home: str, day: str, live: Dict[str, dict], provider=None, plan: Optional[List[dict]] = None) -> dict:
    p = portfolio(live)
    doc = _doc(home)
    dd = doc["days"].setdefault(day, {})
    dd["portfolio"] = p
    if provider is not None:                             # the simulation runs once per trade, when it opens
        mc = dd.setdefault("mc", {})
        rows = {r["symbol"]: r for r in plan or []}
        for sym, t in live.items():
            if sym not in mc:
                m = monte_carlo(provider, t, rows.get(sym) or {})
                if m:
                    mc[sym] = dict(m, name=t.get("name"), side=t.get("side"))
    _save(home, doc)
    return p


def run_news(home: str, day: str, report_fn, plan: List[dict]) -> Dict[str, dict]:
    doc = _doc(home)
    doc["days"].setdefault(day, {})["news"] = news_scan(report_fn, plan, day)
    _save(home, doc)
    return doc["days"][day]["news"]


def run_evening(home: str, provider, day: str, plan: List[dict], live: Dict[str, dict], trades: List[dict],
                llm=None) -> dict:
    doc = _doc(home)
    dd = doc["days"].setdefault(day, {})
    dd["trade_manager"] = trade_manager(provider, day, plan, live or {})
    try:                                                 # the entry agent: every entry rule on today's 1-minute bars
        from . import entry
        rows = {r["symbol"]: r for r in plan}
        cmp_ = {}
        for sym, t in (live or {}).items():
            r = rows.get(sym) or {}
            bars = entry.load_day(home, day, t["ta"])
            if len(bars) >= 30 and r.get("implied_raw"):
                cmp_[sym] = entry.compare(bars, t["side"] == "קנייה", r["implied_raw"], t.get("stop_pct") or 5.0)
        dd["entry_1m"] = cmp_
    except Exception:
        pass
    dd["lessons"] = lessons(llm, day, trades, dd.get("market"), dd.get("portfolio") or {}, dd["trade_manager"])
    dd["result_ils"] = round(sum(t.get("pnl_ils") or 0 for t in trades), 2)
    for sym, m in (dd.get("mc") or {}).items():          # what really happened, next to the simulation's odds
        lv = (live or {}).get(sym) or {}
        m["actual"] = {"stop": "stop", "day_stop": "stop", "ny_price": "target"}.get(lv.get("exit_reason"), "neither")
    doc["summary"] = summary(doc)
    doc["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _save(home, doc)
    return dd


def summary(doc: dict) -> dict:
    """The running record: would the other trade managers have beaten the robot, and how did calm vs nervous days do."""
    rows = [v for d in (doc.get("days") or {}).values() for v in (d.get("trade_manager") or {}).values()
            if v.get("robot_pct") is not None]
    out = dict(trades=len(rows))
    for k in ("break_even", "trailing"):                 # vs the plain rule (stop + New York price), not the robot,
        xs = [v[k + "_pct"] - v.get("plain_pct", v["robot_pct"]) for v in rows   # which may itself use a manager
              if v.get(k + "_pct") is not None]
        out[k + "_vs_robot_pct"] = round(sum(xs) / len(xs), 3) if xs else None
    by = {}
    for d in (doc.get("days") or {}).values():
        if d.get("market") and "result_ils" in d:
            by.setdefault(d["market"]["label"], []).append(d["result_ils"])
    out["by_market"] = {k: dict(days=len(v), avg_ils=round(sum(v) / len(v), 2)) for k, v in by.items()}
    for k in ("at_1005", "at_1015"):                     # entering later vs at the open
        xs = [v[k + "_pct"] - v.get("plain_pct", v["robot_pct"]) for v in rows if v.get(k + "_pct") is not None]
        out[k + "_vs_open_pct"] = round(sum(xs) / len(xs), 3) if xs else None
    ent = defaultdict(list)                              # entry rules vs entering at the open, every trade so far
    for d in (doc.get("days") or {}).values():
        for c in (d.get("entry_1m") or {}).values():
            if c.get("open") is None:
                continue
            for k, v in c.items():
                if k != "open" and v is not None:
                    ent[k].append(v - c["open"])
    if ent:
        out["entry_vs_open"] = {k: dict(n=len(v), avg_pct=round(sum(v) / len(v), 3)) for k, v in sorted(ent.items())}
    mcs = [m for d in (doc.get("days") or {}).values() for m in (d.get("mc") or {}).values() if m.get("actual")]
    if mcs:                                              # is the simulation honest? predicted vs real target share
        out["mc_check"] = dict(trades=len(mcs), predicted_target_pct=round(sum(m["target_pct"] for m in mcs) / len(mcs), 1),
                               real_target_pct=round(100 * sum(m["actual"] == "target" for m in mcs) / len(mcs), 1))
    return out
