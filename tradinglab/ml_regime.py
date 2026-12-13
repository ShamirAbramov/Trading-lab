"""Market-regime layer: what kind of day is it, and how did the strategy do on days like it?

A regime is known before the Tel Aviv open, from the last New York close: fear level (VIX under 15 / 15-22 / over 22)
x the S&P 500 trend (SPY above or below its 50-day average) = 6 regimes. For each one we keep the strategy's past
average result, shrunk toward zero when there are few days (so a lucky handful cannot look like a rule).

Honest test, walk-forward by quarter: the regime scores come only from earlier quarters, then rank the next quarter's
signals. ACTIVE only if the signals in better-scored regimes beat the rest in most quarters AND skipping the regimes
that scored below zero would have helped overall. Shadow only: it is one more voice for the judge.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from statistics import mean, median
from typing import Dict, List, Optional

from .core.io import read_json, write_json

SHRINK = 20                 # a regime needs ~20 trades before its own average counts as much as "no edge"
VIX_CUTS = (15.0, 22.0)
NAMES_HE = {"calm": "שוק רגוע", "normal": "פחד רגיל", "fear": "פחד גבוה"}


def _path(home):
    return os.path.join(home, "ml_regime.json")


def regime_on(vix: Dict[date, float], spy: List, d: date) -> Optional[str]:
    """The regime for a Tel Aviv day d, from daily bars strictly before d."""
    past = [b for b in spy if b.time.date() < d]
    vd = [k for k in vix if k < d]
    if len(past) < 50 or not vd:
        return None
    v = vix[max(vd)]
    fear = "calm" if v < VIX_CUTS[0] else ("normal" if v < VIX_CUTS[1] else "fear")
    sma = mean(b.close for b in past[-50:])
    return f"{fear}|{'up' if past[-1].close > sma else 'down'}"


def label_he(reg: Optional[str]) -> str:
    if not reg:
        return "לא ידוע"
    f, t = reg.split("|")
    return f"{NAMES_HE.get(f, f)}, {'מגמה עולה' if t == 'up' else 'מגמה יורדת'}"


def _scores(rows: List[dict]) -> Dict[str, dict]:
    by: Dict[str, List[float]] = {}
    for r in rows:
        by.setdefault(r["regime"], []).append(r["ret"])
    return {k: dict(n=len(v), avg=round(mean(v), 4), score=round(sum(v) / (len(v) + SHRINK), 4)) for k, v in by.items()}


def _quarter(d: str) -> str:
    return f"{d[:4]}Q{(int(d[5:7]) - 1) // 3 + 1}"


def walk_forward(rows: List[dict], min_train: int = 300) -> dict:
    rows = [r for r in rows if r.get("regime")]
    qs = sorted({_quarter(r["day"]) for r in rows})
    folds, kept, allr = [], [], []
    for q in qs:
        train = [r for r in rows if _quarter(r["day"]) < q]
        test = [r for r in rows if _quarter(r["day"]) == q]
        if len(train) < min_train or len(test) < 8:
            continue
        sc = _scores(train)
        s = [(sc.get(r["regime"]) or {}).get("score", 0.0) for r in test]
        cut = median(s)
        top = [r["ret"] for r, x in zip(test, s) if x > cut]
        bot = [r["ret"] for r, x in zip(test, s) if x <= cut]
        keep = [r["ret"] for r, x in zip(test, s) if x >= 0]
        kept += keep
        allr += [r["ret"] for r in test]
        folds.append(dict(quarter=q, n=len(test), top=round(mean(top), 3) if top else None,
                          bottom=round(mean(bot), 3) if bot else None, kept=len(keep)))
    if not folds:
        return dict(quarters=0, folds=[])
    beat = sum(1 for f in folds if f["top"] is not None and f["bottom"] is not None and f["top"] > f["bottom"])
    return dict(quarters=len(folds), quarters_top_beat=beat, n_test=len(allr), all_avg=round(mean(allr), 3),
                kept_n=len(kept), kept_avg=round(mean(kept), 3) if kept else None,
                skipped_n=len(allr) - len(kept), folds=folds)


def fetch(provider, end: date, days: int = 1900):
    vix = {b.time.date(): b.close for b in provider.daily("^VIX", end - timedelta(days=days), end + timedelta(days=1)).bars}
    spy = provider.daily("SPY", end - timedelta(days=days), end + timedelta(days=1)).bars
    return vix, spy


def build(samples: List[dict], vix, spy, now: datetime) -> dict:
    rows = [dict(day=r["day"], ret=r["ret"], regime=regime_on(vix, spy, date.fromisoformat(r["day"]))) for r in samples]
    rows = [r for r in rows if r["regime"]]
    wf = walk_forward(rows)
    active = bool(wf.get("quarters") and wf["quarters_top_beat"] > wf["quarters"] / 2
                  and wf.get("kept_avg") is not None and wf["kept_avg"] > wf["all_avg"])
    return dict(updated=now.isoformat(), regimes=_scores(rows), walk_forward=wf, active=active, n=len(rows),
                mode="shadow", rule="active only if better regimes beat the rest in most quarters AND skipping the "
                                    "regimes that scored below zero would have helped")


def ensure(home: str, provider, samples_fn, now: Optional[datetime] = None, log=print) -> Optional[dict]:
    now = now or datetime.now(timezone.utc)
    doc = read_json(_path(home))
    if doc and (now - datetime.fromisoformat(doc["updated"])).days < 7 or provider is None:
        return doc
    vix, spy = fetch(provider, now.date())
    doc = build(samples_fn(), vix, spy, now)
    write_json(_path(home), doc)
    wf = doc["walk_forward"]
    log(f"ml_regime: {doc['n']} signals, better regimes won {wf.get('quarters_top_beat')}/{wf.get('quarters')} quarters, active={doc['active']}")
    return doc


def today(doc: Optional[dict], provider, day: str) -> Optional[dict]:
    """Today's regime and how the strategy did in it before."""
    if not doc:
        return None
    d = date.fromisoformat(day)
    try:
        vix = {b.time.date(): b.close for b in provider.daily("^VIX", d - timedelta(days=20), d).bars}
        spy = provider.daily("SPY", d - timedelta(days=120), d).bars
    except Exception:
        return None
    reg = regime_on(vix, spy, d)
    st = (doc.get("regimes") or {}).get(reg) or {}
    return dict(regime=reg, regime_he=label_he(reg), past_trades=st.get("n", 0), past_avg_pct=st.get("avg"),
                score=st.get("score"), passed_its_test=bool(doc.get("active")))
