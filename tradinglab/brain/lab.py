"""Stage 5: the research lab (owner, section 6). It proposes and tests ideas; it can NEVER change the live engine.

An experiment is registered BEFORE it runs: hypothesis, the one thing it changes (a filter or a threshold on one
feature), the grid it may try, the cost, the minimum test size. The spec is frozen by a hash: changing it makes a
new version, and the old result stays in the record. Every run counts as a trial in its family, and the p-value is
corrected for the number of trials (Bonferroni), so trying 20 thresholds until one looks good does not pass.

How one experiment runs, on rows {t, ret_gross, features} ordered by time:
  1 split: the first TRAIN_SHARE of the time is for choosing; the rest is touched once, for the test
  2 choose: the threshold with the best average result after cost on the train part (at least MIN_KEEP rows kept)
  3 test: same signals, with and without the filter: kept vs all, and what the filter threw away
  4 p-value: permutation test (random subsets of the same size do as well?), then x trials in the family
  5 walk-forward: re-choose on all earlier folds, test on the next one; count folds where the filter helped
  6 Monte Carlo: bootstrap the kept test trades: chance the total is below 0, bad-case total
  7 verdict: "accepted" only if the test improves after cost, corrected p < ALPHA, most folds agree, and the test
    is big enough. Otherwise "rejected" (it hurt or did nothing) or "inconclusive" (too little data).
An accepted result is a candidate for the live engine, not a change: that still goes through review, tests,
a version and a way back (owner: "אין לאפשר למעבדת המחקר לשנות ישירות את מנוע המסחר הפעיל").

Guards: a feature that names a result (ret, mfe, mae, exit...) is refused (look-ahead); every experiment records
where its universe came from and whether it is exposed to survivorship bias.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import datetime, timezone
from statistics import mean, median
from typing import Callable, Dict, List, Optional

from ..core.io import read_json, write_json

TRAIN_SHARE = 0.6
MIN_KEEP = 15
MIN_TEST = 30
ALPHA = 0.05
PERMS = 2000
BOOT = 2000
FOLDS = 4
FORBIDDEN = ("ret", "mfe", "mae", "exit", "result", "pnl", "outcome", "last")
STATUSES = ("proposed", "accepted", "rejected", "inconclusive")


def _path(home):
    return os.path.join(home, "research", "experiments.json")


def load(home: str) -> dict:
    return read_json(_path(home)) or dict(experiments={}, trials={})


def _hash(spec: dict) -> str:
    keep = {k: spec[k] for k in sorted(spec) if k not in ("status", "results", "registered_at", "hash", "source_he")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def register(home: str, name: str, family: str, hypothesis_he: str, feature: str, direction: str, grid: List[float],
             data: str, cost_pct: float, survivorship_risk: bool = False, source_he: str = "",
             now: Optional[datetime] = None) -> dict:
    """Pre-register (or find) an experiment. Same spec -> same entry; changed spec -> a new version."""
    if any(f in feature.lower() for f in FORBIDDEN):
        raise ValueError(f"feature '{feature}' looks like a result: look-ahead refused")
    if direction not in (">=", "<="):
        raise ValueError("direction must be >= or <=")
    spec = dict(name=name, family=family, hypothesis_he=hypothesis_he, feature=feature, direction=direction,
                grid=sorted(float(g) for g in grid), data=data, cost_pct=float(cost_pct),
                survivorship_risk=bool(survivorship_risk), train_share=TRAIN_SHARE, min_test=MIN_TEST, alpha=ALPHA)
    h = _hash(spec)
    doc = load(home)
    ex = doc["experiments"]
    vid = f"{name}@{h}"
    if vid not in ex:
        ex[vid] = dict(spec, hash=h, status="proposed", source_he=source_he,
                       registered_at=(now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), results=[])
        write_json(_path(home), doc)
    return ex[vid]


def _keep(rows, feature, direction, th):
    out = []
    for r in rows:
        v = (r.get("features") or {}).get(feature)
        if v is None:                                       # missing is not a pass (owner: "נתון חסר אינו שקול לתנאי חיובי")
            continue
        if (v >= th) if direction == ">=" else (v <= th):
            out.append(r)
    return out


def _net(rows, cost):
    return [float(r["ret_gross"]) - cost for r in rows]


def _choose(rows, spec):
    best = None
    for th in spec["grid"]:
        k = _keep(rows, spec["feature"], spec["direction"], th)
        if len(k) < MIN_KEEP:
            continue
        m = mean(_net(k, spec["cost_pct"]))
        if best is None or m > best[1]:
            best = (th, m)
    return best[0] if best else None


def _perm_p(test_all: List[float], kept: List[float], seed: int) -> float:
    if not kept or len(kept) >= len(test_all):
        return 1.0
    obs = mean(kept)
    rnd = random.Random(seed)
    hits = sum(1 for _ in range(PERMS) if mean(rnd.sample(test_all, len(kept))) >= obs)
    return (hits + 1) / (PERMS + 1)


def _mc(xs: List[float], seed: int) -> dict:
    if len(xs) < 5:
        return {}
    rnd = random.Random(seed)
    tots = sorted(sum(rnd.choices(xs, k=len(xs))) for _ in range(BOOT))
    dds = []
    for _ in range(300):
        eq = peak = dd = 0.0
        for x in rnd.sample(xs, len(xs)):
            eq += x
            peak = max(peak, eq)
            dd = min(dd, eq - peak)
        dds.append(dd)
    return dict(p_total_below_0=round(sum(1 for t in tots if t < 0) / BOOT, 3), total_p5=round(tots[int(0.05 * BOOT)], 2),
                total_median=round(tots[BOOT // 2], 2), max_dd_median=round(median(dds), 2))


def _walk_forward(rows, spec):
    n = len(rows)
    size = n // FOLDS
    out = []
    for i in range(1, FOLDS):
        train, test = rows[:i * size], rows[i * size:(i + 1) * size if i < FOLDS - 1 else n]
        th = _choose(train, spec)
        if th is None or not test:
            out.append(None)
            continue
        k = _keep(test, spec["feature"], spec["direction"], th)
        if not k:
            out.append(None)
            continue
        out.append(round(mean(_net(k, spec["cost_pct"])) - mean(_net(test, spec["cost_pct"])), 4))
    return out


def run(home: str, vid: str, rows: List[dict], now: Optional[datetime] = None, seed: int = 11) -> dict:
    """Run a registered experiment once on `rows` (each {t, ret_gross, features}). Appends the result; returns it."""
    doc = load(home)
    spec = doc["experiments"].get(vid)
    if not spec:
        raise KeyError(f"not registered: {vid}")
    for r in rows:
        bad = [k for k in (r.get("features") or {}) if any(f in k.lower() for f in FORBIDDEN)]
        if bad:
            raise ValueError(f"row features look like results: {bad}")
    rows = sorted((r for r in rows if r.get("ret_gross") is not None), key=lambda r: r["t"])
    fam = spec["family"]
    doc["trials"][fam] = doc["trials"].get(fam, 0) + 1
    trials = doc["trials"][fam]
    cut = int(len(rows) * TRAIN_SHARE)
    train, test = rows[:cut], rows[cut:]
    th = _choose(train, spec)
    res = dict(time=(now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), n=len(rows), n_train=len(train),
               n_test=len(test), threshold=th, trial_in_family=trials,
               train_period=[train[0]["t"][:10], train[-1]["t"][:10]] if train else None,
               test_period=[test[0]["t"][:10], test[-1]["t"][:10]] if test else None)
    c = spec["cost_pct"]
    if th is None or len(test) < 5:
        res.update(verdict="inconclusive", why_he="מעט מדי נתונים כדי לבחור סף על נתוני האימון")
    else:
        kept = _keep(test, spec["feature"], spec["direction"], th)
        dropped = [r for r in test if r not in kept]
        all_net, kept_net, drop_net = _net(test, c), _net(kept, c), _net(dropped, c)
        p = _perm_p(all_net, kept_net, seed) if kept_net else 1.0
        p_adj = min(1.0, p * trials)
        wf = _walk_forward(rows, spec)
        wf_ok = sum(1 for x in wf if x is not None and x > 0)
        wf_n = sum(1 for x in wf if x is not None)
        res.update(all_avg_net=round(mean(all_net), 4), kept_n=len(kept),
                   kept_avg_net=round(mean(kept_net), 4) if kept_net else None,
                   dropped_n=len(dropped), dropped_avg_net=round(mean(drop_net), 4) if drop_net else None,
                   improvement=round(mean(kept_net) - mean(all_net), 4) if kept_net else None,
                   p_value=round(p, 4), p_adjusted=round(p_adj, 4), walk_forward=wf, folds_better=wf_ok, folds=wf_n,
                   monte_carlo=_mc(kept_net, seed))
        imp = res["improvement"]
        if len(test) < MIN_TEST:
            res.update(verdict="inconclusive", why_he=f"מבחן קטן מדי ({len(test)} עסקאות, צריך {MIN_TEST})")
        elif len(kept) < MIN_KEEP // 2:
            res.update(verdict="inconclusive", why_he=f"הסינון השאיר רק {len(kept)} עסקאות במבחן, מעט מדי כדי לדעת")
        elif imp is not None and imp > 0 and p_adj < ALPHA and wf_n and wf_ok > wf_n / 2 and mean(kept_net) > 0:
            res.update(verdict="accepted", why_he="שיפור אחרי עלויות בנתונים שלא שימשו לבחירה, מובהק אחרי תיקון, ורוב הקפלים מסכימים")
        elif imp is not None and imp <= 0:
            res.update(verdict="rejected", why_he="הסינון לא שיפר אחרי עלויות בנתוני המבחן")
        else:
            res.update(verdict="rejected" if p_adj >= 0.5 else "inconclusive",
                       why_he=f"לא מובהק אחרי תיקון לריבוי ניסויים (p מתוקן {p_adj:.2f})"
                       + ("" if mean(kept_net) > 0 else "; גם אחרי הסינון התוחלת לא חיובית"))
    spec["results"].append(res)
    spec["status"] = res["verdict"]
    write_json(_path(home), doc)
    return res


# ------------------------------------------------------------------ hypotheses from the journal
def rows_from_journal(home: str, strategy_prefix: str, cost_pct: float, as_of: Optional[str] = None) -> List[dict]:
    """Cases with a known result -> lab rows. The journal's results are net of cost, so cost is added back to get the
    gross, and each experiment applies its own cost (same cost for baseline and variant)."""
    from . import memory
    out = []
    for c in memory.cases(home, as_of):
        if not (c.get("strategy") or "").startswith(strategy_prefix) or not c.get("result"):
            continue
        r = c["result"].get("ret_pct")
        if r is None:
            continue
        cc = c["result"].get("cost_pct")
        out.append(dict(t=c["t_event"], ret_gross=float(r) + float(cc if cc is not None else cost_pct),
                        features=c.get("features") or {}, key=c["key"]))
    return out


BUILTIN = [   # pre-registered on 2026-12-14, before any of them was run
    dict(name="radar_score_floor", family="us_radar_filters", feature="score", direction=">=", grid=[60, 70, 80, 90],
         data="journal:radar_", cost_pct=0.25, survivorship_risk=False,
         hypothesis_he="ברדאר ניו יורק, לקחת רק סיגנלים עם ציון גבוה משפר את התוצאה אחרי עלויות"),
    dict(name="radar_rr_floor", family="us_radar_filters", feature="reward_risk", direction=">=", grid=[1.5, 2.0, 2.5, 3.0],
         data="journal:radar_", cost_pct=0.25,
         hypothesis_he="ברדאר ניו יורק, יחס רווח-סיכון גבוה יותר משפר את התוצאה אחרי עלויות"),
    dict(name="radar_wide_stop", family="us_radar_filters", feature="risk_pct", direction=">=", grid=[0.5, 0.75, 1.0, 1.5],
         data="journal:radar_", cost_pct=0.25,
         hypothesis_he="סטופ רחוק מספיק (ביחס לעלות) מונע עסקאות שהעמלות הופכות להפסדיות"),
    dict(name="tase_gap_size", family="tase_filters", feature="gap_diff_pct", direction=">=", grid=[1.0, 1.5, 2.0, 3.0],
         data="journal:tase_", cost_pct=0.35,
         hypothesis_he="בתל אביב, פער גדול יותר מהמחיר של ניו יורק משפר את התוצאה אחרי עלויות"),
]


def run_builtin(home: str, now: Optional[datetime] = None) -> List[dict]:
    out = []
    for b in BUILTIN:
        b = dict(b)
        name, fam, data, cost = b.pop("name"), b.pop("family"), b.pop("data"), b["cost_pct"]
        e = register(home, name, fam, b.pop("hypothesis_he"), b.pop("feature"), b.pop("direction"), b.pop("grid"),
                     data, b.pop("cost_pct"), b.pop("survivorship_risk", False), now=now)
        rows = rows_from_journal(home, data.split(":", 1)[1], cost)
        if not rows:
            continue
        if any(f.get("gap_diff_pct") is not None for f in (r["features"] for r in rows)):
            for r in rows:                                   # gap size regardless of side
                g = r["features"].get("gap_diff_pct")
                if g is not None:
                    r["features"] = dict(r["features"], gap_diff_pct=abs(g))
        res = run(home, f"{e['name']}@{e['hash']}", rows, now=now)
        out.append(dict(name=e["name"], **{k: res.get(k) for k in ("verdict", "n_test", "improvement", "p_adjusted", "why_he")}))
    return out


def propose(home: str, hypotheses_he: List[str], now: Optional[datetime] = None) -> int:
    """Debrief / missed-trade lessons enter the lab as PROPOSED ideas (text only) until someone writes their test."""
    doc = load(home)
    pr = doc.setdefault("proposed", {})
    n = 0
    for h in hypotheses_he:
        if h not in pr:
            pr[h] = dict(since=(now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), status="proposed")
            n += 1
    if n:
        write_json(_path(home), doc)
    return n


def summary(home: str) -> dict:
    doc = load(home)
    ex = list(doc["experiments"].values())
    by = {s: [dict(name=e["name"], hypothesis_he=e["hypothesis_he"], last=(e["results"] or [{}])[-1].get("why_he"))
              for e in ex if e["status"] == s] for s in STATUSES}
    return dict(counts={s: len(v) for s, v in by.items()}, by_status=by, trials=doc.get("trials", {}),
                proposed_ideas=len(doc.get("proposed") or {}))
