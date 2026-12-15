"""Machine learning for the Tel Aviv gap trade: P(this morning's signal ends the day in profit).

Data: about five years of daily bars for every pair in tase.PAIRS (New York + Tel Aviv) and USD/ILS. Every past day
where the same rule as the live robot fired (Tel Aviv open 1%..15% away from the price implied by the last New York
close, liquid names only) becomes one example. Label: the open -> close trade, after the 0.2% cost, was positive.

Features (all known at the Tel Aviv open, nothing from later in the day):
  gap size, buy or short, New York's last day move, Tel Aviv's last day move, how far the open already moved from
  yesterday's Tel Aviv close (in the trade's direction), 20-day volatility, gap / volatility, USD/ILS last move,
  days since the New York close, turnover, this stock's own past hit rate and its last 8 signals (only days before),
  how unusual today's gap is for this stock (gap / its normal drift from New York), and 5-day moves in both markets.

Models: L2 logistic regression and boosted decision stumps (ml.py; pure Python, nothing paid). Both are tested
walk-forward; the one that did better on data it never saw is used.
Honest test, walk-forward: for every quarter, train only on the days before it and score that quarter. The model is
ACTIVE only if, out of sample, its AUC is >= 0.55 AND the signals it ranks in the top half beat the bottom half in
most quarters. Otherwise it is published as "not active" and is only another, weak, voice.
Shadow only: nothing here changes a trade.
"""
from __future__ import annotations

import math
import os
from datetime import date, datetime, timedelta, timezone
from statistics import mean, median, pstdev
from typing import Dict, List, Optional

from . import ml
from .core.io import read_json, write_json
from .tase import COST, MAX_GAP, MIN_TURNOVER_ILS, PAIRS, THRESHOLD

FEATS = ["gap_abs", "long", "us_ret1", "ta_ret1", "open_move", "vol20", "gap_vol", "fx_ret1", "days_since_us",
         "log_turnover", "hit_rate", "gap_z", "noise", "us_ret5", "ta_ret5", "recent_hit"]
KINDS = ("logit", "gbm")     # straight-line model and boosted decision stumps; the walk-forward test picks one
RECENT_N = 8
RECENT_RECORD = 20          # a stock's recent record = its last 20 signals: the window an honest yearly choice picked
                            # every year (experiments/tase_sizing.py, 14.12: +0.216%/trade, every year positive)
HISTORY_DAYS = 1900          # ~5 years of daily bars
MIN_TRAIN = 300              # examples before the first walk-forward test quarter
RETRAIN_DAYS = 7
AUC_MIN = 0.55


def _path(home):
    return os.path.join(home, "ml_tase.json")


def _quarter(d: str) -> str:
    return f"{d[:4]}Q{(int(d[5:7]) - 1) // 3 + 1}"


def _hit(wins: int, n: int) -> float:
    return (wins + 1) / (n + 2)            # shrunk toward 50% when the stock has few past signals


def feature_row(U, T, FX, d: date, open_raw: float, hit_rate: float, recent_hit: float = 0.5) -> Optional[dict]:
    """Features + implied price for Tel Aviv day d, from daily bars strictly before d (and d's open)."""
    pu_bars = [b for b in U if b.time.date() < d]
    pt = [b for b in T if b.time.date() < d]
    if len(pu_bars) < 2 or len(pt) < 30 or not open_raw:
        return None
    fxd = {b.time.date(): b.close for b in FX if b.time.date() < d}
    pu = pu_bars[-1].time.date()
    if (d - pu).days > 4 or pu not in fxd:
        return None
    U_ = {b.time.date(): b.close for b in pu_bars}
    ks = [b.close / fxd[b.time.date()] / U_[b.time.date()] for b in pt[-250:]
          if b.time.date() in U_ and b.time.date() in fxd and U_[b.time.date()] and fxd[b.time.date()]]
    if len(ks) < 30:
        return None
    k = median(ks)
    noise = pstdev([100 * (r / k - 1) for r in ks[-60:]]) or 1.0     # how far this stock usually drifts from New York
    unit = 100.0 if k > 20 else 1.0
    turnover = median(b.close * b.volume / unit for b in pt[-20:])
    implied = pu_bars[-1].close * k * fxd[pu]
    diff = 100 * (implied / open_raw - 1)
    long = diff > 0
    s = 1 if long else -1
    rets = [100 * (pt[i].close / pt[i - 1].close - 1) for i in range(len(pt) - 20, len(pt)) if pt[i - 1].close]
    vol = pstdev(rets) if len(rets) > 5 else 1.0
    fx_days = sorted(x for x in fxd if x <= pu)
    fx1 = 100 * (fxd[fx_days[-1]] / fxd[fx_days[-2]] - 1) if len(fx_days) >= 2 else 0.0
    x = dict(gap_abs=abs(diff), long=1.0 if long else 0.0,
             us_ret1=s * 100 * (pu_bars[-1].close / pu_bars[-2].close - 1) if pu_bars[-2].close else 0.0,
             ta_ret1=s * 100 * (pt[-1].close / pt[-2].close - 1) if pt[-2].close else 0.0,
             open_move=s * 100 * (open_raw / pt[-1].close - 1) if pt[-1].close else 0.0,
             vol20=vol or 1.0, gap_vol=abs(diff) / (vol or 1.0), fx_ret1=s * fx1,
             days_since_us=float((d - pu).days), log_turnover=math.log10(max(turnover, 1.0)), hit_rate=hit_rate,
             gap_z=abs(diff) / noise, noise=noise,
             us_ret5=s * 100 * (pu_bars[-1].close / pu_bars[-6].close - 1) if len(pu_bars) > 6 and pu_bars[-6].close else 0.0,
             ta_ret5=s * 100 * (pt[-1].close / pt[-6].close - 1) if len(pt) > 6 and pt[-6].close else 0.0,
             recent_hit=recent_hit)
    return dict(x=x, diff=diff, long=long, turnover=turnover, implied_raw=implied)


def bad_bar(b, prev) -> bool:
    """A Tel Aviv daily bar that cannot be traded as recorded: no volume, a flat day, or an open copied from
    yesterday's close (Yahoo fills a missing open that way). 5-year check (experiments/tase_data_quality.py, 15.12):
    10.8% of examples, and they showed a fake +0.33%/trade vs -0.06% on clean days."""
    return (not b.volume or b.high == b.low
            or bool(prev and prev.close and round(b.open, 4) == round(prev.close, 4)))


def samples(D: Dict[str, list]) -> List[dict]:
    """Every past day the live rule would have fired, with features and the open->close result."""
    FX = D.get("ILS=X") or []
    out = []
    for us, ta in PAIRS.items():
        U, T = D.get(us) or [], D.get(ta) or []
        if not U or not T or not FX:
            continue
        wins = n = 0
        last: List[int] = []
        for i in range(40, len(T)):
            b = T[i]
            d = b.time.date()
            if not b.open or not b.close or bad_bar(b, T[i - 1]):
                continue
            f = feature_row(U, T[:i], FX, d, b.open, _hit(wins, n), _hit(sum(last), len(last)))
            if not f or f["turnover"] < MIN_TURNOVER_ILS or not (THRESHOLD <= abs(f["diff"]) < MAX_GAP):
                continue
            ret = (1 if f["long"] else -1) * 100 * (b.close / b.open - 1) - COST
            out.append(dict(day=d.isoformat(), symbol=us, x=f["x"], ret=ret, y=1 if ret > 0 else 0))
            wins, n = wins + (ret > 0), n + 1
            last = (last + [1 if ret > 0 else 0])[-RECENT_N:]
    out.sort(key=lambda r: (r["day"], r["symbol"]))
    return out


def _vec(x: dict) -> List[float]:
    return [float(x[k]) for k in FEATS]


def walk_forward(rows: List[dict], min_train: int = MIN_TRAIN, kind: str = "logit") -> dict:
    """Train on everything before each quarter, test on that quarter. Returns out-of-sample metrics."""
    qs = sorted({_quarter(r["day"]) for r in rows})
    preds, folds = [], []
    for q in qs:
        train = [r for r in rows if _quarter(r["day"]) < q]
        test = [r for r in rows if _quarter(r["day"]) == q]
        if len(train) < min_train or len(test) < 8:
            continue
        m = ml.model_fit(kind, [_vec(r["x"]) for r in train], [r["y"] for r in train])
        p = [ml.model_predict(m, _vec(r["x"])) for r in test]
        cut = median(p)
        top = [r["ret"] for r, pp in zip(test, p) if pp > cut]
        bot = [r["ret"] for r, pp in zip(test, p) if pp <= cut]
        folds.append(dict(quarter=q, n=len(test), auc=_r(ml.auc(p, [r["y"] for r in test])),
                          top_avg=_r(mean(top)) if top else None, bottom_avg=_r(mean(bot)) if bot else None))
        preds += [(pp, r) for pp, r in zip(p, test)]
    if not preds:
        return dict(n_test=0, folds=[])
    p = [x[0] for x in preds]
    rs = [x[1] for x in preds]
    a = ml.auc(p, [r["y"] for r in rs])
    order = sorted(range(len(p)), key=lambda k: -p[k])
    half = len(order) // 2
    top = [rs[k]["ret"] for k in order[:half]]
    bot = [rs[k]["ret"] for k in order[half:]]
    beat = sum(1 for f in folds if f["top_avg"] is not None and f["bottom_avg"] is not None and f["top_avg"] > f["bottom_avg"])
    return dict(n_test=len(rs), auc=_r(a), all_avg=_r(mean(r["ret"] for r in rs)), top_half_avg=_r(mean(top)),
                bottom_half_avg=_r(mean(bot)), win_all=_r(100 * mean(r["y"] for r in rs), 1),
                win_top=_r(100 * mean(rs[k]["y"] for k in order[:half]), 1), quarters=len(folds), quarters_top_beat=beat,
                first_test=folds[0]["quarter"], folds=folds)


def _r(v, n=3):
    return None if v is None else round(v, n)


def fetch(provider, end: date, days: int = HISTORY_DAYS, log=print) -> Dict[str, list]:
    D = {}
    for s in list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]:
        try:
            D[s] = provider.daily(s, end - timedelta(days=days), end + timedelta(days=1)).bars
        except Exception as e:
            log(f"ml_tase: no data for {s}: {type(e).__name__}")
    return D


def _sort_quality(wf: dict, per: str, top: str, bot: str):
    """How well a model sorted the trades it never saw: share of periods its top half beat its bottom half, then the gap
    between the halves. That is what a trader would feel; AUC alone can prefer a model that ranks wins but not money."""
    if not wf.get(per):
        return (0.0, 0.0)
    return (wf[per + "_top_beat"] / wf[per], (wf.get(top) or 0) - (wf.get(bot) or 0))


def build(D: Dict[str, list], now: datetime) -> dict:
    rows = samples(D)
    tests = {k: walk_forward(rows, kind=k) for k in KINDS}
    kind = max(KINDS, key=lambda k: _sort_quality(tests[k], "quarters", "top_half_avg", "bottom_half_avg"))   # better at sorting money, unseen data
    wf = tests[kind]
    active = bool(wf.get("auc") and wf["auc"] >= AUC_MIN and wf.get("quarters")
                  and wf["quarters_top_beat"] > wf["quarters"] / 2 and wf["top_half_avg"] > wf["all_avg"])
    model = ml.model_fit(kind, [_vec(r["x"]) for r in rows], [r["y"] for r in rows]) if len(rows) >= MIN_TRAIN else None
    stocks = {}
    for r in rows:
        s = stocks.setdefault(r["symbol"], dict(n=0, wins=0, last=[], sum_pct=0.0))
        s["n"] += 1
        s["wins"] += r["y"]
        s["sum_pct"] += r["ret"]
        if r["x"]["gap_abs"] < 6.0:                      # the robot's own gaps (1-6%) for the recent record
            s.setdefault("recent", []).append(r["ret"])
            s["recent"] = s["recent"][-RECENT_RECORD:]
        s["last"] = (s["last"] + [r["y"]])[-RECENT_N:]
    for s in stocks.values():
        s["avg_pct"] = round(s.pop("sum_pct") / s["n"], 3) if s["n"] else None
        rec = s.pop("recent", [])
        s["recent_n"] = len(rec)
        s["recent_avg_pct"] = round(sum(rec) / len(rec), 3) if rec else None
    compare = {k: {x: v.get(x) for x in ("auc", "top_half_avg", "bottom_half_avg", "quarters_top_beat", "quarters")}
               for k, v in tests.items()}
    return dict(updated=now.isoformat(), features=FEATS, n_samples=len(rows),
                first_day=rows[0]["day"] if rows else None, last_day=rows[-1]["day"] if rows else None,
                walk_forward=wf, active=active, model=model, stocks=stocks, kind=kind, compare=compare,
                recent_record=RECENT_RECORD,
                rule=f"active only if out-of-sample AUC >= {AUC_MIN} and the top half beats the bottom half in most quarters",
                mode="shadow")


def ensure(home: str, provider, now: Optional[datetime] = None, log=print, force: bool = False) -> Optional[dict]:
    """Load the model; (re)train it from fresh data when missing or older than a week."""
    now = now or datetime.now(timezone.utc)
    doc = read_json(_path(home))
    fresh = (doc and doc.get("updated") and doc.get("features") == FEATS
             and doc.get("recent_record") == RECENT_RECORD and set(doc.get("stocks") or {}) <= set(PAIRS)
             and all("recent_avg_pct" in v for v in (doc.get("stocks") or {}).values())
             and (now - datetime.fromisoformat(doc["updated"])).days < RETRAIN_DAYS)
    if fresh and not force or provider is None:
        return doc
    D = fetch(provider, now.date(), log=log)
    doc = build(D, now)
    write_json(_path(home), doc)
    wf = doc["walk_forward"]
    log(f"ml_tase: trained on {doc['n_samples']} signals, walk-forward AUC {wf.get('auc')}, active={doc['active']}")
    return doc


def score(doc: Optional[dict], provider, symbol: str, day: str, open_ils: float, unit_hint: Optional[float] = None) -> Optional[dict]:
    """P(profit) for a live Tel Aviv signal. open_ils is the open in shekels (as the live row stores it)."""
    if not doc or not doc.get("model") or symbol not in PAIRS:
        return None
    d = date.fromisoformat(day)
    try:
        U = provider.daily(symbol, d - timedelta(days=420), d).bars
        T = provider.daily(PAIRS[symbol], d - timedelta(days=420), d).bars
        FX = provider.daily("ILS=X", d - timedelta(days=420), d).bars
    except Exception:
        return None
    T = [b for b in T if b.time.date() < d]
    if not T:
        return None
    st = (doc.get("stocks") or {}).get(symbol) or dict(n=0, wins=0, last=[])
    last = st.get("last") or []
    # the live row stores shekels; Yahoo quotes most .TA names in agorot: pick the unit that matches yesterday's close
    unit = unit_hint or (100.0 if T[-1].close > 20 * open_ils else 1.0)
    f = feature_row(U, T, FX, d, open_ils * unit, _hit(st["wins"], st["n"]), _hit(sum(last), len(last)))
    if not f:
        return None
    if doc.get("features") != FEATS:
        return None                                        # trained on an older feature list: wait for the retrain
    p = ml.model_predict(doc["model"], _vec(f["x"]))
    wf = doc.get("walk_forward") or {}
    return dict(prob=round(p, 3), n_samples=doc.get("n_samples"), auc=wf.get("auc"), active=bool(doc.get("active")),
                stock_past=dict(n=st["n"], wins=st["wins"]), kind=doc.get("kind", "logit"),
                x={k: round(v, 3) for k, v in f["x"].items()}, turnover_ils=round(f["turnover"]))
