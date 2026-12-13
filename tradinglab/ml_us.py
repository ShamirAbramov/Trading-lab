"""Machine learning for the New York breakout radar: P(a breakout ends in profit).

Why a replay: the live record has only ~150 closed radar signals, too few to learn from. So the LIVE radar rules
(radar.arm_levels + radar.check, unchanged) are replayed on real 5-minute bars of the most liquid US stocks: every
breakout the live radar would have fired becomes one example. Yahoo keeps 5-minute bars for ~60 days only, so every
weekly run ADDS the new days to an archive (lab/ml_us_rows.json) - the data set grows by itself, week after week.

Trade, as the live robot: buy-stop AT the break of the day's high, stop 1.5 ATR below the level, 2R target, else out at
the close; $0.02/share cost. Label: R > 0.
Features (known at the break): radar score, relative volume, % up on the day, % above VWAP, stop distance, minutes from
the open, SPY below its VWAP, the stock's opening gap, yesterday's move, 20-day volatility, dollar volume, and how many
breakouts the stock already had today.

Honest test, walk-forward by week: train only on earlier weeks, score the next one. ACTIVE only if out-of-sample AUC
>= 0.55 and the top half beats the bottom half in most weeks. Shadow only: nothing here changes a trade.
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean, median, pstdev
from typing import Dict, List, Optional

from . import ml, radar
from .core import calendar as cal
from .core.io import read_json, write_json

FEATS = ["score", "rvol", "change_pct", "above_vwap_pct", "risk_pct", "minutes", "spy_weak", "gap_open_pct",
         "prev_ret", "vol20", "log_dollar_vol", "nth_today"]
SLIP = 0.02
MIN_TRAIN = 500
AUC_MIN = 0.55
KEEP_ROWS = 30000            # ~1 year of replays; older rows drop off
RETRAIN_DAYS = 7
INDEXES = ("SPY", "QQQ", "IWM", "DIA")


def _path(home):
    return os.path.join(home, "ml_us.json")


def _rows_path(home):
    return os.path.join(home, "ml_us_rows.json")


def daily_feats(prior) -> Optional[dict]:
    """From daily bars before the day: yesterday's move, 20-day volatility (%), dollar volume, avg volume."""
    if len(prior) < 22:
        return None
    rets = [100 * (prior[i].close / prior[i - 1].close - 1) for i in range(len(prior) - 20, len(prior)) if prior[i - 1].close]
    return dict(prev_close=prior[-1].close, prev_ret=100 * (prior[-1].close / prior[-2].close - 1) if prior[-2].close else 0.0,
                vol20=pstdev(rets) if len(rets) > 5 else 2.0,
                log_dollar_vol=math.log10(max(1.0, sum(b.close * b.volume for b in prior[-20:]) / 20)),
                adv=sum(b.volume for b in prior[-20:]) / 20)


def replay_day(bars, df: dict, spy_weak_at: Dict[datetime, bool]) -> List[dict]:
    """Every breakout the live radar would have fired on one session of 5-minute bars, with features and R."""
    out, used = [], set()
    s = cal.session(cal.to_et(bars[0].time).date())
    if not s:
        return out
    o = s[0]
    for i in range(3, len(bars) - 1):
        lv = radar.arm_levels(bars[:i], df["prev_close"], df["adv"])
        if not lv or round(lv["hod"], 2) in used:
            continue
        trigger = lv["hod"] * (1 + radar.BREAK_MARGIN)
        b = bars[i]
        if b.high < trigger:
            continue
        mins = (b.time - o).total_seconds() / 60
        weak = spy_weak_at.get(bars[i - 1].time)
        e = radar.check("X", lv, dict(price=trigger, day_volume=sum(x.volume for x in bars[:i])), mins, min_minutes=5,
                        market_weak=weak)
        if not e:
            continue
        used.add(round(lv["hod"], 2))
        entry = max(trigger, b.open)
        stop, target = e["stop"], e["target"]
        risk = entry - stop
        if risk <= 0:
            continue
        exit_px = None
        if b.low <= stop:
            exit_px = stop
        else:
            for x in bars[i + 1:]:
                if x.low <= stop:
                    exit_px = min(stop, x.open)
                    break
                if x.high >= target:
                    exit_px = max(target, x.open)
                    break
        if exit_px is None:
            exit_px = bars[-1].close if b.high < target else target
        R = (exit_px - entry - SLIP) / risk
        x = dict(score=e["score"], rvol=min(e["rvol"], 20.0), change_pct=e["change_pct"], above_vwap_pct=e["above_vwap_pct"],
                 risk_pct=e["risk_pct"], minutes=mins, spy_weak=1.0 if weak else 0.0,
                 gap_open_pct=100 * (bars[0].open / df["prev_close"] - 1) if df["prev_close"] else 0.0,
                 prev_ret=df["prev_ret"], vol20=df["vol20"], log_dollar_vol=df["log_dollar_vol"], nth_today=float(len(used) - 1))
        out.append(dict(t=b.time.isoformat(), x={k: round(v, 4) for k, v in x.items()}, R=round(R, 4),
                        ret=round(100 * (exit_px - entry - SLIP) / entry, 4), y=1 if R > 0 else 0,
                        grade_time=mins <= radar.A_LAST_MINUTE))
    return out


def spy_weak_map(spy_bars) -> Dict[datetime, bool]:
    by = defaultdict(list)
    for b in spy_bars:
        by[cal.to_et(b.time).date()].append(b)
    out = {}
    for bars in by.values():
        pv = v = 0.0
        for b in bars:
            pv += (b.high + b.low + b.close) / 3 * b.volume
            v += b.volume
            out[b.time] = b.close <= (pv / v if v else b.close)
    return out


def collect(provider, symbols: List[str], end: date, days: int = 59, log=print, workers: int = 8) -> List[dict]:
    """Replay the radar on the last `days` of 5-minute bars for `symbols`."""
    from .core.parallel import pmap
    rd = pmap(lambda s: provider.daily(s, end - timedelta(days=140), end + timedelta(days=1)).bars, symbols, workers=workers)
    ri = pmap(lambda s: provider.intraday(s, "5m", days).bars, list(symbols) + ["SPY"], workers=workers)
    okS, spy = ri.get("SPY", (False, None))
    weak = spy_weak_map(spy) if okS and spy else {}
    rows = []
    for s in symbols:
        if s in INDEXES:
            continue
        okd, daily = rd.get(s, (False, None))
        oki, intra = ri.get(s, (False, None))
        if not okd or not oki or not daily or not intra:
            continue
        by = defaultdict(list)
        for b in intra:
            by[cal.to_et(b.time).date()].append(b)
        for d, bars in sorted(by.items()):
            if d >= end and cal.to_et(datetime.now(timezone.utc)).date() == d:
                continue                                        # today's session is not finished
            df = daily_feats([b for b in daily if cal.to_et(b.time).date() < d])
            if not df or len(bars) < 30:
                continue
            for r in replay_day(bars, df, weak):
                r.update(symbol=s, day=d.isoformat())
                rows.append(r)
    log(f"ml_us: replayed {len(symbols)} symbols, {len(rows)} breakouts")
    return rows


def merge(old: List[dict], new: List[dict]) -> List[dict]:
    seen = {(r["symbol"], r["t"]) for r in new}
    rows = [r for r in old if (r["symbol"], r["t"]) not in seen] + new
    rows.sort(key=lambda r: r["t"])
    return rows[-KEEP_ROWS:]


def _vec(x):
    return [float(x[k]) for k in FEATS]


def _week(day: str) -> str:
    y, w, _ = date.fromisoformat(day).isocalendar()
    return f"{y}-W{w:02d}"


def _r(v, n=3):
    return None if v is None else round(v, n)


def walk_forward(rows: List[dict], min_train: int = MIN_TRAIN, epochs: int = 150) -> dict:
    ws = sorted({_week(r["day"]) for r in rows})
    preds, folds = [], []
    for w in ws:
        train = [r for r in rows if _week(r["day"]) < w]
        test = [r for r in rows if _week(r["day"]) == w]
        if len(train) < min_train or len(test) < 20:
            continue
        m = ml.fit([_vec(r["x"]) for r in train], [r["y"] for r in train], l2=2.0, epochs=epochs)
        p = [ml.predict(m, _vec(r["x"])) for r in test]
        cut = median(p)
        top = [r["R"] for r, q in zip(test, p) if q > cut]
        bot = [r["R"] for r, q in zip(test, p) if q <= cut]
        folds.append(dict(week=w, n=len(test), auc=_r(ml.auc(p, [r["y"] for r in test])),
                          top_R=_r(mean(top)) if top else None, bottom_R=_r(mean(bot)) if bot else None))
        preds += list(zip(p, test))
    if not preds:
        return dict(n_test=0, folds=[])
    p = [a for a, _ in preds]
    rs = [b for _, b in preds]
    order = sorted(range(len(p)), key=lambda k: -p[k])
    half = len(order) // 2
    top, bot = [rs[k] for k in order[:half]], [rs[k] for k in order[half:]]
    beat = sum(1 for f in folds if f["top_R"] is not None and f["bottom_R"] is not None and f["top_R"] > f["bottom_R"])
    return dict(n_test=len(rs), auc=_r(ml.auc(p, [r["y"] for r in rs])), all_R=_r(mean(r["R"] for r in rs)),
                top_half_R=_r(mean(r["R"] for r in top)), bottom_half_R=_r(mean(r["R"] for r in bot)),
                win_all=_r(100 * mean(r["y"] for r in rs), 1), win_top=_r(100 * mean(r["y"] for r in top), 1),
                weeks=len(folds), weeks_top_beat=beat, first_test=folds[0]["week"], folds=folds)


def build(rows: List[dict], now: datetime) -> dict:
    rows = sorted(rows, key=lambda r: r["t"])
    wf = walk_forward(rows)
    active = bool(wf.get("auc") and wf["auc"] >= AUC_MIN and wf.get("weeks")
                  and wf["weeks_top_beat"] > wf["weeks"] / 2 and wf["top_half_R"] > wf["all_R"])
    model = ml.fit([_vec(r["x"]) for r in rows], [r["y"] for r in rows], l2=2.0, epochs=150) if len(rows) >= MIN_TRAIN else None
    return dict(updated=now.isoformat(), features=FEATS, n_samples=len(rows),
                n_symbols=len({r["symbol"] for r in rows}), n_days=len({r["day"] for r in rows}),
                first_day=min(r["day"] for r in rows) if rows else None, last_day=max(r["day"] for r in rows) if rows else None,
                walk_forward=wf, active=active, model=model, mode="shadow",
                rule=f"active only if out-of-sample AUC >= {AUC_MIN} and the top half beats the bottom half in most weeks")


def liquid_symbols(provider, end: date, n: int = 600, http=None) -> List[str]:
    from .core.parallel import pmap
    from .data.universe import full_universe
    syms = list(full_universe())
    rd = pmap(lambda s: provider.daily(s, end - timedelta(days=45), end + timedelta(days=1)).bars, syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r[-20:]) / 20 for s, (ok, r) in rd.items() if ok and r and len(r) > 15}
    return [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 5e6 and s not in INDEXES][:n]


def update(home: str, provider, now: Optional[datetime] = None, log=print, n_symbols: int = 600, force: bool = False):
    """Weekly: replay the last ~60 days, add them to the archive, retrain and re-test."""
    now = now or datetime.now(timezone.utc)
    doc = read_json(_path(home))
    if doc and not force and (now - datetime.fromisoformat(doc["updated"])).days < RETRAIN_DAYS:
        return doc
    syms = liquid_symbols(provider, now.date(), n_symbols)
    rows = merge((read_json(_rows_path(home)) or {}).get("rows") or [], collect(provider, syms, now.date(), log=log))
    write_json(_rows_path(home), dict(updated=now.isoformat(), rows=rows), indent=None)
    doc = build(rows, now)
    write_json(_path(home), doc)
    wf = doc["walk_forward"]
    log(f"ml_us: {doc['n_samples']} breakouts over {doc['n_days']} days, walk-forward AUC {wf.get('auc')}, active={doc['active']}")
    return doc


def score_event(doc: Optional[dict], provider, symbol: str, setup: dict, signal_time: str) -> Optional[dict]:
    """P(profit) for a live breakout, from the radar facts the live run saw plus daily bars before that day."""
    if not doc or not doc.get("model"):
        return None
    need = ("score", "rvol", "change_pct", "above_vwap_pct", "risk_pct", "minutes")
    if any(setup.get(k) is None for k in need):
        return None
    d = cal.to_et(datetime.fromisoformat(signal_time)).date()
    try:
        daily = provider.daily(symbol, d - timedelta(days=60), d).bars
        intra = provider.intraday(symbol, "5m", 2).bars
    except Exception:
        return None
    df = daily_feats([b for b in daily if cal.to_et(b.time).date() < d])
    today = [b for b in intra if cal.to_et(b.time).date() == d]
    if not df or not today:
        return None
    x = dict(score=setup["score"], rvol=min(setup["rvol"], 20.0), change_pct=setup["change_pct"],
             above_vwap_pct=setup["above_vwap_pct"], risk_pct=setup["risk_pct"], minutes=setup["minutes"],
             spy_weak=1.0 if setup.get("market_weak") else 0.0,
             gap_open_pct=100 * (today[0].open / df["prev_close"] - 1), prev_ret=df["prev_ret"], vol20=df["vol20"],
             log_dollar_vol=df["log_dollar_vol"], nth_today=0.0)
    wf = doc.get("walk_forward") or {}
    return dict(prob=round(ml.predict(doc["model"], _vec(x)), 3), n_samples=doc.get("n_samples"), auc=wf.get("auc"),
                active=bool(doc.get("active")))
