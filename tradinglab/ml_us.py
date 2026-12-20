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

import json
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
KEEP_ROWS = 150000           # ~10 years of replays (Alpaca back-fill since 2016)
RETRAIN_DAYS = 7
INDEXES = ("SPY", "QQQ", "IWM", "DIA")


def _path(home):
    return os.path.join(home, "ml_us.json")


def _shard_dir(home):
    return os.path.join(home, "ml_us")


def _quarter(day: str) -> str:
    return f"{day[:4]}Q{(int(day[5:7]) - 1) // 3 + 1}"


def load_rows(home: str) -> List[dict]:
    """The replay archive: one gzip file per quarter (an old quarter's file never changes, so git stays small)."""
    import gzip
    rows = []
    d = _shard_dir(home)
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith("rows-") and f.endswith(".json.gz"):
            try:
                with gzip.open(os.path.join(d, f), "rt", encoding="utf-8") as fh:
                    rows += json.load(fh)
            except (OSError, ValueError):
                continue
    rows.sort(key=lambda r: r["t"])
    return rows


def save_rows(home: str, rows: List[dict]) -> None:
    """Write only the quarters whose rows changed."""
    import gzip
    d = _shard_dir(home)
    os.makedirs(d, exist_ok=True)
    by = defaultdict(list)
    for r in rows:
        by[_quarter(r["day"])].append(r)
    for q, rs in by.items():
        path = os.path.join(d, f"rows-{q}.json.gz")
        txt = json.dumps(sorted(rs, key=lambda r: (r["t"], r["symbol"])), separators=(",", ":"))
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                if fh.read() == txt:
                    continue
        except OSError:
            pass
        tmp = path + ".tmp"
        with gzip.GzipFile(tmp, "wb", mtime=0) as fh:           # mtime 0: same rows -> same bytes
            fh.write(txt.encode("utf-8"))
        os.replace(tmp, path)                                  # never a half-written file


def daily_feats(prior) -> Optional[dict]:
    """From daily bars before the day: yesterday's move, 20-day volatility (%), dollar volume, avg volume."""
    if len(prior) < 22:
        return None
    rets = [100 * (prior[i].close / prior[i - 1].close - 1) for i in range(len(prior) - 20, len(prior)) if prior[i - 1].close]
    return dict(prev_close=prior[-1].close, prev_ret=100 * (prior[-1].close / prior[-2].close - 1) if prior[-2].close else 0.0,
                vol20=pstdev(rets) if len(rets) > 5 else 2.0,
                log_dollar_vol=math.log10(max(1.0, sum(b.close * b.volume for b in prior[-20:]) / 20)),
                adv=sum(b.volume for b in prior[-20:]) / 20)


BAR = timedelta(minutes=5)                         # the replay works on 5-minute bars


def replay_day(bars, df: dict, spy_weak_at: Dict[datetime, bool]) -> List[dict]:
    """Every breakout the live radar would have fired on one session of 5-minute bars, with features and R."""
    out, used = [], set()
    s = cal.session(cal.to_et(bars[0].time).date())
    if not s:
        return out
    o = s[0]
    if any(b.time <= a.time for a, b in zip(bars, bars[1:])):
        return out                                   # Codex 20.12: two bars at one time (or out of order) make the
                                                     # label depend on their order, so the day gives no labels
    if any((b.time - o) % BAR for b in bars):
        return out                                   # Codex 20.12: a bar off the 5-minute grid from the open (even by
                                                     # a second) is the same problem in disguise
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
        gap = False
        if b.low <= stop:
            exit_px = stop
        else:
            prev = b.time
            for x in bars[i + 1:]:
                if x.time - prev > BAR:              # Codex 19.12: a missing bar before the exit can hide the stop
                    gap = True
                    break
                prev = x.time
                if x.low <= stop:
                    exit_px = min(stop, x.open)
                    break
                if x.high >= target:
                    exit_px = max(target, x.open)
                    break
            if exit_px is None and not gap and bars[-1].time + BAR < s[1]:
                gap = True                           # the day ends before the close: the time exit is not known
        if gap:
            continue                                 # no label rather than a wrong one
        if exit_px is None:
            exit_px = bars[-1].close if b.high < target else target
        R = (exit_px - entry - SLIP) / risk
        x = dict(score=e["score"], rvol=min(e["rvol"], 20.0), change_pct=e["change_pct"], above_vwap_pct=e["above_vwap_pct"],
                 risk_pct=e["risk_pct"], minutes=mins, spy_weak=1.0 if weak else 0.0,
                 gap_open_pct=100 * (bars[0].open / df["prev_close"] - 1) if df["prev_close"] else 0.0,
                 prev_ret=df["prev_ret"], vol20=df["vol20"], log_dollar_vol=df["log_dollar_vol"], nth_today=float(len(used) - 1))
        out.append(dict(t=b.time.isoformat(), x={k: round(v, 3) for k, v in x.items()}, R=round(R, 3), y=1 if R > 0 else 0))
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


def replay_symbol(daily, intra, weak, skip_day=None) -> List[dict]:
    """All radar breakouts for one stock: daily bars (for the day's context) + 5-minute bars, regular hours only."""
    by = defaultdict(list)
    for b in intra:
        et = cal.to_et(b.time)
        s = cal.session(et.date())
        if s and s[0] <= b.time < s[1]:
            by[et.date()].append(b)
    rows = []
    for d, bars in sorted(by.items()):
        if skip_day and d >= skip_day:
            continue
        df = daily_feats([b for b in daily if cal.to_et(b.time).date() < d])
        if not df or len(bars) < 30:
            continue
        for r in replay_day(bars, df, weak):
            r["day"] = d.isoformat()
            rows.append(r)
    return rows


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
        today = cal.to_et(datetime.now(timezone.utc)).date()
        for r in replay_symbol(daily, intra, weak, skip_day=today):  # today's session is not finished
            r["symbol"] = s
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


MAX_TRAIN = 15000            # most recent rows per fit (pure-Python model: keeps a retrain to minutes)


def _period(rows: List[dict]):
    """Test by week while the archive is short, by month once it spans more than a year."""
    days = sorted({r["day"] for r in rows})
    long_ = len(days) > 250
    return (lambda d: d[:7]) if long_ else _week


KINDS = ("logit", "gbm")


def walk_forward(rows: List[dict], min_train: int = MIN_TRAIN, kind: str = "logit") -> dict:
    per = _period(rows)
    ws = sorted({per(r["day"]) for r in rows})
    preds, folds = [], []
    for w in ws:
        train = [r for r in rows if per(r["day"]) < w][-MAX_TRAIN:]
        test = [r for r in rows if per(r["day"]) == w]
        if len(train) < min_train or len(test) < 20:
            continue
        m = ml.model_fit(kind, [_vec(r["x"]) for r in train], [r["y"] for r in train])
        p = [ml.model_predict(m, _vec(r["x"])) for r in test]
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


def _sort_quality(wf: dict, per: str, top: str, bot: str):
    """How well a model sorted the trades it never saw: share of periods its top half beat its bottom half, then the gap
    between the halves. That is what a trader would feel; AUC alone can prefer a model that ranks wins but not money."""
    if not wf.get(per):
        return (0.0, 0.0)
    return (wf[per + "_top_beat"] / wf[per], (wf.get(top) or 0) - (wf.get(bot) or 0))


def build(rows: List[dict], now: datetime) -> dict:
    rows = sorted(rows, key=lambda r: r["t"])
    tests = {k: walk_forward(rows, kind=k) for k in KINDS}
    kind = max(KINDS, key=lambda k: _sort_quality(tests[k], "weeks", "top_half_R", "bottom_half_R"))   # better at sorting money, unseen data
    wf = tests[kind]
    active = bool(wf.get("auc") and wf["auc"] >= AUC_MIN and wf.get("weeks")
                  and wf["weeks_top_beat"] > wf["weeks"] / 2 and wf["top_half_R"] > wf["all_R"])
    recent = rows[-MAX_TRAIN:]
    model = ml.model_fit(kind, [_vec(r["x"]) for r in recent], [r["y"] for r in recent]) if len(rows) >= MIN_TRAIN else None
    compare = {k: {x: v.get(x) for x in ("auc", "top_half_R", "bottom_half_R", "weeks_top_beat", "weeks")} for k, v in tests.items()}
    return dict(updated=now.isoformat(), features=FEATS, n_samples=len(rows),
                n_symbols=len({r["symbol"] for r in rows}), n_days=len({r["day"] for r in rows}),
                first_day=min(r["day"] for r in rows) if rows else None, last_day=max(r["day"] for r in rows) if rows else None,
                walk_forward=wf, active=active, model=model, mode="shadow", kind=kind, compare=compare,
                sources=sorted({r.get("src", "yahoo") for r in rows}),
                rule=f"active only if out-of-sample AUC >= {AUC_MIN} and the top half beats the bottom half in most weeks")


def liquid_symbols(provider, end: date, n: int = 600, http=None) -> List[str]:
    from .core.parallel import pmap
    from .data.universe import full_universe
    syms = list(full_universe())
    rd = pmap(lambda s: provider.daily(s, end - timedelta(days=45), end + timedelta(days=1)).bars, syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r[-20:]) / 20 for s, (ok, r) in rd.items() if ok and r and len(r) > 15}
    return [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 5e6 and s not in INDEXES][:n]


def _meta_path(home):
    return os.path.join(_shard_dir(home), "meta.json")


def update(home: str, provider, now: Optional[datetime] = None, log=print, n_symbols: int = 600, force: bool = False):
    """Weekly: replay the last ~60 days from Yahoo, add them to the archive, retrain and re-test."""
    now = now or datetime.now(timezone.utc)
    doc = read_json(_path(home))
    if doc and not force and (now - datetime.fromisoformat(doc["updated"])).days < RETRAIN_DAYS:
        return doc
    syms = liquid_symbols(provider, now.date(), n_symbols)
    meta = read_json(_meta_path(home)) or {}
    if not meta.get("symbols"):
        os.makedirs(_shard_dir(home), exist_ok=True)
        meta["symbols"] = syms                       # the back-fill keeps one fixed list
        write_json(_meta_path(home), meta)
    new = collect(provider, syms, now.date(), log=log)
    for r in new:
        r["src"] = "yahoo"
    rows = merge(load_rows(home), new)
    save_rows(home, rows)
    return train(home, now, log, rows)


def train(home: str, now: datetime, log=print, rows: Optional[List[dict]] = None) -> dict:
    rows = rows if rows is not None else load_rows(home)
    doc = build(rows, now)
    write_json(_path(home), doc)
    wf = doc["walk_forward"]
    log(f"ml_us: {doc['n_samples']} breakouts over {doc['n_days']} days, walk-forward AUC {wf.get('auc')}, active={doc['active']}")
    return doc


BACKFILL_FROM = date(2016, 1, 4)
CHUNK_DAYS = 91
BATCH = 20                   # symbols per request


REFUSED = ("HTTP 400", "HTTP 404", "HTTP 422")    # Alpaca's answers for a symbol it does not know


def _refused(e: Exception) -> bool:
    """Only a refused symbol is skipped. HTTP 429 (rate limit), 401/403 (keys, plan) and network errors are not about
    one symbol: skipping on them would advance backfilled_to past a period with no rows (Codex, 19.12 on #1)."""
    return any(str(e).startswith(c) for c in REFUSED)


def backfill(home: str, data, now: Optional[datetime] = None, log=print, chunks: int = 1) -> dict:
    """Alpaca (free account, data only): add older quarters to the archive, newest first, back to 2016.
    Each call adds `chunks` quarters for the fixed symbol list and returns how far back the archive now goes."""
    now = now or datetime.now(timezone.utc)
    meta = read_json(_meta_path(home)) or {}
    syms = [s for s in (meta.get("symbols") or []) if s not in INDEXES]
    if not syms or not data.available:
        return dict(done=False, note="no symbols yet" if not syms else "no Alpaca keys")
    rows = load_rows(home)
    added = 0
    skipped: List[str] = []
    for _ in range(chunks):
        to = date.fromisoformat(meta["backfilled_to"]) if meta.get("backfilled_to") else (
            date.fromisoformat(min(r["day"] for r in rows)) if rows else now.date())
        if to <= BACKFILL_FROM:
            meta["complete"] = True
            break
        frm = max(BACKFILL_FROM, to - timedelta(days=CHUNK_DAYS))
        t0 = datetime(frm.year, frm.month, frm.day, tzinfo=timezone.utc)
        t1 = datetime(to.year, to.month, to.day, tzinfo=timezone.utc)
        spy = data.bars(["SPY"], "5Min", t0, t1).get("SPY") or []
        weak = spy_weak_map(spy)
        new = []
        for i in range(0, len(syms), BATCH):
            grp = syms[i:i + BATCH]
            try:
                daily = data.bars(grp, "1Day", t0 - timedelta(days=45), t1)
                intra = data.bars(grp, "5Min", t0, t1)
            except Exception as e:                       # 18.12: one bad symbol (HTTP 400) stopped the whole back-fill
                if not _refused(e):                      # a rate limit or a key problem stops here: the chunk stays to do
                    raise
                daily, intra = {}, {}
                for s1 in grp:                           # one at a time; a symbol Alpaca refuses is skipped and logged
                    try:
                        daily.update(data.bars([s1], "1Day", t0 - timedelta(days=45), t1))
                        intra.update(data.bars([s1], "5Min", t0, t1))
                    except Exception as e1:
                        if not _refused(e1):
                            raise
                        skipped.append(s1)
            for s in grp:
                for r in replay_symbol(daily.get(s) or [], intra.get(s) or [], weak):
                    r.update(symbol=s, src="alpaca")
                    new.append(r)
        rows = merge(rows, new)
        added += len(new)
        meta["backfilled_to"] = frm.isoformat()
        save_rows(home, rows)
        write_json(_meta_path(home), meta)
        log(f"ml_us: back-fill {frm}..{to}: {len(new)} breakouts (archive {len(rows)})")
    trained = (read_json(_path(home)) or {}).get("n_samples") or 0
    if added and len(rows) >= max(MIN_TRAIN, int(trained * 1.5)):  # retrain when the archive grew by half
        train(home, now, log, rows)
    if skipped:
        log(f"ml_us: back-fill skipped {len(set(skipped))} symbols Alpaca refused: {sorted(set(skipped))[:10]}")
    return dict(done=bool(meta.get("complete")), backfilled_to=meta.get("backfilled_to"), rows=len(rows), added=added,
                skipped=sorted(set(skipped)))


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
             log_dollar_vol=df["log_dollar_vol"], nth_today=float(setup.get("nth_today") or 0.0))   # was always 0: train/serve skew
    wf = doc.get("walk_forward") or {}
    return dict(prob=round(ml.model_predict(doc["model"], _vec(x)), 3), kind=doc.get("kind", "logit"), n_samples=doc.get("n_samples"), auc=wf.get("auc"),
                active=bool(doc.get("active")))
