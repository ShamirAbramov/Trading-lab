"""Live signal track record + market breadth.

Every opportunity the scanner publishes is recorded once and then followed on real bars:
  entry  = modeled bar open; day/radar require an exact completed regular-session bar strictly after publication
  outcome = stop or target touched first (stop wins a tie inside one bar), or the horizon ends
  swing horizon: 20 trading days, returns at +1/+5/+20 days;  day horizon: the signal's session.
Prices are observed bars but entries/exits are modeled, NOT confirmed executions. Legacy closed records are preserved; publication_audit separates them from new causal-model records.
"""
from __future__ import annotations

import os
import statistics
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from .core import calendar as cal
from .core.io import read_json, write_json, locked
from .tracking_causal import causal_path, publication_audit

HORIZON = {"swing": 20, "day": None, "surge": 10, "radar": None}          # day: until the end of the signal's session
CHECKPOINTS = {"swing": (1, 5, 20), "day": (6, 12), "surge": (1, 3, 10), "radar": (3, 6, 12)}   # bars after entry (day: 5-minute bars = 30/60 min)
KEEP = 1500


def _path(home, mode):
    return os.path.join(home, "signals", f"track_{mode}.json")


def load(home: str, mode: str) -> List[dict]:
    return (read_json(_path(home, mode), {}) or {}).get("signals", [])


def record(home, mode, opportunities, now) -> int:
    with locked(_path(home, mode)):
        return _record(home, mode, opportunities, now)


def _record(home: str, mode: str, opportunities: List[dict], now: datetime) -> int:
    """Add opportunities not seen before (same symbol + strategy + signal bar). Returns how many were new."""
    recs = load(home, mode)
    seen = {(r["symbol"], r["strategy"], r["signal_time"]) for r in recs}
    new = 0
    for o in opportunities:
        k = (o["symbol"], o["strategy"], o["signal_time"])
        if k in seen or o.get("synthetic"):
            continue
        recs.append(dict(symbol=o["symbol"], strategy=o["strategy"], strategy_he=o.get("strategy_he"),
                         signal_time=o["signal_time"], seen=now.isoformat(), ref_price=o.get("ref_price"),
                         stop=o.get("stop"), target=o.get("target"), proven=bool(o.get("proven")),
                         grade=o.get("evidence_grade"), score=o.get("score"), status="waiting",
                         ctx=_ctx_tags(o), **({"risk_ils": o["risk_ils"], "shares": o.get("shares")}
                                              if o.get("risk_ils") else {})))
        seen.add(k)
        new += 1
    _save(home, mode, recs, now)
    return new


def _ctx_tags(o: dict) -> List[str]:
    """Compact, stable labels of the live context at signal time — so we can measure what helps."""
    t = []
    if (o.get("agree_n") or 1) >= 2:
        t.append("agree2+")
    if o.get("ai_prob") is not None:
        t.append("ai_hi" if o["ai_prob"] >= 0.5 else "ai_lo")
    if o.get("live_catalyst"):
        t.append("catalyst")
    if o.get("earnings_calendar_watch"):
        t.append("earnings_calendar_watch")
    if o.get("earnings_in") is not None and o["earnings_in"] <= 3:
        t.append("earnings_soon")
    n = o.get("news_24h") or {}
    if n.get("n"):
        t.append("news_pos" if n.get("sentiment", 0) >= 0.3 else "news_neg" if n.get("sentiment", 0) <= -0.3 else "news")
    if o.get("small_cap"):
        t.append("small_cap")
    t += [f"f:{x}" for x in ((o.get("forecast") or {}).get("tags") or [])]   # analysts / earnings record
    return t


def _save(home, mode, recs, now):
    write_json(_path(home, mode), dict(mode=mode, updated=now.isoformat(), signals=recs[-KEEP:]), indent=None)


def _pct(a, b):
    return round(100 * (b / a - 1), 2)


def _unresolved_intraday(rec, status, outcome, issue):
    # Only unfinished rows are recomputed. Never retain ghost entries from earlier replay.
    r = dict(rec, status=status, outcome=outcome, entry_basis="unresolved", publication_issue=issue)
    for k in ("entry", "entry_time", "exit", "exit_time", "exit_bar", "ret_final", "ret_now",
              "ret_3", "ret_6", "ret_12", "mfe_pct", "mae_pct", "last"):
        r.pop(k, None)
    return r


def follow(rec: dict, bars, mode: str, now=None) -> dict:
    """Recompute one record from the bars of its symbol (bars: objects with time/open/high/low/close)."""
    intraday = mode in ("day", "radar")
    if intraday:
        # The causal helper validates both timestamps before any modeled execution.
        try:
            st = datetime.fromisoformat(rec["signal_time"])
        except (KeyError, TypeError, ValueError):
            return _unresolved_intraday(rec, "waiting", None, "missing_signal_time")
    else:
        st = datetime.fromisoformat(rec["signal_time"])
    issue = None
    if intraday:
        after, issue = causal_path(rec, bars, now=now)
        if not after:
            # No eligible bar yet, or data/clock unavailable. Never reuse a retrospective entry.
            return _unresolved_intraday(rec, "waiting", None, issue)
    else:
        after = [b for b in bars if b.time > st]
    if not after:
        return rec
    entry = after[0].open
    stop, target = rec.get("stop"), rec.get("target")
    if intraday and (stop is None or target is None or not stop < entry < target):
        return _unresolved_intraday(rec, "expired", "levels_crossed_before_entry", "inadmissible_entry")
    r = dict(rec, entry=round(entry, 4), entry_time=after[0].time.isoformat(), status="open", outcome=None)
    if intraday:
        r.update(entry_basis="post_seen_5m_open_v2", publication_issue=None)
        # Remove stale historical outcome fields from unfinished legacy records.
        for k in ("exit", "exit_time", "exit_bar", "ret_final", "ret_now", "ret_3", "ret_6", "ret_12"):
            r.pop(k, None)
    horizon = HORIZON[mode] or len(after)
    path = after[:horizon]
    mfe = mae = 0.0
    for i, b in enumerate(path):
        mfe, mae = max(mfe, _pct(entry, b.high)), min(mae, _pct(entry, b.low))
        # a bar that OPENS beyond a level fills at the open (gap through the stop = worse than the stop)
        if stop and b.low <= stop:
            r.update(outcome="stop", exit=round(min(stop, b.open), 4), exit_bar=i + 1,
                     exit_time=(b.time + timedelta(minutes=5)).isoformat())
            break
        if target and b.high >= target:
            r.update(outcome="target", exit=round(max(target, b.open), 4), exit_bar=i + 1,
                     exit_time=(b.time + timedelta(minutes=5)).isoformat())
            break
    for n in CHECKPOINTS[mode]:
        if len(after) >= n:
            r[f"ret_{n}"] = _pct(entry, after[n - 1].close)
    r.update(mfe_pct=mfe, mae_pct=mae, last=round(path[-1].close, 4) if path else None)
    done_by_time = (mode not in ("day", "radar") and len(after) >= horizon) or \
                   (mode in ("day", "radar") and path and cal.to_et(path[-1].time) >= cal.session(cal.to_et(st).date())[1] - timedelta(minutes=5)
                    if cal.session(cal.to_et(st).date()) else False)
    c = cost_pct(mode, entry)                    # results are NET of estimated commission + spread + slippage
    r["cost_pct"] = c
    if r["outcome"]:
        r["status"], r["ret_final"] = "closed", round(_pct(entry, r["exit"]) - c, 2)
    elif intraday and issue:
        r.update(status="open", outcome=None, publication_issue=issue)
    elif done_by_time:
        r.update(status="closed", outcome="time", exit=path[-1].close, ret_final=round(_pct(entry, path[-1].close) - c, 2))
        if intraday:
            r["exit_time"] = (path[-1].time + timedelta(minutes=5)).isoformat()
    else:
        r["ret_now"] = round(_pct(entry, path[-1].close) - c, 2)
    return r


def cost_pct(mode: str, price: float) -> float:
    """Round-trip trading cost estimate in % of the price (commission $1/order on a ~₪5,000 position,
    spread and slippage). Cheap and thin stocks cost much more to trade."""
    base = {"swing": 0.15, "day": 0.20, "surge": 1.0, "radar": 0.25}.get(mode, 0.2)
    if price and price < 1:
        base += 1.0
    elif price and price < 5:
        base += 0.4
    return round(base, 2)


def _expire(rec: dict, mode: str, now: datetime) -> dict:
    """A record that can no longer be resolved (day signal on the session's last bar, symbol left the
    scanned universe, data never arrived) is marked 'expired' instead of staying open forever.
    Expired records never count toward win rates."""
    if rec.get("status") not in ("waiting", "open"):
        return rec
    try:
        st = datetime.fromisoformat(rec["signal_time"])
    except (KeyError, ValueError):
        return rec
    if mode in ("day", "radar"):
        sess = cal.session(cal.to_et(st).date())
        limit = (sess[1] if sess else st) + timedelta(hours=20)
    else:
        limit = st + timedelta(days=45)                 # 20 trading days + slack
    if now > limit:
        return dict(rec, status="expired", outcome=rec.get("outcome") or ("no_entry" if rec.get("status") == "waiting"
                                                                         else "no_data"))
    return rec


def update(home, mode, series, now) -> dict:
    with locked(_path(home, mode)):
        return _update(home, mode, series, now)


def _update(home: str, mode: str, series: Dict[str, object], now: datetime) -> dict:
    """Move every unfinished record forward with the bars just fetched."""
    recs = load(home, mode)
    for i, r in enumerate(recs):
        if r.get("status") == "closed":
            continue
        s = series.get(r["symbol"])
        if s is not None and getattr(s, "bars", None):
            try:
                recs[i] = follow(r, s.bars, mode, now=now)
            except Exception:
                pass
        recs[i] = _expire(recs[i], mode, now)
    _save(home, mode, recs, now)
    return summary(recs)


def summary(recs: List[dict]) -> dict:
    """Per-strategy live results (closed signals only count toward win rate)."""
    by: Dict[str, dict] = {}
    for r in recs:
        g = by.setdefault(r["strategy"], dict(strategy=r["strategy"], strategy_he=r.get("strategy_he"),
                                              signals=0, open=0, closed=0, wins=0, targets=0, stops=0, rets=[]))
        g["signals"] += 1
        if r.get("status") == "open":
            g["open"] += 1
        if r.get("status") == "closed":
            g["closed"] += 1
            g["rets"].append(r["ret_final"])
            g["wins"] += r["ret_final"] > 0
            g["targets"] += r.get("outcome") == "target"
            g["stops"] += r.get("outcome") == "stop"
    out = []
    for g in by.values():
        rets = g.pop("rets")
        g["win_rate_pct"] = round(100 * g["wins"] / g["closed"], 1) if g["closed"] else None
        g["avg_ret_pct"] = round(statistics.mean(rets), 2) if rets else None
        out.append(g)
    out.sort(key=lambda g: (-(g["closed"]), g["strategy"]))
    tags: Dict[str, list] = {}
    for r in recs:
        if r.get("status") == "closed":
            for t in r.get("ctx") or ["none"]:
                tags.setdefault(t, []).append(r["ret_final"])
    by_tag = {t: dict(closed=len(v), avg_ret_pct=round(statistics.mean(v), 2),
                      win_rate_pct=round(100 * sum(1 for x in v if x > 0) / len(v), 1)) for t, v in tags.items()}
    return dict(strategies=out, total=len(recs), closed=sum(g["closed"] for g in out), by_tag=by_tag,
                publication_audit=publication_audit(recs))


# ---------------------------------------------------------------- market breadth
def breadth(daily: Dict[str, object], sector_of, min_symbols: int = 200) -> Optional[dict]:
    """How broad the market move is: % above 50/200-day averages, advancers, 52-week highs/lows, sectors."""
    rows = []
    for sym, s in daily.items():
        b = getattr(s, "bars", None) or []
        if len(b) < 60:
            continue
        c = [x.close for x in b]
        rows.append(dict(sym=sym, sec=sector_of(sym), d1=_pct(c[-2], c[-1]), m1=_pct(c[-22], c[-1]),
                         a50=c[-1] > statistics.fmean(c[-50:]),
                         a200=c[-1] > statistics.fmean(c[-200:]) if len(c) >= 200 else None,
                         hi=c[-1] >= max(x.high for x in b[-252:]) * 0.999,
                         lo=c[-1] <= min(x.low for x in b[-252:]) * 1.001))
    if len(rows) < min_symbols:
        return None
    n = len(rows)
    a200 = [r for r in rows if r["a200"] is not None]
    secs: Dict[str, List[dict]] = {}
    for r in rows:
        if r["sec"] not in ("other", "index"):
            secs.setdefault(r["sec"], []).append(r)
    sectors = sorted(({"sector": k, "n": len(v), "d1": round(statistics.median(x["d1"] for x in v), 2),
                       "m1": round(statistics.median(x["m1"] for x in v), 2),
                       "above50_pct": round(100 * sum(x["a50"] for x in v) / len(v))} for k, v in secs.items() if len(v) >= 5),
                     key=lambda x: -x["m1"])
    leaders = sorted(rows, key=lambda r: -r["d1"])
    return dict(n=n, above50_pct=round(100 * sum(r["a50"] for r in rows) / n),
                above200_pct=round(100 * sum(r["a200"] for r in a200) / len(a200)) if a200 else None,
                advancers=sum(r["d1"] > 0 for r in rows), decliners=sum(r["d1"] < 0 for r in rows),
                new_highs=sum(r["hi"] for r in rows), new_lows=sum(r["lo"] for r in rows),
                sectors=sectors, top=[(r["sym"], r["d1"]) for r in leaders[:5]],
                bottom=[(r["sym"], r["d1"]) for r in leaders[-5:][::-1]])
