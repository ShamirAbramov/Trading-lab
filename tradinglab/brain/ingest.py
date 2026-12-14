"""Copy what the running system already writes into the long-term journal (memory.py). Read-only on the sources.

Sources (all under the lab home):
- agents.json      AI desk reviews -> kind "review" (every analyst's stance, the judge, the ML voice, the buyer)
- tase.json        Tel Aviv robot: live entries -> "trade", evening results / live exits -> "outcome"
- signals/track_radar.json  New York breakout signals (tracking) -> "signal" + "outcome" when closed
- opening.json     New York opening-momentum book -> "trade" + "outcome", skipped setups -> "reject"

Idempotent (ids), safe to run every few minutes. A source that is missing or broken is skipped, never fatal.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from ..core.io import read_json
from . import VERSION, memory

STANCE_OF_VERDICT = {"approve": "bull", "reject": "bear"}


def radar_key(symbol: str, strategy: str, signal_time: str) -> str:
    """Stable identity of a New York radar signal (R4 / item 14): symbol + strategy + its own signal time, never its
    position in a list. A review of that signal gets the same key, so its outcome cannot attach to another signal."""
    return f"us-{symbol}-{strategy}-{memory._iso(signal_time)}"


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def _pct(a, b) -> Optional[float]:
    a, b = _f(a), _f(b)
    if a is None or not b:
        return None
    return round(100 * (a / b - 1), 4)


# ------------------------------------------------------------------ AI desk reviews
def from_agents(home: str) -> List[dict]:
    doc = read_json(os.path.join(home, "agents.json")) or {}
    out = []
    for key, r in (doc.get("reviews") or {}).items():
        at = r.get("reviewed_at") or r.get("signal_time")
        if not at:
            continue
        ags = {}
        for name, rep in (r.get("reports") or {}).items():
            ags[name] = dict(stance=rep.get("stance"), confidence=rep.get("confidence"), reason_he=rep.get("reason_he"),
                             model=(r.get("models") or [None])[0], latency_ms=rep.get("latency_ms"))
        ags["judge"] = dict(stance=STANCE_OF_VERDICT.get(r.get("verdict"), "neutral"), confidence=r.get("confidence"),
                            reason_he=r.get("reason_he"), model=(r.get("models") or [None, None])[-1])
        if (r.get("ml") or {}).get("prob") is not None:
            p = r["ml"]["prob"]
            ags["ml"] = dict(stance="bull" if p >= 0.5 else "bear", confidence=round(100 * abs(p - 0.5) * 2),
                             prob=p, active=r["ml"].get("active"))
        if r.get("meta_prob") is not None:
            ags["meta"] = dict(stance="bull" if r["meta_prob"] >= 0.5 else "bear", prob=r["meta_prob"])
        buy = r.get("buy") or {}
        ctx = {}
        if r.get("regime"):
            ctx["regime"] = (r["regime"] or {}).get("name")
        if r.get("data_quality"):
            ctx["data_quality"] = (r["data_quality"] or {}).get("verdict")
        if r.get("news_flags"):
            ctx["news_flags"] = len(r["news_flags"])
        mg = r.get("manager") or {}
        try:                                            # the desk decides after the robot entered: how much later
            from datetime import datetime as _dt
            lag = (_dt.fromisoformat(at) - _dt.fromisoformat(r.get("signal_time") or at)).total_seconds() / 60
            ctx["review_lag_min"] = round(lag, 1)
        except (TypeError, ValueError):
            pass
        if r.get("market") == "us" and r.get("signal_time"):
            key = radar_key(r.get("symbol"), "radar_" + (r.get("grade") or "b").lower(), r["signal_time"])
        out.append(dict(kind="review", key=key, t_event=r.get("signal_time") or at, t_known=at, market=r.get("market"),
                        symbol=r.get("symbol"), side=r.get("side"), strategy="tase_gap" if r.get("market") == "tase"
                        else ("radar_" + (r.get("grade") or "b").lower()), agents=ags, context=ctx,
                        decision=dict(action=r.get("verdict"), size_ils=buy.get("size_ils"),
                                      buy=buy.get("decision"), reason_he=r.get("reason_he"),
                                      manager_action=mg.get("action"), quality_score=mg.get("quality_score"),
                                      expired=bool(mg.get("expired"))),
                        versions=dict(dict(brain=VERSION, models=r.get("models"),
                                           desk=r.get("desk_version") or "agents-2026-12-14"),
                                      **((mg.get("versions") or {}) if isinstance(mg.get("versions"), dict) else {}))))
    return out


# ------------------------------------------------------------------ Tel Aviv robot
def _tase_close_utc(day: str) -> str:
    return f"{day}T15:30:00+00:00"           # Tel Aviv continuous trading ends ~17:25 Israel time


def from_tase(home: str) -> List[dict]:
    days = (read_json(os.path.join(home, "tase.json")) or {}).get("days") or {}
    out = []
    for day, dd in sorted(days.items()):
        live = dd.get("live") or {}
        for sym, t in live.items():
            if not t.get("opened"):
                continue
            key = f"tase-{day}-{sym}"
            side = "long" if t.get("side") == "קנייה" else "short"
            feats = dict(gap_diff_pct=_f(t.get("gap_diff")), stop_pct=_f(t.get("stop_pct")),
                         open_vs_implied_pct=_pct(t.get("open"), t.get("implied")), short=side == "short")
            out.append(dict(kind="trade", key=key, t_event=t["opened"], market="tase", symbol=sym, side=side,
                            strategy="tase_gap", features={k: v for k, v in feats.items() if v is not None},
                            decision=dict(action="enter", size_ils=t.get("size_ils"), desk_mult=t.get("desk_mult")),
                            versions=dict(brain=VERSION, strategy="tase-2026-12-14")))
            if t.get("exited_at") and t.get("ret_pct") is not None:
                res = dict(ret_pct=t["ret_pct"], pnl_ils=t.get("pnl_ils"), exit_reason=t.get("exit_reason"), net_of_cost=True)
                if t.get("ret_at_review") is not None:       # the part of the trade after the AI desk's decision
                    res["ret_from_review"] = round(t["ret_pct"] - t["ret_at_review"], 4)
                out.append(dict(kind="outcome", key=key, t_event=t["opened"], t_known=t["exited_at"], market="tase",
                                symbol=sym, result=res))
        for t in dd.get("trades") or []:              # evening scoring (covers trades held to the close)
            sym = t.get("symbol")
            key = f"tase-{day}-{sym}"
            lv = live.get(sym) or {}
            if lv.get("exited_at"):
                continue                               # the live exit record above is the earlier, exact one
            if t.get("ret_pct") is None:
                continue
            opened = lv.get("opened") or f"{day}T07:00:00+00:00"
            res = dict(ret_pct=t["ret_pct"], pnl_ils=t.get("pnl_ils"), exit_reason=t.get("exit_reason") or "close",
                       net_of_cost=True)
            if lv.get("ret_at_review") is not None:
                res["ret_from_review"] = round(t["ret_pct"] - lv["ret_at_review"], 4)
            out.append(dict(kind="outcome", key=key, t_event=opened, t_known=_tase_close_utc(day), market="tase",
                            symbol=sym, result=res))
    return out


# ------------------------------------------------------------------ New York breakout radar (tracking only)
def from_radar(home: str) -> List[dict]:
    sigs = (read_json(os.path.join(home, "signals", "track_radar.json")) or {}).get("signals") or []
    out = []
    for s in sigs:
        st = s.get("signal_time")
        if not st or not s.get("symbol"):
            continue
        key = radar_key(s["symbol"], s.get("strategy"), st)
        ref, stop, tgt = _f(s.get("ref_price")), _f(s.get("stop")), _f(s.get("target"))
        feats = dict(score=_f(s.get("score")))
        if ref and stop:
            feats["risk_pct"] = round(100 * (ref - stop) / ref, 4)
            if tgt:
                feats["reward_risk"] = round((tgt - ref) / (ref - stop), 3) if ref != stop else None
        out.append(dict(kind="signal", key=key, t_event=st, market="us", symbol=s["symbol"], side="long",
                        strategy=s.get("strategy"), features={k: v for k, v in feats.items() if v is not None},
                        decision=dict(action="track", proven=bool(s.get("proven"))),
                        versions=dict(brain=VERSION, strategy=s.get("strategy"))))
        if s.get("status") == "closed" and s.get("ret_final") is not None:
            known = s.get("exit_time") or f"{st[:10]}T21:00:00+00:00"
            if known < st:
                known = st
            out.append(dict(kind="outcome", key=key, t_event=st, t_known=known, market="us", symbol=s["symbol"],
                            result=dict(ret_pct=s["ret_final"], exit_reason=s.get("outcome"),
                                        cost_pct=s.get("cost_pct"), mfe_pct=_f(s.get("mfe_pct")),
                                        mae_pct=_f(s.get("mae_pct")), net_of_cost=True)))
    return out


# ------------------------------------------------------------------ New York opening momentum (paper book)
def from_opening(home: str) -> List[dict]:
    days = (read_json(os.path.join(home, "opening.json")) or {}).get("days") or {}
    out = []
    for day, dd in sorted(days.items()):
        for sym, t in (dd.get("trades") or {}).items():
            at = t.get("fill_at") or t.get("at")
            if not at:
                continue
            key = f"open-{day}-{sym}"
            e, stop = _f(t.get("entry")), _f(t.get("stop"))
            lvl = _f(t.get("signal_level"))
            feats = dict(gap_pct=_f(t.get("gap_pct")), rvol=_f(t.get("rvol")),
                         risk_pct=round(100 * (e - stop) / e, 4) if e and stop else None,
                         fill_slip_pct=round(100 * (e / lvl - 1), 4) if e and lvl else None)
            out.append(dict(kind="trade", key=key, t_event=at, market="us", symbol=sym, side="long",
                            strategy="opening_" + str(t.get("setup")), features={k: v for k, v in feats.items() if v is not None},
                            decision=dict(action="enter", size_ils=t.get("size_ils"), signal_at=t.get("signal_at"),
                                          detected_at=t.get("detected_at")),
                            versions=dict(brain=VERSION, strategy="opening-2026-12-14")))
            if t.get("exit_at") and t.get("ret_pct") is not None:
                out.append(dict(kind="outcome", key=key, t_event=at, t_known=max(t["exit_at"], at), market="us",
                                symbol=sym, result=dict(ret_pct=t["ret_pct"], pnl_ils=t.get("pnl_ils"),
                                                        exit_reason=t.get("exit_reason"), net_of_cost=True)))
        for i, lg in enumerate(dd.get("log") or []):
            if not lg.get("skipped") or not lg.get("detected_at"):
                continue
            key = f"open-{day}-{lg.get('symbol')}-{lg.get('setup')}-skip-{lg.get('signal_at')}"
            out.append(dict(kind="reject", key=key, t_event=lg["detected_at"], market="us", symbol=lg.get("symbol"),
                            side="long", strategy="opening_" + str(lg.get("setup")),
                            decision=dict(action="skip", why=str(lg.get("skipped"))),
                            versions=dict(brain=VERSION, strategy="opening-2026-12-14")))
    return out


SOURCES = (("agents", from_agents), ("tase", from_tase), ("radar", from_radar), ("opening", from_opening))


def run(home: str, log=print) -> Dict[str, int]:
    """Ingest every source; returns {source: records added}."""
    added = {}
    for name, fn in SOURCES:
        try:
            added[name] = memory.append(home, fn(home))
        except Exception as e:                     # one broken source must not stop the others
            log(f"brain.ingest {name} failed: {type(e).__name__}: {str(e)[:160]}")
            added[name] = -1
    return added
