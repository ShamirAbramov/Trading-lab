"""Stage 2: the brain next to the running desk, RECORD ONLY.

- similar_for()  the closest past cases of the same strategy (winners and losers), as known at the signal time,
                 for the desk's track-record analyst. Point-in-time is checked before anything leaves this module.
- quality_for()  the data-quality verdict on the signal's own bars up to the signal time (recorded with the review;
                 nothing is blocked yet: blocking is a decision-manager rule, stage 3).
- after_run()    after each desk run: copy new records into the journal, and refresh the evaluation every
                 EVAL_EVERY_MIN minutes.
Every function swallows its own errors and returns None: the desk must never fail because of the brain.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from ..core.io import read_json
from . import debrief, decision, enabled, evaluate, ingest, lab, levels, memory, quality

EVAL_EVERY_MIN = 20
BUDGET_SEC = 30.0   # item 38: the brain's share of one desk run; heavy weekly steps are skipped past it
K = 8


def strategy_of(c: dict) -> str:
    return "tase_gap" if c.get("market") == "tase" else "radar_" + (c.get("grade") or "b").lower()


def query_features(c: dict) -> dict:
    st = c.get("setup") or {}
    if c.get("market") == "tase":
        f = dict(open_vs_implied_pct=st.get("open_vs_implied_pct"), short=c.get("side") == "short")
    else:
        p, s, t = st.get("price"), st.get("stop"), st.get("target")
        f = dict(score=st.get("score"))
        if p and s and p != s:
            f["risk_pct"] = round(100 * (p - s) / p, 4)
            if t:
                f["reward_risk"] = round((t - p) / (p - s), 3)
    return {k: (1.0 if v is True else 0.0 if v is False else v) for k, v in f.items() if v is not None}


def similar_for(home: str, c: dict, k: int = K) -> Optional[dict]:
    if not enabled() or not c.get("signal_time"):
        return None
    try:
        s = memory.similar(home, query_features(c), as_of=c["signal_time"], k=k, market=c.get("market"),
                           strategy=strategy_of(c))
        memory.assert_point_in_time([dict(key=r["key"], t_event=r["day"] + "T00:00:00+00:00") for r in s["cases"]],
                                    c["signal_time"])
        if not s["cases"]:
            return dict(n=0, note="no similar past case with a known result yet")
        short = lambda rows: [dict(day=r["day"], symbol=r["symbol"], result_pct=r["ret_pct"]) for r in rows[:4]]
        return dict(n=s["summary"]["n"], wins=s["summary"]["wins"], avg_pct=s["summary"]["avg_ret_pct"],
                    winners=short(s["winners"]), losers=short(s["losers"]), note=s["note"] or None,
                    unit="% per trade after cost; only cases whose result was known before this signal")
    except Exception:
        return None


def quality_for(provider, c: dict) -> Optional[dict]:
    if not enabled() or provider is None or not c.get("signal_time"):
        return None
    try:
        sym = c["symbol"] + (".TA" if c.get("market") == "tase" else "")
        t = datetime.fromisoformat(c["signal_time"].replace("Z", "+00:00"))
        bars = [b for b in provider.intraday(sym, "5m", 2).bars                 # closed bars before the signal only
                if b.time.date() == t.date() and b.time + timedelta(minutes=5) <= t]
        if len(bars) < 2:
            return dict(verdict="too_early", issues=[], bars=len(bars))
        q = quality.check_bars(bars, now=t, interval_min=5, max_age_min=20)
        return dict(verdict=q["verdict"], issues=[dict(kind=i["kind"], he=i["he"]) for i in q["issues"][:3]], bars=q["n"])
    except Exception as e:
        return dict(verdict="unknown", issues=[dict(kind="error", he=f"בדיקה נכשלה: {type(e).__name__}")])


def setup_numbers(c: dict) -> dict:
    st = dict(c.get("setup") or {})
    st["strategy_key"] = strategy_of(c)
    return st


def decide_for(home: str, rv: dict, c: dict, now: Optional[datetime] = None) -> Optional[dict]:
    """The decision manager's structured view of one reviewed signal (record only)."""
    if not enabled():
        return None
    try:
        # Pre-merge check R3: the agents' records are recomputed from the journal AS OF THE SIGNAL TIME. The saved
        # brain.json is the newest evaluation and may include results known after this signal, so it is never used here.
        as_of = c.get("signal_time") or rv.get("reviewed_at")
        ev = evaluate.agents_at(home, as_of) if as_of else {}
        sim = None
        if c.get("signal_time"):
            s = memory.similar(home, query_features(c), as_of=c["signal_time"], k=40, market=c.get("market"),
                               strategy=strategy_of(c))
            rets = [r["ret_pct"] for r in s["cases"]]
            sim = dict(n=len(rets), avg_pct=s["summary"].get("avg_ret_pct"), ci=decision.ci_for(rets))
        d = decision.decide(dict(rv, strategy=strategy_of(c)), setup_numbers(c), ev, sim, rv.get("data_quality"), now)
        d["evaluated_as_of"] = as_of
        try:                                            # item 13: which memory, weights, prompts and models decided
            from . import versions
            d["versions"] = versions.stamp(home, d.get("weights") or {}, as_of, ev.get("with_result") or 0)
        except Exception as e:
            d["versions"] = dict(error=type(e).__name__)
        return d
    except Exception as e:
        return dict(action="none", error=f"{type(e).__name__}: {str(e)[:120]}")


def after_run(home: str, now: Optional[datetime] = None, log=print) -> Optional[dict]:
    if not enabled():
        return None
    now = now or datetime.now(timezone.utc)
    t_start = time.time()
    try:
        added = ingest.run(home, log=log)
        if time.time() - t_start > BUDGET_SEC:          # never let the brain hold the desk's background job
            log("brain: time budget used by ingest, evaluation left for the next run")
            return added
        doc = read_json(os.path.join(home, "brain.json")) or {}
        last = doc.get("evaluated_at")
        if any(v > 0 for v in added.values()) or not last or \
                datetime.fromisoformat(last) < now - timedelta(minutes=EVAL_EVERY_MIN):
            debrief.run(home)
            ev = evaluate.run(home, save=False)
            ev["debrief"] = debrief.summary(home)
            levels.update(home, now)
            from .debrief import LESSONS
            lab.add_hypotheses(home, [dict(key="lesson:" + k, text_he=LESSONS[k], source="debrief", count=n)
                                      for k, n in (ev["debrief"].get("lesson_counts") or {}).items()], now)
            last_lab = doc.get("lab_run_at")
            if not last_lab or datetime.fromisoformat(last_lab) < now - timedelta(days=7):   # weekly: every run is a trial
                ev["lab_last_run"] = lab.run_builtin(home, now)
                if time.time() - t_start < BUDGET_SEC:   # item 15, weekly: does each agent help? (record only)
                    try:
                        ev["ablation"] = evaluate.ablation(memory.cases(home))
                    except Exception as e:
                        log(f"brain: ablation failed: {type(e).__name__}")
                else:
                    ev["ablation_skipped"] = "time budget"
                try:                                     # item 33: missing bars / volume in the 1-minute archive
                    from . import coverage
                    from ..core.io import write_json as _w
                    _w(os.path.join(home, "research", "coverage.json"), coverage.archive_report(home))
                except Exception as e:
                    log(f"brain: coverage failed: {type(e).__name__}")
                ev["lab_run_at"] = now.isoformat(timespec="seconds")
            else:
                ev["lab_run_at"], ev["lab_last_run"] = last_lab, doc.get("lab_last_run")
                ev["ablation"] = doc.get("ablation")
            try:                                         # section 14: daily report every refresh, weekly with the lab
                from . import report
                report.write(home, "day", now)
                if ev.get("lab_run_at") == now.isoformat(timespec="seconds") or \
                        not os.path.exists(os.path.join(home, "reports", "ai-week-latest.json")):
                    report.write(home, "week", now)
            except Exception as e:
                log(f"brain: report failed: {type(e).__name__}")
            ev["hypotheses"] = lab.sync_hypotheses(home, now)
            ev["lab"] = lab.summary(home)
            ev["evaluated_at"] = now.isoformat(timespec="seconds")
            from ..core.io import write_json
            write_json(os.path.join(home, "brain.json"), ev)
        return added
    except Exception as e:
        log(f"brain: {type(e).__name__}: {str(e)[:160]}")
        return None
