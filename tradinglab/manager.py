"""The manager: the system's self-management layer. Once a day it grades every engine on its LIVE results and decides
how much risk each one gets tomorrow — more for what works in real time, less (or a pause) for what doesn't.

Method (Bayesian shrinkage, no black box):
  posterior = (n x live_mean + N0 x expected) / (n + N0), expected = the engine's backtest result, N0 = 30 trades.
  multiplier = posterior / expected, clamped to [0.5, 1.5] (needs >= 10 live trades, else 1.0).
  PAUSE when >= 30 live trades and the live mean is significantly negative (t < -2): no new trades until it recovers.
Engines read their multiplier: robot risk per trade = RISK_ILS x multiplier; Tel Aviv position = 10,000 x multiplier.
Every decision is written with its reason in Hebrew (lab/manager.json -> app card + daily summary).
"""
from __future__ import annotations

import os
from math import sqrt
from statistics import mean, pstdev
from typing import Dict, List

from .core.io import read_json, write_json

N0 = 30
MIN_N = 10
EXPECTED = {"robot": 0.25, "tase": 0.13}         # robot: R per trade; Tel Aviv: % per trade (14.12: the tuned rule out of
                                                 # sample 2023-2026 at 0.2% cost; it was 0.31 for the old rule)
TASE_SINCE = "2026-12-14"   # Tel Aviv is graded only on trades under the current rule (exit at the New York price)
DRIFT_N = 20                # live trades before a drift warning can fire
LABEL = {"robot": "🤖 רובוט הפריצות", "tase": "🇮🇱 תל אביב"}


def _path(home):
    return os.path.join(home, "manager.json")


def grade(name: str, xs: List[float]) -> dict:
    exp = EXPECTED[name]
    n = len(xs)
    m = mean(xs) if xs else None
    post = (n * m + N0 * exp) / (n + N0) if xs else exp
    mult = max(0.5, min(1.5, post / exp)) if n >= MIN_N else 1.0
    t = (m / (pstdev(xs) / sqrt(n))) if n >= 2 and pstdev(xs) > 0 else 0.0
    paused = n >= 30 and t < -2
    sd = pstdev(xs) if n >= 2 else 0.0
    drift = n >= DRIFT_N and sd > 0 and (m - exp) / (sd / sqrt(n)) < -2      # clearly below what the test promised
    unit = "R" if name == "robot" else "%"
    if paused:
        why = f"מושהה: {n} עסקאות חיות בממוצע {m:+.2f}{unit} — הפסד מובהק. חוזר כשהתוצאות ישתפרו."
    elif n < MIN_N:
        why = f"אוסף נתונים ({n}/{MIN_N} עסקאות חיות) — גודל רגיל."
    elif mult > 1.05:
        why = f"עובד בזמן אמת ({m:+.2f}{unit} מול {exp:+.2f}{unit} בבדיקה) — מגדיל ל-×{mult:.2f}."
    elif mult < 0.95:
        why = f"חלש מהבדיקה ({m:+.2f}{unit} מול {exp:+.2f}{unit}) — מקטין ל-×{mult:.2f}."
    else:
        why = f"בדיוק לפי הבדיקה ({m:+.2f}{unit}) — גודל רגיל."
    if drift and not paused:
        why += f" ⚠️ סוטה מהבדיקה: {m:+.2f}{unit} בזמן אמת מול {exp:+.2f}{unit} בבדיקה, על {n} עסקאות. אולי היתרון נחלש."
    return dict(label=LABEL[name], n=n, drift=bool(drift), live_mean=None if m is None else round(m, 3), expected=exp,
                posterior=round(post, 3), multiplier=round(0 if paused else mult, 2), paused=paused, reason=why)


def decide(home: str, now) -> dict:
    rb = read_json(os.path.join(home, "robot.json")) or {}
    ta = read_json(os.path.join(home, "tase.json")) or {}
    robot_r = [t["R"] for t in rb.get("trades", []) if t.get("R") is not None]
    tase_r = [t["ret_pct"] for k, d in (ta.get("days") or {}).items() if k >= TASE_SINCE for t in d.get("trades", [])]
    doc = dict(decided_at=now.isoformat(), engines=dict(robot=grade("robot", robot_r), tase=grade("tase", tase_r)))
    old = read_json(_path(home)) or {}
    doc["history"] = ((old.get("history") or []) + [dict(at=now.isoformat(), **{k: v["multiplier"] for k, v in doc["engines"].items()})])[-120:]
    write_json(_path(home), doc, indent=None)
    return doc


def multiplier(home: str, name: str) -> float:
    e = ((read_json(_path(home)) or {}).get("engines") or {}).get(name)
    return 1.0 if not e else float(e.get("multiplier", 1.0))


def summary_lines(doc: dict) -> List[str]:
    return [f"🧠 {e['label']}: {e['reason']}" for e in doc["engines"].values()]
