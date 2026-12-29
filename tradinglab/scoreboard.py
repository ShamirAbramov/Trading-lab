"""Paper scoreboard (26.12, Dot's table: 'paper-trading validation' 40%). For every paper book: how many closed trades,
the average result per trade, and whether that average is told apart from zero, so a run of luck is not read as an
edge and a losing method is called losing as soon as the record says so.
Per trade the result is the realised % of the money put in (P&L / size, after the book's own costs). The 95% range is
mean +- 1.96 x sd / sqrt(n); P(mean > 0) is a bootstrap of the trades (2,000 draws, fixed seed). Verdict:
  fewer than MIN_TRADES trades -> too few to tell; range all below 0 -> losing; range all above 0 -> winning; else unclear.
Read-only: it changes no book and no rule."""
from __future__ import annotations

import math
import os
import random
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .core.io import read_json, write_json

MIN_TRADES = 20
VERDICT_HE = {"few": "מעט מדי עסקאות", "losing": "מפסיד באופן מובהק", "winning": "מרוויח באופן מובהק", "unclear": "לא ברור עדיין"}


def stats(rets: List[float], seed: int = 7) -> dict:
    n = len(rets)
    if not n:
        return dict(n=0, verdict="few", verdict_he=VERDICT_HE["few"])
    mean = sum(rets) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (n - 1)) if n > 1 else 0.0
    half = 1.96 * sd / math.sqrt(n) if n > 1 else float("inf")
    rng = random.Random(seed)
    pos = sum(1 for _ in range(2000) if sum(rng.choice(rets) for _ in range(n)) > 0) / 2000 if n > 1 else None
    if n < MIN_TRADES:
        v = "few"
    elif mean + half < 0:
        v = "losing"
    elif mean - half > 0:
        v = "winning"
    else:
        v = "unclear"
    return dict(n=n, mean_pct=round(mean, 3), sd_pct=round(sd, 3), lo_pct=round(mean - half, 3) if n > 1 else None,
                hi_pct=round(mean + half, 3) if n > 1 else None, p_positive=round(pos, 3) if pos is not None else None,
                win_pct=round(100 * sum(r > 0 for r in rets) / n, 1), verdict=v, verdict_he=VERDICT_HE[v])


def _pct(pnl, size) -> Optional[float]:
    try:
        return 100.0 * float(pnl) / float(size) if size else None
    except (TypeError, ValueError):
        return None


def books(home: str) -> Dict[str, dict]:
    """{book: dict(name_he, rets, pnl_ils)} from the paper books in lab/."""
    out = {}
    robot = read_json(os.path.join(home, "robot.json")) or {}
    for key, he, pick in (("robot_tase", "רובוט תל אביב", lambda t: t.get("market") == "תל אביב"),
                          ("robot_ny", "רובוט ניו יורק", lambda t: t.get("market") != "תל אביב")):
        tr = [t for t in robot.get("trades") or [] if pick(t)]
        rets = []
        for t in tr:
            r = _pct(t.get("pnl_ils"), t.get("size_ils"))
            if r is None and t.get("entry") and t.get("exit"):   # New York trades keep no ₪ size: the price move,
                sign = -1 if t.get("side") in ("שורט", "short") else 1   # before costs (the ₪ P&L includes them)
                r = 100.0 * (float(t["exit"]) / float(t["entry"]) - 1) * sign
            if r is not None:
                rets.append(r)
        out[key] = dict(name_he=he, rets=rets, pnl_ils=round(sum(t.get("pnl_ils") or 0 for t in tr), 2))
    lim = read_json(os.path.join(home, "crypto_paper", "limit.json")) or {}
    cl = lim.get("closed") or []
    out["crypto_limit"] = dict(name_he="קריפטו לימיט", rets=[float(t["ret_pct"]) for t in cl if t.get("ret_pct") is not None],
                               pnl_ils=round(sum(t.get("pnl_ils") or 0 for t in cl), 2))
    fl = read_json(os.path.join(home, "crypto_paper", "book.json")) or {}
    fc = fl.get("closed") if isinstance(fl.get("closed"), list) else []
    out["crypto_flush"] = dict(name_he="קריפטו צניחה", rets=[float(t["ret_pct"]) for t in fc if t.get("ret_pct") is not None],
                               pnl_ils=round(sum(t.get("pnl_ils") or 0 for t in fc), 2))
    sc = read_json(os.path.join(home, "smallcap_book.json")) or {}
    st = sc.get("trades") if isinstance(sc.get("trades"), list) else []
    out["smallcap"] = dict(name_he="מניות קטנות", rets=[r for r in (t.get("ret_pct") if t.get("ret_pct") is not None
                                                                     else _pct(t.get("pnl_ils"), t.get("size_ils")) for t in st) if r is not None],
                           pnl_ils=round(sum(t.get("pnl_ils") or 0 for t in st), 2))
    mx = read_json(os.path.join(home, "mix_paper", "book.json")) or {}
    out["mix_nights"] = dict(name_he="לילות SOXL בספר המשולב", rets=[float(n["ret_pct"]) for n in mx.get("nights") or []],
                             pnl_ils=None)
    return out


def build(home: str, now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    rows = {}
    for k, b in books(home).items():
        rows[k] = dict(name_he=b["name_he"], pnl_ils=b["pnl_ils"], **stats(b["rets"]))
    doc = dict(updated=now.isoformat(), min_trades=MIN_TRADES, books=rows,
               rule="per trade: realised % of the money in, after costs; 95% range = mean +- 1.96 sd/sqrt(n)")
    write_json(os.path.join(home, "scoreboard.json"), doc)
    return doc


def line_he(row: dict) -> str:
    if not row["n"]:
        return f"{row['name_he']}: אין עסקאות סגורות"
    s = f"{row['name_he']}: {row['n']} עסקאות, ממוצע {row['mean_pct']:+.2f}% לעסקה"
    if row.get("lo_pct") is not None and row["n"] >= MIN_TRADES:
        s += f" (טווח {row['lo_pct']:+.2f}% עד {row['hi_pct']:+.2f}%)"
    return s + f" · {row['verdict_he']}"
