"""Tel Aviv indices (owner 14.12 "תכלול את מדדי תל אביב"): market context for the Tel Aviv side. Record-only.

Free Yahoo daily data, no sign-up: TA-35 (TA35.TA), TA-125 (^TA125.TA), TA-90 (TA90.TA), about 10 years back. Yahoo
has no history for the banks index (TA-BANKS.TA gives only today's quote), so "בנקים" is the plain average of the
five banks' daily moves. The market's direction ("regime") comes from TA-125 against its 20- and 50-day averages.
Nothing here changes how the robot trades: each day's regime is stored next to its plan and trades, so a later test
can check whether the gap rule does better in some regimes before anyone lets it act.
"""
import os
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from .core.io import read_json, write_json

INDICES = [("TA35.TA", "ת\"א 35"), ("^TA125.TA", "ת\"א 125"), ("TA90.TA", "ת\"א 90")]
BANKS = ["LUMI.TA", "POLI.TA", "DSCT.TA", "MZTF.TA", "FIBI.TA"]
REGIME_INDEX = "^TA125.TA"
REGIME_HE = {"up": "מגמה עולה", "down": "מגמה יורדת", "side": "צדדי"}
KEEP_DAYS = 120


def _pct(a: float, b: float) -> float:
    return round(100 * (a / b - 1), 2)


def regime(closes: List[float]) -> Optional[str]:
    """up: above the 50-day average and the 20-day above the 50-day; down: the mirror; else side."""
    if len(closes) < 50:
        return None
    last, m20, m50 = closes[-1], sum(closes[-20:]) / 20, sum(closes[-50:]) / 50
    if last > m50 and m20 > m50:
        return "up"
    if last < m50 and m20 < m50:
        return "down"
    return "side"


def _closes(provider, sym: str, upto: date) -> List[tuple]:
    bars = provider.daily(sym, upto - timedelta(days=150), upto + timedelta(days=1)).bars
    return [(b.time.date(), b.close) for b in bars if b.close and b.time.date() <= upto]


def snapshot(provider, upto: date) -> dict:
    """Each index's last close on or before `upto`: day %, 5-day %, % from its 50-day average, and the regime."""
    out: Dict[str, dict] = {}
    for sym, he in INDICES:
        try:
            cs = _closes(provider, sym, upto)
        except Exception:  # noqa: BLE001
            continue
        if len(cs) < 2:
            continue
        c = [x[1] for x in cs]
        row = dict(name=he, day=cs[-1][0].isoformat(), close=round(c[-1], 2), chg_pct=_pct(c[-1], c[-2]))
        if len(c) >= 6:
            row["chg5_pct"] = _pct(c[-1], c[-6])
        if len(c) >= 50:
            row["vs_ma50_pct"] = _pct(c[-1], sum(c[-50:]) / 50)
        rg = regime(c)
        if rg:
            row["regime"] = rg
        out[sym] = row
    moves = []
    for sym in BANKS:
        try:
            cs = _closes(provider, sym, upto)
        except Exception:  # noqa: BLE001
            continue
        if len(cs) >= 2 and (not out or cs[-1][0].isoformat() == max(r["day"] for r in out.values())):
            moves.append(_pct(cs[-1][1], cs[-2][1]))
    if moves:
        out["banks"] = dict(name="בנקים (ממוצע 5 הבנקים)", chg_pct=round(sum(moves) / len(moves), 2), n=len(moves))
    rg = (out.get(REGIME_INDEX) or {}).get("regime")
    return dict(indices=out, regime=rg, regime_he=REGIME_HE.get(rg), day=(out.get(REGIME_INDEX) or {}).get("day"))


def line_he(snap: dict) -> str:
    """One line: 'ת"א 35 +1.5% · ת"א 125 +1.3% · ... · מגמה עולה'."""
    idx = (snap or {}).get("indices") or {}
    parts = [f"{r['name'].split(' (')[0]} {r['chg_pct']:+.1f}%" for r in idx.values() if r.get("chg_pct") is not None]
    if not parts:
        return ""
    rg = snap.get("regime_he")
    return "מדדים: " + " · ".join(parts) + (f" · ת\"א 125 ב{rg}" if rg else "")


def path(home: str) -> str:
    return os.path.join(home, "tase_indices.json")


def save(home: str, kind: str, snap: dict, now: datetime) -> dict:
    """Keep the latest snapshot and one per Tel Aviv day (kind: 'morning' = yesterday's close, 'evening' = today's)."""
    doc = read_json(path(home)) or {}
    if not snap.get("indices"):
        return doc
    doc["latest"] = dict(snap, kind=kind, at=now.isoformat())
    days = doc.setdefault("days", {})
    if snap.get("day"):
        days[snap["day"]] = dict(snap, at=now.isoformat())
    for k in sorted(days)[:-KEEP_DAYS]:
        days.pop(k, None)
    doc["source"] = "Yahoo daily (TA35.TA, ^TA125.TA, TA90.TA); banks = average of the 5 banks"
    write_json(path(home), doc)
    return doc
