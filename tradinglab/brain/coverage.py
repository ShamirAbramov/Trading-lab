"""Item 33: measure missing bars and missing volume, instead of assuming the data is complete.

For one symbol and one session: expected bars (session window / interval), bars present, missing share, the longest
hole, bars with no volume, and whether a symbol is usable (coverage >= USABLE). The session window is either given
or taken as the market's observed session that day (earliest first bar to latest last bar over all symbols), so a
thinly traded symbol is compared with the market, not with itself.
"""
from __future__ import annotations

import gzip
import json
import os
from datetime import datetime, timedelta
from statistics import mean, median
from typing import Dict, List, Optional, Sequence, Tuple

USABLE = 0.9


def symbol_coverage(times: Sequence[datetime], vols: Sequence[float], start: datetime, end: datetime,
                    interval_min: float = 1.0) -> dict:
    step = timedelta(minutes=interval_min)
    expected = int((end - start) / step) + 1
    inside = sorted({t for t in times if start <= t <= end})
    present = len(inside)
    gaps = [(b - a) / step - 1 for a, b in zip([start - step] + inside, inside + [end + step])]
    longest = max(gaps) if gaps else expected
    vol_in = [v for t, v in zip(times, vols) if start <= t <= end]
    zero = sum(1 for v in vol_in if not v)
    cov = present / expected if expected else 0.0
    return dict(expected=expected, present=present, missing=max(0, expected - present), coverage=round(cov, 4),
                longest_gap_bars=int(max(0, longest)), zero_volume=zero,
                zero_volume_share=round(zero / present, 4) if present else None, usable=cov >= USABLE)


def day_coverage(bars: Dict[str, list], interval_min: float = 1.0, window: Optional[Tuple[datetime, datetime]] = None) -> dict:
    """bars: {symbol: [[iso, o, h, l, c, v], ...]} (the lab/bars_1m archive format)."""
    parsed = {s: [(datetime.fromisoformat(r[0]), float(r[5] or 0)) for r in rows] for s, rows in bars.items() if rows}
    if not parsed:
        return dict(symbols=0)
    start, end = window or (min(v[0][0] for v in parsed.values()), max(v[-1][0] for v in parsed.values()))
    per = {s: symbol_coverage([t for t, _ in v], [x for _, x in v], start, end, interval_min) for s, v in parsed.items()}
    covs = [p["coverage"] for p in per.values()]
    return dict(window=[start.isoformat(), end.isoformat()], symbols=len(per),
                coverage_mean=round(mean(covs), 4), coverage_median=round(median(covs), 4),
                usable_symbols=sum(1 for p in per.values() if p["usable"]),
                zero_volume_share_mean=round(mean(p["zero_volume_share"] or 0 for p in per.values()), 4),
                worst=sorted(((s, p["coverage"]) for s, p in per.items()), key=lambda x: x[1])[:5], per_symbol=per)


def archive_report(home: str) -> dict:
    """Coverage of every day in lab/bars_1m (Tel Aviv 1-minute archive)."""
    d = os.path.join(home, "bars_1m")
    days = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".json.gz"):
            continue
        with gzip.open(os.path.join(d, f), "rt", encoding="utf-8") as fh:
            doc = json.load(fh)
        r = day_coverage(doc.get("bars") or {}, 1.0)
        r.pop("per_symbol", None)
        days[doc.get("day") or f[:10]] = r
    return dict(source="lab/bars_1m", interval="1m", usable_rule=USABLE, days=days)
