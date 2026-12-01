"""USD/ILS rate series: daily rates with carry-forward, or a fixed rate."""
from __future__ import annotations

import bisect
import csv
from datetime import date
from typing import Dict, Optional


class FxSeries:
    def __init__(self, rates: Optional[Dict[date, float]] = None, fixed: Optional[float] = None,
                 source: str = "fixed"):
        if not rates and fixed is None:
            raise ValueError("need rates or a fixed rate")
        self.fixed = fixed
        self.source = source
        self.days = sorted(rates or {})
        self.vals = [rates[d] for d in self.days] if rates else []
        for v in self.vals + ([fixed] if fixed is not None else []):
            if not (v and v > 0):
                raise ValueError("FX rates must be > 0")

    def rate(self, d: date) -> float:
        """Rate valid on day d: last published rate on or before d (no look-ahead)."""
        if not self.days:
            return self.fixed
        i = bisect.bisect_right(self.days, d) - 1
        if i < 0:
            if self.fixed is not None:
                return self.fixed
            return self.vals[0]  # before first known rate: earliest known (flagged by source)
        return self.vals[i]

    @property
    def is_fixed(self) -> bool:
        return not self.days

    @staticmethod
    def from_csv(path: str) -> "FxSeries":
        rates = {}
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rates[date.fromisoformat(r["date"][:10])] = float(r["rate"])
        return FxSeries(rates, source=f"csv:{path}")

    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "rate"])
            for d, v in zip(self.days, self.vals):
                w.writerow([d.isoformat(), v])
