"""Transparent lexicon-based headline sentiment (English financial headlines).

Deliberately simple and explainable: every score lists the words that produced it.
It is a filter / risk flag, NOT a proven trading signal.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

POSITIVE: Dict[str, float] = {
    "beat": 1.0, "beats": 1.0, "tops": 0.8, "surpass": 0.8, "record": 0.6, "raises guidance": 1.2,
    "raised guidance": 1.2, "raise guidance": 1.2, "upgrade": 1.0, "upgraded": 1.0, "outperform": 0.6,
    "buyback": 0.7, "repurchase": 0.6, "dividend increase": 0.8, "approval": 0.9, "approved": 0.9,
    "partnership": 0.5, "contract": 0.4, "wins": 0.5, "strong": 0.5, "surge": 0.6, "soar": 0.6,
    "jumps": 0.5, "rallies": 0.5, "growth": 0.3, "profit": 0.3, "expands": 0.3, "breakthrough": 0.7,
}
NEGATIVE: Dict[str, float] = {
    "miss": 1.0, "misses": 1.0, "missed": 1.0, "cuts guidance": 1.3, "cut guidance": 1.3,
    "lowers guidance": 1.3, "downgrade": 1.0, "downgraded": 1.0, "underperform": 0.6, "lawsuit": 0.8,
    "sued": 0.8, "investigation": 0.9, "probe": 0.8, "subpoena": 0.9, "sec charges": 1.2, "fraud": 1.5,
    "recall": 0.8, "bankruptcy": 2.0, "chapter 11": 2.0, "delisting": 1.5, "offering": 0.7,
    "dilution": 0.9, "layoffs": 0.5, "plunge": 0.8, "plunges": 0.8, "tumbles": 0.7, "slump": 0.6,
    "warning": 0.6, "weak": 0.5, "halted": 0.8, "default": 1.2, "restatement": 1.5, "resigns": 0.6,
    "short seller": 1.0, "rejects": 0.7, "rejected": 0.7, "loss widens": 0.8, "fails": 0.7,
}
NEGATORS = ("not ", "no ", "fails to ", "didn't ", "did not ", "without ")
_ws = re.compile(r"\s+")


def score(text: str) -> Tuple[float, List[str]]:
    """Returns (score in [-1, 1], matched terms)."""
    t = " " + _ws.sub(" ", text.lower()) + " "
    total, hits = 0.0, []
    for lex, sign in ((POSITIVE, 1), (NEGATIVE, -1)):
        for term, w in lex.items():
            for m in re.finditer(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", t):
                pre = t[max(0, m.start() - 12):m.start()]
                s = -sign if any(n in pre for n in NEGATORS) else sign
                total += s * w
                hits.append(("+" if s > 0 else "-") + term)
    return max(-1.0, min(1.0, total / 2.0)), hits
