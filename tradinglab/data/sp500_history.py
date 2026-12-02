"""When each current S&P 500 member joined the index (free: Wikipedia constituents table, raw wikitext).

Used to remove index-inclusion bias from research: a trade in a stock BEFORE it joined the index is in the
test only because we already know it became big — such trades looked much better (measured: e.g. momentum
+0.17R before joining vs -0.14R as a member)."""
from __future__ import annotations

import re
from datetime import date
from typing import Dict

WIKI = "https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&action=raw"


def parse(txt: str) -> Dict[str, date]:
    txt = re.split(r"==\s*Selected changes", txt)[0]
    out = {}
    for row in txt.split("\n|-"):
        m = re.search(r"\{\{\s*(?:NyseSymbol|NasdaqSymbol|nyse|nasdaq|NYSE|NASDAQ)[^|}]*\|\s*([A-Z.\-]+)\s*\}\}", row)
        d = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", row)
        if m and d:
            try:
                out[m.group(1).replace(".", "-")] = date.fromisoformat(d.group(1))
            except ValueError:
                pass
    return out


def date_added(http) -> Dict[str, date]:
    return parse(http.get(WIKI, ttl=0).decode("utf-8", "replace"))


def pre_inclusion_filter(added: Dict[str, date]):
    """exclude(trade) for research(): True for trades entered before the symbol joined the S&P 500."""
    from datetime import datetime

    def exclude(t) -> bool:
        d0 = added.get(t["symbol"])
        return d0 is not None and datetime.fromisoformat(t["entry_time"]).date() < d0
    return exclude
