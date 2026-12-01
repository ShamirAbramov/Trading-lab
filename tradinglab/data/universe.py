"""Default scan universe: liquid US large caps + major ETFs.

Survivorship-bias warning: this is TODAY's list. Backtesting it over past years
ignores companies that were delisted/fell out — results are biased upward.
"""
from __future__ import annotations

import os
from typing import List

DEFAULT_UNIVERSE = [
    # ETFs (benchmarks / liquid)
    "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "SMH",
    # mega/large caps
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "BRK-B", "JPM",
    "V", "MA", "UNH", "XOM", "LLY", "JNJ", "PG", "HD", "COST", "ABBV",
    "MRK", "PEP", "KO", "ADBE", "CRM", "NFLX", "AMD", "INTC", "CSCO", "ORCL",
    "QCOM", "TXN", "MU", "AMAT", "LRCX", "PYPL", "SHOP", "UBER", "ABNB", "PLTR",
    "BAC", "WFC", "GS", "MS", "C", "CVX", "COP", "CAT", "DE", "BA",
    "GE", "HON", "UPS", "NKE", "SBUX", "MCD", "DIS", "WMT", "TGT", "LOW",
    "PFE", "MRNA", "TMO", "ISRG", "PANW", "CRWD", "SNOW", "NOW", "INTU", "COIN",
    "TEVA", "CHKP", "NICE", "WIX", "MNDY", "CYBR",   # Israel-related US listings
]

SECTORS = {
    "AAPL": "tech", "MSFT": "tech", "NVDA": "semis", "AMD": "semis", "INTC": "semis", "AVGO": "semis",
    "QCOM": "semis", "TXN": "semis", "MU": "semis", "AMAT": "semis", "LRCX": "semis", "SMH": "semis",
    "AMZN": "consumer", "TSLA": "consumer", "NKE": "consumer", "SBUX": "consumer", "MCD": "consumer",
    "HD": "consumer", "LOW": "consumer", "WMT": "staples", "TGT": "consumer", "COST": "staples",
    "PG": "staples", "KO": "staples", "PEP": "staples", "GOOGL": "comm", "META": "comm", "NFLX": "comm",
    "DIS": "comm", "JPM": "finance", "BAC": "finance", "WFC": "finance", "GS": "finance", "MS": "finance",
    "C": "finance", "V": "finance", "MA": "finance", "PYPL": "finance", "COIN": "finance", "BRK-B": "finance",
    "XLF": "finance", "XOM": "energy", "CVX": "energy", "COP": "energy", "XLE": "energy",
    "UNH": "health", "LLY": "health", "JNJ": "health", "ABBV": "health", "MRK": "health", "PFE": "health",
    "MRNA": "health", "TMO": "health", "ISRG": "health", "TEVA": "health", "XLV": "health",
    "CAT": "industrial", "DE": "industrial", "BA": "industrial", "GE": "industrial", "HON": "industrial",
    "UPS": "industrial",
}


def sector(symbol: str) -> str:
    return SECTORS.get(symbol.upper(), "other" if symbol.upper() not in ("SPY", "QQQ", "IWM", "DIA") else "index")


def load_universe(path_or_list=None) -> List[str]:
    if path_or_list is None:
        return list(DEFAULT_UNIVERSE)
    if isinstance(path_or_list, (list, tuple)):
        return [s.strip().upper() for s in path_or_list if s.strip()]
    if os.path.exists(path_or_list):
        with open(path_or_list, encoding="utf-8") as f:
            return [ln.split("#")[0].strip().upper() for ln in f if ln.split("#")[0].strip()]
    return [s.strip().upper() for s in str(path_or_list).split(",") if s.strip()]
