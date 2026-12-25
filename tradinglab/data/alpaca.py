"""Alpaca MARKET DATA client (read-only): historical stock bars for the research archive.

DATA ONLY. This module talks only to the market-data host (data.alpaca.markets) and only with GET requests. It has
no code that places, changes or cancels an order and never calls the trading API. The owner's free account (Basic
plan, paper only, no money) gives 5-minute bars since 2016, 200 calls a minute, all but the last 15 minutes.

Keys come from the environment (GitHub secrets ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY), are sent only in
request headers, and are never logged or saved. Without them `available` is False and nothing runs.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

from ..core.bars import Bar

HOST = "data.alpaca.markets"
BASE = f"https://{HOST}/v2/stocks/bars"
MIN_GAP_SEC = 0.35            # 200 calls a minute on the free plan; stay just under


class AlpacaError(Exception):
    pass


class BarsResult(dict):
    """Dict-compatible bars plus feed and adjustment provenance for each whole response."""
    def __init__(self, symbols, feed, adjustment):
        super().__init__((s, []) for s in symbols)
        self.feed, self.adjustment = feed, adjustment


def _get(url: str, headers: Dict[str, str]) -> dict:
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise AlpacaError(f"HTTP {e.code}") from None
    except Exception as e:
        raise AlpacaError(type(e).__name__) from None


class AlpacaData:
    def __init__(self, key_id: Optional[str] = None, secret: Optional[str] = None,
                 transport: Optional[Callable[[str, Dict[str, str]], dict]] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.key_id = key_id if key_id is not None else os.environ.get("ALPACA_API_KEY_ID", "")
        self.secret = secret if secret is not None else os.environ.get("ALPACA_API_SECRET_KEY", "")
        self.transport, self.sleep, self._last, self.calls = transport or _get, sleep, 0.0, 0

    @property
    def available(self) -> bool:
        return bool(self.key_id and self.secret)

    def _call(self, params: dict) -> dict:
        url = BASE + "?" + urllib.parse.urlencode(params)
        assert urllib.parse.urlparse(url).hostname == HOST          # market data only, never the trading API
        wait = MIN_GAP_SEC - (time.time() - self._last)
        if wait > 0:
            self.sleep(wait)
        headers = {"APCA-API-KEY-ID": self.key_id, "APCA-API-SECRET-KEY": self.secret}
        for attempt in range(4):
            self._last = time.time()
            self.calls += 1
            try:
                return self.transport(url, headers)
            except AlpacaError as e:
                if "429" in str(e) and attempt < 3:
                    self.sleep(15 * (attempt + 1))
                    continue
                if attempt < 1 and "HTTP 4" not in str(e):
                    self.sleep(3)
                    continue
                raise

    def bars(self, symbols: List[str], timeframe: str, start: datetime, end: datetime,
             feed: str = "sip", *, adjustment: str = "split", allow_iex_fallback: bool = False) -> BarsResult:
        """Fetch one explicitly identified feed/basis; never silently substitute IEX for SIP."""
        if adjustment not in {"split", "raw"}:
            raise ValueError("unsupported explicit adjustment")
        if not self.available:
            raise AlpacaError("no Alpaca keys")
        out = BarsResult(symbols, feed, adjustment)
        back = {alpaca_symbol(s): s for s in symbols}          # BRK-B (Yahoo) is BRK.B at Alpaca: a dash is HTTP 400
        token = None
        pages = set()
        timestamps = {s: {} for s in symbols}
        while True:
            p = dict(symbols=",".join(back), timeframe=timeframe, start=_iso(start), end=_iso(end), limit=10000,
                     adjustment=adjustment, feed=feed, sort="asc")
            if token:
                p["page_token"] = token
            try:
                js = self._call(p)
            except AlpacaError as e:
                if allow_iex_fallback and feed == "sip" and "HTTP 403" in str(e):
                    # Explicit alternative only. Restart entirely; never mix partial SIP pages with IEX.
                    feed, token = "iex", None
                    out = BarsResult(symbols, feed, adjustment)
                    pages.clear()
                    timestamps = {s: {} for s in symbols}
                    continue
                raise
            for sym, rows in (js.get("bars") or {}).items():
                sym = back.get(sym)
                if sym is None:
                    continue
                for r in rows or []:
                    try:
                        t = datetime.fromisoformat(r["t"].replace("Z", "+00:00"))
                        bar = Bar(t, float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]), float(r["v"]))
                    except (KeyError, ValueError, TypeError, AttributeError):
                        continue  # Missing volume is not a zero-volume trade.
                    if not start <= t <= end:
                        continue
                    old = timestamps[sym].get(t)
                    if old is not None and old != bar:
                        raise AlpacaError("conflicting duplicate bar")
                    if old is None:
                        timestamps[sym][t] = bar
                        out[sym].append(bar)
            token = js.get("next_page_token")
            if not token:
                for values in out.values():
                    values.sort(key=lambda b: b.time)
                return out
            if token in pages:
                raise AlpacaError("repeated pagination token")
            pages.add(token)


def alpaca_symbol(s: str) -> str:
    """Alpaca writes share classes with a dot (BRK.B); our lists use Yahoo's dash (BRK-B)."""
    return s.replace("-", ".")


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
