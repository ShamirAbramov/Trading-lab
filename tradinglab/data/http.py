"""Small HTTP client: User-Agent, timeouts, retries with backoff, per-host pacing, file cache.
The transport is injectable so every provider can be tested offline with fixtures."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from typing import Callable, Dict, Optional


class HttpError(Exception):
    def __init__(self, url: str, status: Optional[int], msg: str):
        super().__init__(f"{status or 'ERR'} {url}: {msg}")
        self.url, self.status = url, status


Transport = Callable[[str, Dict[str, str], Optional[bytes], float], bytes]


def urllib_transport(url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise HttpError(url, e.code, e.reason) from None
    except Exception as e:
        raise HttpError(url, None, str(e)) from None


class HttpClient:
    def __init__(self, user_agent: str = "TradingLab/0.4 (research; contact: set-your-email@example.com)",
                 transport: Transport = urllib_transport, timeout: float = 30, retries: int = 2,
                 min_interval: Optional[Dict[str, float]] = None, cache_dir: Optional[str] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.ua, self.transport, self.timeout, self.retries = user_agent, transport, timeout, retries
        self.min_interval = {"data.sec.gov": 0.15, "www.sec.gov": 0.15, "www.alphavantage.co": 1.0,
                             "query1.finance.yahoo.com": 0.25, "stooq.com": 0.5,
                             **(min_interval or {})}
        self.cache_dir, self.sleep = cache_dir, sleep
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self._deadline = None

    @contextmanager
    def with_deadline(self, deadline: float):
        """Bound one stage including worker threads, pacing and retries.

        Nested scopes may tighten but never extend the active deadline.
        Scope covers one batch on a single client, not competing callers.
        """
        old = self._deadline
        self._deadline = deadline if old is None else min(old, deadline)
        try:
            yield
        finally:
            self._deadline = old

    def _remaining(self) -> float:
        left = float("inf") if self._deadline is None else self._deadline - time.monotonic()
        if left <= 0:
            # Do not copy endpoint URLs or query strings to the published scanner status.
            raise HttpError("", None, "scan deadline exhausted")
        return left

    def _pace(self, host: str):
        """Thread-safe per-host rate limit: each request reserves the next free slot, then waits for it,
        so parallel workers overlap network latency without exceeding the host's request rate."""
        gap = self.min_interval.get(host, 0)
        if not gap:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._last.get(host, 0) + gap)
            if slot - now >= self._remaining():
                raise HttpError("", None, "scan deadline exhausted")
            self._last[host] = slot
        if slot > now:
            self.sleep(min(slot - now, self._remaining()))

    def _cache_path(self, url: str) -> Optional[str]:
        if not self.cache_dir:
            return None
        os.makedirs(self.cache_dir, exist_ok=True)
        return os.path.join(self.cache_dir, hashlib.sha1(url.encode()).hexdigest() + ".bin")

    def get(self, url: str, headers: Optional[Dict[str, str]] = None, ttl: float = 0) -> bytes:
        cp = self._cache_path(url) if ttl > 0 else None
        if cp and os.path.exists(cp) and time.time() - os.path.getmtime(cp) < ttl:
            with open(cp, "rb") as f:
                return f.read()
        data = self.request(url, headers=headers)
        if cp:
            # Separate staging paths: parallel consumers of the same URL must never write the same inode.
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.cache_dir, prefix=".cache-", delete=False) as f:
                    tmp = f.name
                    f.write(data)
                os.replace(tmp, cp)
            finally:
                if tmp is not None:
                    try:
                        os.unlink(tmp)
                    except FileNotFoundError:
                        pass
        return data

    def request(self, url: str, headers: Optional[Dict[str, str]] = None, body: Optional[bytes] = None) -> bytes:
        h = {"User-Agent": self.ua, "Accept": "*/*", **(headers or {})}
        host = urllib.parse.urlparse(url).netloc
        err = None
        for attempt in range(self.retries + 1):
            self._remaining()
            self._pace(host)
            try:
                self.calls += 1
                return self.transport(url, h, body, min(self.timeout, self._remaining()))
            except HttpError as e:
                err = e
                if e.status is not None and e.status < 500 and e.status != 429:
                    raise
                if attempt < self.retries:
                    self.sleep(min((5 if e.status == 429 else 1) * 2 ** attempt, self._remaining()))
        raise err

    def get_json(self, url: str, headers=None, ttl: float = 0):
        return json.loads(self.get(url, headers, ttl).decode("utf-8"))

    def post_json(self, url: str, payload: dict, headers=None) -> bytes:
        return self.request(url, {"Content-Type": "application/json; charset=utf-8", **(headers or {})},
                            json.dumps(payload, ensure_ascii=False).encode("utf-8"))
