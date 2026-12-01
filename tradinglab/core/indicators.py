"""Incremental indicators. Each `update()` consumes one value/bar and returns the current
value (or None while warming up). They only ever see the past — no look-ahead possible."""
from __future__ import annotations

from collections import deque
from math import sqrt
from typing import Optional


class SMA:
    def __init__(self, n: int):
        self.n, self.q, self.s = n, deque(), 0.0
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        self.q.append(x)
        self.s += x
        if len(self.q) > self.n:
            self.s -= self.q.popleft()
        self.value = self.s / self.n if len(self.q) == self.n else None
        return self.value


class EMA:
    def __init__(self, n: int):
        self.n, self.a, self.k = n, 2 / (n + 1), 0
        self._v: Optional[float] = None
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        self.k += 1
        self._v = x if self._v is None else self._v + self.a * (x - self._v)
        self.value = self._v if self.k >= self.n else None
        return self.value


class RSI:
    """Wilder RSI."""
    def __init__(self, n: int = 14):
        self.n, self.prev, self.k = n, None, 0
        self.ag = self.al = 0.0
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        if self.prev is None:
            self.prev = x
            return None
        ch, self.prev = x - self.prev, x
        g, l = max(ch, 0.0), max(-ch, 0.0)
        self.k += 1
        if self.k <= self.n:
            self.ag += g / self.n
            self.al += l / self.n
            if self.k < self.n:
                return None
        else:
            self.ag = (self.ag * (self.n - 1) + g) / self.n
            self.al = (self.al * (self.n - 1) + l) / self.n
        if self.al == 0:
            self.value = 100.0 if self.ag > 0 else 50.0
        else:
            self.value = 100 - 100 / (1 + self.ag / self.al)
        return self.value


class ATR:
    def __init__(self, n: int = 14):
        self.n, self.prev, self.buf = n, None, []
        self.value: Optional[float] = None

    def update(self, bar) -> Optional[float]:
        h, l = bar.high, bar.low
        tr = h - l if self.prev is None else max(h - l, abs(h - self.prev), abs(l - self.prev))
        self.prev = bar.close
        if self.value is None:
            self.buf.append(tr)
            if len(self.buf) == self.n:
                self.value = sum(self.buf) / self.n
                self.buf = []
        else:
            self.value = (self.value * (self.n - 1) + tr) / self.n
        return self.value


class StdDev:
    def __init__(self, n: int):
        self.n, self.q, self.s, self.s2 = n, deque(), 0.0, 0.0
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        self.q.append(x)
        self.s += x
        self.s2 += x * x
        if len(self.q) > self.n:
            y = self.q.popleft()
            self.s -= y
            self.s2 -= y * y
        if len(self.q) < self.n:
            self.value = None
        else:
            m = self.s / self.n
            self.value = sqrt(max(self.s2 / self.n - m * m, 0.0))
        return self.value


class Bollinger:
    def __init__(self, n: int = 20, k: float = 2.0):
        self.sma, self.sd, self.k = SMA(n), StdDev(n), k
        self.mid = self.upper = self.lower = self.width = None

    def update(self, x: float):
        m, s = self.sma.update(x), self.sd.update(x)
        if m is None or s is None:
            return None
        self.mid, self.upper, self.lower = m, m + self.k * s, m - self.k * s
        self.width = (self.upper - self.lower) / m if m else None
        return self.mid


class RollingMax:
    """Max of the last n values (monotonic deque, O(1) amortized)."""
    def __init__(self, n: int):
        self.n, self.i, self.q = n, 0, deque()
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        while self.q and self.q[-1][1] <= x:
            self.q.pop()
        self.q.append((self.i, x))
        while self.q[0][0] <= self.i - self.n:
            self.q.popleft()
        self.i += 1
        self.value = self.q[0][1] if self.i >= self.n else None
        return self.value


class RollingMin:
    def __init__(self, n: int):
        self._m = RollingMax(n)
        self.value: Optional[float] = None

    def update(self, x: float) -> Optional[float]:
        v = self._m.update(-x)
        self.value = None if v is None else -v
        return self.value


class MACD:
    def __init__(self, fast=12, slow=26, signal=9):
        self.f, self.s, self.sig = EMA(fast), EMA(slow), EMA(signal)
        self.macd = self.signal = self.hist = None

    def update(self, x: float):
        f, s = self.f.update(x), self.s.update(x)
        if f is None or s is None:
            return None
        self.macd = f - s
        self.signal = self.sig.update(self.macd)
        self.hist = None if self.signal is None else self.macd - self.signal
        return self.macd


class Lag:
    """Value from n updates ago."""
    def __init__(self, n: int = 1):
        self.q = deque(maxlen=n + 1)

    def update(self, x):
        self.q.append(x)
        return self.q[0] if len(self.q) == self.q.maxlen else None
