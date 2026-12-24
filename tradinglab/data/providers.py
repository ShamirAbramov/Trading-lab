"""Modular market-data providers (free sources) with a common interface.

Every provider returns `Series` objects carrying `source` and `synthetic` flags.
Daily bars are stamped at the session OPEN (09:30 ET) of their trading day.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import threading
import time as _time
import zlib
from datetime import date, datetime, time, timedelta, timezone
from typing import Dict, Iterable, List, Optional

from ..core import calendar as cal
from ..core.bars import Bar, Series, load_csv, write_csv
from .http import HttpClient, HttpError

UTC = timezone.utc


class ProviderError(Exception):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _daily_stamp(d: date) -> datetime:
    return datetime.combine(d, time(9, 30), cal.ET)


def _safe_bar(t, o, h, l, c, v) -> Optional[Bar]:
    try:
        if None in (o, h, l, c):
            return None
        o, h, l, c = float(o), float(h), float(l), float(c)
        h, l = max(h, o, c), min(l, o, c)   # repair tiny vendor inconsistencies
        return Bar(t, o, h, l, c, float(v or 0))
    except (ValueError, TypeError):
        return None


class Provider:
    name = "base"
    needs_key = False
    supports_intraday = False
    synthetic = False

    def daily(self, symbol: str, start: date, end: date) -> Series:
        raise NotImplementedError

    def intraday(self, symbol: str, interval: str = "5m", days: int = 30) -> Series:
        raise ProviderError(f"{self.name}: intraday not supported")

    def available(self) -> bool:
        return True


# ------------------------------------------------------------------ Stooq (free, no key, daily)
class StooqProvider(Provider):
    name = "stooq"

    def __init__(self, http: Optional[HttpClient] = None):
        self.http = http or HttpClient()

    def url(self, symbol: str, start: date, end: date) -> str:
        s = symbol.lower().replace(".", "-")
        return f"https://stooq.com/q/d/l/?s={s}.us&d1={start:%Y%m%d}&d2={end:%Y%m%d}&i=d"

    def daily(self, symbol, start, end):
        try:
            text = self.http.get(self.url(symbol, start, end), ttl=3600).decode("utf-8-sig")
        except HttpError as e:
            raise ProviderError(f"stooq: {e}")
        return self.parse(symbol, text)

    @staticmethod
    def parse(symbol: str, text: str) -> Series:
        if not text.strip() or text.strip().lower().startswith("no data") or "Date" not in text.splitlines()[0]:
            raise ProviderError(f"stooq: no data for {symbol} ({text[:60]!r})")
        bars = []
        for r in csv.DictReader(io.StringIO(text)):
            b = _safe_bar(_daily_stamp(date.fromisoformat(r["Date"])), r["Open"], r["High"], r["Low"], r["Close"],
                          r.get("Volume") or 0)
            if b:
                bars.append(b)
        if not bars:
            raise ProviderError(f"stooq: empty for {symbol}")
        return Series(symbol, "1d", bars, source="stooq", adjusted=True)


# ------------------------------------------------------------------ Yahoo chart API (unofficial, no key)
class YahooProvider(Provider):
    name = "yahoo"
    supports_intraday = True
    BASE = "https://query1.finance.yahoo.com/v8/finance/chart/"

    def __init__(self, http: Optional[HttpClient] = None):
        self.http = http or HttpClient(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingLab/0.4")

    def daily(self, symbol, start, end):
        p1 = int(datetime.combine(start, time(0), UTC).timestamp())
        p2 = int(datetime.combine(end + timedelta(days=1), time(0), UTC).timestamp())
        url = f"{self.BASE}{symbol.upper()}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplits&includePrePost=false"
        return self.parse(symbol, self._get(url), "1d")

    def intraday(self, symbol, interval="5m", days=30):
        if interval not in ("1m", "2m", "5m", "15m", "30m", "60m"):
            raise ProviderError("yahoo: bad interval")
        days = min(days, 7 if interval == "1m" else 59)
        url = f"{self.BASE}{symbol.upper()}?range={days}d&interval={interval}&includePrePost=false"
        return self.parse(symbol, self._get(url, ttl=45), interval)   # live scanning: near-fresh bars

    UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0 Safari/537.36"}

    def premarket(self, symbol: str) -> Optional[dict]:
        """Pre-market snapshot: last extended-hours price vs the previous close."""
        js = self._get(f"{self.BASE}{symbol.upper()}?range=1d&interval=5m&includePrePost=true", ttl=120)
        return self.parse_premarket(js)

    def afterhours(self, symbol: str) -> Optional[dict]:
        """After-hours snapshot: last post-close price vs today's regular close."""
        js = self._get(f"{self.BASE}{symbol.upper()}?range=1d&interval=5m&includePrePost=true", ttl=120)
        return self.parse_afterhours(js)

    @staticmethod
    def parse_afterhours(js) -> Optional[dict]:
        res = ((js or {}).get("chart") or {}).get("result") or []
        if not res:
            return None
        r = res[0]
        reg = ((r.get("meta") or {}).get("currentTradingPeriod") or {}).get("regular") or {}
        reg_end = reg.get("end")
        ts = r.get("timestamp") or []
        q = ((r.get("indicators") or {}).get("quote") or [{}])[0]
        closes, vols = q.get("close") or [], q.get("volume") or []
        close_reg, price, vol, t_last = None, None, 0, None
        for i, t in enumerate(ts):
            c = closes[i] if i < len(closes) else None
            if c is None:
                continue
            if reg_end and t < reg_end:
                close_reg = c
            elif reg_end:
                price, t_last = c, t
                vol += (vols[i] or 0) if i < len(vols) else 0
        if price is None or not close_reg:
            return None
        return dict(price=float(price), close=float(close_reg), chg_pct=round(100 * (price / close_reg - 1), 2),
                    volume=int(vol), time=datetime.fromtimestamp(t_last, UTC).isoformat() if t_last else None)

    @staticmethod
    def parse_premarket(js) -> Optional[dict]:
        res = ((js or {}).get("chart") or {}).get("result") or []
        if not res:
            return None
        r = res[0]
        meta = r.get("meta") or {}
        prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        reg_start = ((meta.get("currentTradingPeriod") or {}).get("regular") or {}).get("start")
        ts = r.get("timestamp") or []
        q = ((r.get("indicators") or {}).get("quote") or [{}])[0]
        closes, vols = q.get("close") or [], q.get("volume") or []
        price, vol, t_last = None, 0, None
        for i, t in enumerate(ts):
            if reg_start and t >= reg_start:
                break
            c = closes[i] if i < len(closes) else None
            if c is not None:
                price, t_last = c, t
                vol += (vols[i] or 0) if i < len(vols) else 0
        if price is None or not prev:
            return None
        return dict(price=float(price), prev_close=float(prev), gap_pct=round(100 * (price / prev - 1), 2),
                    volume=int(vol), time=datetime.fromtimestamp(t_last, UTC).isoformat() if t_last else None)

    def spark(self, symbols, interval: str = "1m") -> Dict[str, dict]:
        """Last price for many symbols at once (batches of 20, one request each).
        Returns {SYMBOL: {"price": float, "time": datetime, "day_high": float|None}}; missing symbols are omitted."""
        out: Dict[str, dict] = {}
        syms = [x.upper() for x in symbols]
        for i in range(0, len(syms), 20):
            chunk = ",".join(syms[i:i + 20])
            for base in ("https://query1.finance.yahoo.com/v7/finance/spark",
                         "https://query1.finance.yahoo.com/v8/finance/spark"):
                try:
                    js = self._get(f"{base}?symbols={chunk}&range=1d&interval={interval}", ttl=20)
                except ProviderError:
                    continue
                got = self.parse_spark(js)
                if got:
                    out.update(got)
                    break
        return out

    @staticmethod
    def parse_spark(js) -> Dict[str, dict]:
        """Tolerant parser for both spark payload shapes."""
        out = {}
        if isinstance(js, dict) and "spark" in js:
            items = (js.get("spark") or {}).get("result") or []
            pairs = [(it.get("symbol"), (it.get("response") or [None])[0]) for it in items]
        elif isinstance(js, dict):  # v8 legacy shape: {"AAPL": {"timestamp": [...], "close": [...]}}
            pairs = [(k, v) for k, v in js.items() if isinstance(v, dict)]
        else:
            pairs = []
        for sym, r in pairs:
            if not sym or not isinstance(r, dict):
                continue
            ts = r.get("timestamp") or []
            closes = r.get("close")
            if closes is None:
                q = ((r.get("indicators") or {}).get("quote") or [{}])[0]
                closes = q.get("close") or []
            meta = r.get("meta") or {}
            price, t = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
            if price is None:
                for k in range(len(closes) - 1, -1, -1):
                    if closes[k] is not None:
                        price, t = closes[k], (ts[k] if k < len(ts) else None)
                        break
            if price is None:
                continue
            vals = [c for c in closes if c is not None]
            out[sym.upper()] = dict(price=float(price),
                                    time=datetime.fromtimestamp(t, UTC) if t else None,
                                    day_high=meta.get("regularMarketDayHigh") or (max(vals) if vals else None),
                                    day_volume=meta.get("regularMarketVolume"),
                                    prev_close=meta.get("chartPreviousClose") or meta.get("previousClose"))
        return out

    def _get(self, url, ttl=300):
        try:
            return json.loads(self.http.get(url, headers=self.UA, ttl=ttl).decode("utf-8"))
        except HttpError as e:
            raise ProviderError(f"yahoo: {e}")

    @staticmethod
    def _close_from_meta(meta, d, o, h, l, v, us_hours):
        """23.12.2026: for a whole night Yahoo's daily chart returned the finished 22.12 session with close=None
        (open/high/low present), so every series ended on 21.12 and the swing scan kept 1-3 of 1,526 names.
        The same answer carries Yahoo's own official close in meta (regularMarketPrice, stamped at the 16:00 ET
        close). Use it only when that stamp is on this bar's day and at or after the session's end, i.e. the
        session is finished and the price is its real close; otherwise leave the bar out as before."""
        price, stamp = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
        if price is None or not stamp or not us_hours:
            return o, h, l, None, v
        at = datetime.fromtimestamp(stamp, UTC).astimezone(cal.ET)
        sess = cal.session(d)
        if not sess or at.date() != d or at < sess[1]:
            return o, h, l, None, v
        hi = max(x for x in (h, meta.get("regularMarketDayHigh"), price) if x is not None)
        lo = min(x for x in (l, meta.get("regularMarketDayLow"), price) if x is not None)
        vol = meta.get("regularMarketVolume") or v
        return (o if o is not None else price), hi, lo, price, vol

    @staticmethod
    def _foreign_close(meta, now=None):
        """23.12.2026 (found from the Tel Aviv plans 10.12-23.12): on Tuesday-Friday mornings Yahoo's daily chart for
        a .TA listing has yesterday's session without a close (or not at all), so the plan took the close from two
        sessions back as "yesterday's close" and every expected gap was measured from the wrong price (it matched
        only on Mondays). Yahoo's meta carries the last trade of the finished session (regularMarketPrice, stamped
        regularMarketTime). Returns (day, price, high, low, volume) when that stamp is on a day that is over in the
        exchange's own time zone (a later local day has begun), else None."""
        price, stamp, tzname = meta.get("regularMarketPrice"), meta.get("regularMarketTime"), meta.get("exchangeTimezoneName")
        if price is None or not stamp or not tzname:
            return None
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(tzname)
        except Exception:  # noqa: BLE001
            return None
        at = datetime.fromtimestamp(stamp, UTC).astimezone(tz)
        if (now or _now()).astimezone(tz).date() <= at.date():
            return None
        return (at.date(), float(price), meta.get("regularMarketDayHigh"), meta.get("regularMarketDayLow"),
                meta.get("regularMarketVolume"))

    @staticmethod
    def parse(symbol: str, js: dict, timeframe: str) -> Series:
        ch = js.get("chart", {})
        if ch.get("error"):
            raise ProviderError(f"yahoo: {ch['error']}")
        res = (ch.get("result") or [None])[0]
        if not res or not res.get("timestamp"):
            raise ProviderError(f"yahoo: no data for {symbol}")
        q = res["indicators"]["quote"][0]
        adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        # The NYSE session filter is for US listings only. A Tel Aviv (.TA) or other foreign listing trades on its
        # own clock: filtering it by NYSE hours dropped every Tel Aviv bar before 16:30 Israel time, so the
        # Tel Aviv robot "saw" the open only at 16:30 and alerted hours late on the wrong stocks.
        tz = (res.get("meta") or {}).get("exchangeTimezoneName")
        us_hours = (tz in (None, "", "America/New_York")) and not symbol.upper().endswith(".TA")
        bars = []
        meta = res.get("meta") or {}
        last = len(res["timestamp"]) - 1
        for i, ts in enumerate(res["timestamp"]):
            t = datetime.fromtimestamp(ts, UTC)
            o, h, l, c, v = (q[k][i] for k in ("open", "high", "low", "close", "volume"))
            if timeframe == "1d":
                d = t.astimezone(cal.ET).date()
                if us_hours and not cal.is_trading_day(d):    # Tel Aviv trades on US holidays (e.g. Dec 25)
                    continue
                if c is None and i == last:
                    o, h, l, c, v = YahooProvider._close_from_meta(meta, d, o, h, l, v, us_hours)
                    fc = None if us_hours else YahooProvider._foreign_close(meta)
                    if c is None and fc and fc[0] == d:
                        c = fc[1]
                        h = max(x for x in (h, fc[2], c) if x is not None)
                        l = min(x for x in (l, fc[3], c) if x is not None)
                        o = o if o is not None else c
                        v = fc[4] or v
                t = _daily_stamp(d)
                if adj and adj[i] and c:
                    f = adj[i] / c
                    o, h, l, c = (None if x is None else x * f for x in (o, h, l, c))
            elif us_hours:
                et = t.astimezone(cal.ET)
                s = cal.session(et.date())
                if not s or not (s[0] <= et < s[1]):
                    continue
            b = _safe_bar(t, o, h, l, c, v)
            if b:
                bars.append(b)
        if timeframe == "1d" and not us_hours:            # the finished session is missing from the bars altogether
            fc = YahooProvider._foreign_close(meta)
            if fc and (not bars or cal.to_et(bars[-1].time).date() < fc[0]):
                hi = max(x for x in (fc[2], fc[1]) if x is not None)
                lo = min(x for x in (fc[3], fc[1]) if x is not None)
                b = _safe_bar(_daily_stamp(fc[0]), fc[1], hi, lo, fc[1], fc[4] or 0)
                if b:
                    bars.append(b)
        dedup = {b.time: b for b in bars}
        out = Series(symbol, timeframe, [dedup[k] for k in sorted(dedup)], source="yahoo",
                     adjusted=bool(adj) and timeframe == "1d")
        if timeframe == "1d":
            # finished trading days that Yahoo sent without a close (left out above); FallbackProvider can fill them
            # from another real source instead of the series silently skipping a day
            have = {cal.to_et(b.time).date() for b in out.bars}
            out.gaps = sorted({d for d in (datetime.fromtimestamp(ts, UTC).astimezone(cal.ET).date()
                                           for i, ts in enumerate(res["timestamp"]) if q["close"][i] is None)
                               if d not in have and (not us_hours or cal.is_trading_day(d))})
        return out


# ------------------------------------------------------------------ Alpha Vantage (free key, 25 req/day)
class AlphaVantageProvider(Provider):
    name = "alphavantage"
    needs_key = True
    supports_intraday = True

    def __init__(self, key: Optional[str] = None, http: Optional[HttpClient] = None):
        self.key = key or os.environ.get("ALPHAVANTAGE_API_KEY")
        self.http = http or HttpClient()

    def available(self):
        return bool(self.key)

    def _get(self, params: str) -> str:
        if not self.key:
            raise ProviderError("alphavantage: set ALPHAVANTAGE_API_KEY (free key)")
        try:
            text = self.http.get(f"https://www.alphavantage.co/query?{params}&datatype=csv&apikey={self.key}",
                                 ttl=3600).decode("utf-8-sig")
        except HttpError as e:
            raise ProviderError(f"alphavantage: {e}")
        if text.lstrip().startswith("{"):
            raise ProviderError(f"alphavantage: {text.strip()[:160]}")  # rate-limit / error notes come as JSON
        return text

    def daily(self, symbol, start, end):
        text = self._get(f"function=TIME_SERIES_DAILY&symbol={symbol.upper()}&outputsize=full")
        s = self.parse(symbol, text, "1d")
        return Series(symbol, "1d", [b for b in s.bars if start <= b.time.date() <= end], source=self.name)

    def intraday(self, symbol, interval="5m", days=30):
        iv = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "60m": "60min"}.get(interval)
        if not iv:
            raise ProviderError("alphavantage: bad interval")
        text = self._get(f"function=TIME_SERIES_INTRADAY&symbol={symbol.upper()}&interval={iv}&outputsize=full"
                         f"&extended_hours=false")
        return self.parse(symbol, text, interval)

    @staticmethod
    def parse(symbol: str, text: str, timeframe: str) -> Series:
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows or "timestamp" not in rows[0]:
            raise ProviderError(f"alphavantage: unexpected payload for {symbol}")
        bars = []
        step = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}.get(timeframe)
        for r in rows:
            ts = r["timestamp"]
            if timeframe == "1d":
                t = _daily_stamp(date.fromisoformat(ts[:10]))
            else:
                # AV intraday timestamps are US/Eastern, naive, and label the bar END -> convert to start
                t = datetime.fromisoformat(ts).replace(tzinfo=cal.ET) - timedelta(minutes=step)
                t = t.astimezone(cal.ET)
            b = _safe_bar(t, r["open"], r["high"], r["low"], r["close"], r["volume"])
            if b:
                bars.append(b)
        bars.sort(key=lambda b: b.time)
        return Series(symbol, timeframe, bars, source="alphavantage")


# ------------------------------------------------------------------ local CSV folder
class CsvDirProvider(Provider):
    """Reads <dir>/<SYMBOL>_<tf>.csv (or <SYMBOL>.csv for daily). Lets you use any exported data."""
    name = "csv"
    supports_intraday = True

    def __init__(self, folder: str, synthetic: bool = False):
        self.folder, self.synthetic = folder, synthetic

    def _path(self, symbol, tf):
        for name in (f"{symbol.upper()}_{tf}.csv", f"{symbol.upper()}.csv" if tf == "1d" else None):
            if name and os.path.exists(os.path.join(self.folder, name)):
                return os.path.join(self.folder, name)
        raise ProviderError(f"csv: no file for {symbol} {tf} in {self.folder}")

    def _meta(self, path):
        m = path + ".meta.json"
        if os.path.exists(m):
            with open(m, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def daily(self, symbol, start, end):
        p = self._path(symbol, "1d")
        meta = self._meta(p)
        bars = [b for b in load_csv(p) if start <= b.time.astimezone(cal.ET).date() <= end]
        return Series(symbol, "1d", bars, source=meta.get("source", f"csv:{os.path.basename(p)}"),
                      synthetic=meta.get("synthetic", self.synthetic))

    def intraday(self, symbol, interval="5m", days=30):
        p = self._path(symbol, interval)
        meta = self._meta(p)
        bars = load_csv(p)
        if bars and days:
            cutoff = bars[-1].time - timedelta(days=days * 1.5)
            bars = [b for b in bars if b.time >= cutoff]
        return Series(symbol, interval, bars, source=meta.get("source", f"csv:{os.path.basename(p)}"),
                      synthetic=meta.get("synthetic", self.synthetic))


def save_series(series: Series, folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{series.symbol}_{series.timeframe}.csv")
    write_csv(series.bars, path)
    with open(path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(dict(source=series.source, synthetic=series.synthetic, adjusted=series.adjusted,
                       saved_at=datetime.now(UTC).isoformat()), f)
    return path


# ------------------------------------------------------------------ synthetic (clearly labeled)
class SyntheticProvider(Provider):
    """Deterministic random-walk bars on real NYSE sessions. NOT MARKET DATA — synthetic=True.

    Path-independent: a given (seed, symbol, day) always yields the same bar no matter which
    window is requested, so incremental (paper) replays see consistent prices.
    """
    name = "synthetic"
    supports_intraday = True
    synthetic = True
    ANCHOR = date(2005, 1, 3)

    def __init__(self, seed: int = 0, drift: float = 0.0, vol: float = 0.02, start_price: Optional[float] = None):
        self.seed, self.drift, self.vol, self.start_price = seed, drift, vol, start_price
        self._cache: Dict[str, List[Bar]] = {}

    def _rng(self, symbol, tag):
        return random.Random(zlib.crc32(f"{self.seed}:{symbol.upper()}:{tag}".encode()))

    def _price0(self, symbol):
        return self.start_price or 20 + (zlib.crc32(symbol.upper().encode()) % 280)

    def _params(self, symbol):
        r = self._rng(symbol, "params")
        return self.vol * (0.6 + r.random()), 2e6 * (0.3 + r.random() * 3)

    def _daily_all(self, symbol: str, end: date) -> List[Bar]:
        sym = symbol.upper()
        bars = self._cache.get(sym, [])
        last_d = cal.to_et(bars[-1].time).date() if bars else None
        if last_d is not None and last_d >= end:
            return bars
        vol, base_v = self._params(sym)
        p = bars[-1].close if bars else self._price0(sym)
        d = cal.next_trading_day(last_d) if last_d else self.ANCHOR
        bars = list(bars)
        while d <= end:
            if cal.is_trading_day(d):
                rng = self._rng(sym, d.isoformat())
                o = p * math.exp(rng.gauss(0, vol * 0.3))
                c = o * math.exp(self.drift / 252 + rng.gauss(0, vol))
                h = max(o, c) * (1 + abs(rng.gauss(0, vol * 0.4)))
                l = min(o, c) * (1 - abs(rng.gauss(0, vol * 0.4)))
                v = base_v * rng.lognormvariate(0, 0.4) * (3 if rng.random() < 0.03 else 1)
                o2, c2 = round(o, 2), round(c, 2)
                bars.append(Bar(_daily_stamp(d), o2, max(round(h, 2), o2, c2), min(round(l, 2), o2, c2), c2, round(v)))
                p = c2
            d += timedelta(days=1)
        self._cache[sym] = bars
        return bars

    def daily(self, symbol, start, end):
        bars = [b for b in self._daily_all(symbol, end) if start <= cal.to_et(b.time).date() <= end]
        return Series(symbol, "1d", bars, source="synthetic", synthetic=True)

    def intraday(self, symbol, interval="5m", days=30, end: Optional[date] = None):
        step = int(interval.rstrip("m"))
        end = end or datetime.now(cal.ET).date()
        days_list, d = [], end
        while len(days_list) < days:
            if cal.is_trading_day(d):
                days_list.append(d)
            d -= timedelta(days=1)
        days_list.reverse()
        daily = {cal.to_et(b.time).date(): b for b in self._daily_all(symbol, end)}
        vol, base_v = self._params(symbol)
        bars = []
        for d in days_list:
            prev = daily.get(cal.prev_trading_day(d))
            p = prev.close if prev else self._price0(symbol)
            rng = self._rng(symbol, f"{d.isoformat()}:{step}")
            o_dt, c_dt = cal.session(d)
            n = int((c_dt - o_dt).total_seconds() // (60 * step))
            p *= math.exp(rng.gauss(0, vol * 0.3))
            sig = vol / math.sqrt(n)
            for k in range(n):
                t = o_dt + timedelta(minutes=step * k)
                u = k / max(1, n - 1)
                act = 1 + 1.5 * ((1 - u) ** 6 + u ** 8)   # U-shaped intraday activity
                o = p
                c = o * math.exp(rng.gauss(0, sig * act))
                h = max(o, c) * (1 + abs(rng.gauss(0, sig * act * 0.5)))
                l = min(o, c) * (1 - abs(rng.gauss(0, sig * act * 0.5)))
                v = base_v / n * act * rng.lognormvariate(0, 0.5)
                o2, c2 = round(o, 2), round(c, 2)
                bars.append(Bar(t, o2, max(round(h, 2), o2, c2), min(round(l, 2), o2, c2), c2, round(v)))
                p = c
        return Series(symbol, interval, bars, source="synthetic", synthetic=True)


# ------------------------------------------------------------------ fallback chain
class AlpacaProvider(Provider):
    """Alpaca market data (free account: all US exchanges with a 15-minute delay, minute history since 2016; IEX in
    real time). Same interface as the others, so an engine can switch provider without changes (audit 14.12, stage
    2). Available only when ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY are set. Read-only: market data host only."""
    name = "alpaca"
    needs_key = True
    supports_intraday = True
    TF = {"1m": ("1Min", 1), "5m": ("5Min", 5), "15m": ("15Min", 15), "30m": ("30Min", 30), "60m": ("1Hour", 60)}

    def __init__(self, data=None):
        from .alpaca import AlpacaData
        self.data = data or AlpacaData()

    def available(self) -> bool:
        return self.data.available

    def _series(self, symbol, tf, start, end, label):
        from .alpaca import AlpacaError
        try:
            result = self.data.bars([symbol.upper()], tf, start, end, feed="sip")
            got = result.get(symbol.upper()) or []
            if getattr(result, "feed", "sip") != "sip":
                raise ProviderError("alpaca: non-SIP data cannot be used as SIP")
        except AlpacaError as e:
            raise ProviderError(f"alpaca: {e}")
        if label == "1d":
            got = list({b.time.astimezone(cal.ET).date(): Bar(_daily_stamp(b.time.astimezone(cal.ET).date()), b.open, b.high, b.low,
                                                               b.close, b.volume) for b in got}.values())
        elif label != "1d":
            got = [b for b in got if (lambda s: s and s[0] <= b.time.astimezone(cal.ET) < s[1])(cal.session(b.time.astimezone(cal.ET).date()))]
        return Series(symbol, label, got, source="alpaca", adjusted=getattr(result, "adjustment", "split") != "raw")

    def daily(self, symbol, start, end):
        return self._series(symbol, "1Day", datetime.combine(start, time(0), UTC),
                            min(datetime.combine(end + timedelta(days=1), time(0), UTC),
                                datetime.now(UTC) - timedelta(minutes=16)), "1d")

    def intraday(self, symbol, interval="5m", days=30):
        if interval not in self.TF:
            raise ProviderError("alpaca: bad interval")
        now = datetime.now(UTC)
        # the free plan serves all-exchange data only up to 15 minutes ago
        return self._series(symbol, self.TF[interval][0], now - timedelta(days=days), now - timedelta(minutes=16), interval)


class FallbackProvider(Provider):
    """Try providers in order; remember which one answered and why others failed."""
    name = "fallback"
    supports_intraday = True

    def __init__(self, providers: Iterable[Provider], allow_synthetic: bool = False):
        self.providers = [p for p in providers if p.available()]
        if not allow_synthetic and any(p.synthetic for p in self.providers):
            raise ValueError("synthetic provider in a real-data chain; pass allow_synthetic=True explicitly")
        self.errors: Dict[str, List[str]] = {}
        self._hint: List[str] = []
        self._repair_src = None            # AlpacaProvider, made on first need (only when its keys are set)
        self._repair_cache: Dict[tuple, Dict[str, list]] = {}
        self._repair_lock = threading.Lock()
        self._repair_failed = set()
        self.repaired: Dict[str, List[str]] = {}

    def hint(self, symbols: Iterable[str]) -> None:
        """The symbols about to be fetched, so a missing-close repair asks Alpaca for all of them in a few batched
        requests instead of one request per symbol."""
        with self._repair_lock:
            self._hint = [x.upper() for x in symbols]
            # Empty results are only negative-cache entries for this scan.
            self._repair_failed.clear()
            for key, old in self._repair_cache.items():
                self._repair_cache[key] = {s: bars for s, bars in old.items() if bars}

    def _repair_bars(self, symbol: str, start: date, end: date) -> list:
        # Multiple scanner workers must not issue the same 200-symbol request.
        with self._repair_lock:
            return self._repair_bars_locked(symbol, start, end)

    def _repair_bars_locked(self, symbol: str, start: date, end: date) -> list:
        from .alpaca import AlpacaError
        if self._repair_src is None:
            try:
                ap = AlpacaProvider()
                self._repair_src = ap if ap.available() else False
            except Exception:
                self._repair_src = False
        if not self._repair_src:
            return []
        key = (start, end)
        got = self._repair_cache.setdefault(key, {})
        if symbol.upper() not in got and key not in self._repair_failed:
            batch = list(dict.fromkeys(x for x in [symbol.upper()] + self._hint if x not in got))[:200]
            limit = 32  # bound calls even if the vendor refuses an entire roster
            def acquire(part):
                nonlocal limit
                if not part or limit <= 0:
                    self._repair_failed.add(key)
                    return
                limit -= 1
                try:
                    rows = self._repair_src.data.bars(
                        part, "1Day", datetime.combine(start, time(0), UTC),
                        min(datetime.combine(end + timedelta(days=1), time(0), UTC),
                            datetime.now(UTC) - timedelta(minutes=16)))
                    if getattr(rows, "feed", "sip") != "sip":
                        raise AlpacaError("non-SIP repair response")
                except AlpacaError as exc:
                    refused = any(str(exc).startswith(code) for code in ("HTTP 400", "HTTP 404", "HTTP 422"))
                    if refused and len(part) > 1:
                        mid = len(part) // 2
                        acquire(part[:mid])
                        if key not in self._repair_failed:
                            acquire(part[mid:])
                    elif refused:
                        got[part[0]] = []
                    else:
                        # Plan, rate limit or transport errors are not invalid tickers.
                        self._repair_failed.add(key)
                    return
                except Exception:
                    self._repair_failed.add(key)
                    return
                for x in part:
                    got[x] = rows.get(x) or []
            acquire(batch)
        return got.get(symbol.upper(), [])

    def _fill_gaps(self, s: Series) -> Series:
        """Fill finished days that the answering provider sent without a close (23.12.2026: Yahoo, for the whole
        22.12 session) from Alpaca's consolidated daily bars. A filled day must sit next to a day both sources have,
        whose closes agree within 2%, so a different price basis (split, other listing) is never stitched in."""
        gaps = getattr(s, "gaps", None)
        if not gaps or s.timeframe != "1d" or not s.bars:
            return s
        ref_day = max((cal.to_et(b.time).date() for b in s.bars if cal.to_et(b.time).date() < gaps[0]), default=None)
        if ref_day is None:
            return s
        alp = {b.time.astimezone(cal.ET).date(): b for b in self._repair_bars(s.symbol, ref_day, gaps[-1])}
        ref = next(b for b in s.bars if cal.to_et(b.time).date() == ref_day)
        if ref_day not in alp or not ref.close or abs(alp[ref_day].close / ref.close - 1) > 0.02:
            return s
        add = [Bar(_daily_stamp(d), alp[d].open, alp[d].high, alp[d].low, alp[d].close, alp[d].volume)
               for d in gaps if d in alp]
        if not add:
            return s
        self.repaired[s.symbol] = [b.time.date().isoformat() for b in add]
        bars = sorted(s.bars + add, key=lambda b: b.time)
        out = Series(s.symbol, s.timeframe, bars, source=s.source + "+alpaca", synthetic=s.synthetic,
                     adjusted=s.adjusted)
        out.gaps = [d for d in gaps if d not in alp]
        return out

    def _try(self, fn_name, symbol, *args):
        errs = []
        for p in self.providers:
            if fn_name == "intraday" and not p.supports_intraday:
                continue
            try:
                s = getattr(p, fn_name)(symbol, *args)
                if len(s.bars) == 0:
                    raise ProviderError(f"{p.name}: empty")
                if errs:
                    self.errors[symbol] = errs
                return s
            except ProviderError as e:
                errs.append(str(e))
        self.errors[symbol] = errs
        raise ProviderError(f"all providers failed for {symbol}: " + " | ".join(errs))

    def daily(self, symbol, start, end):
        return self._fill_gaps(self._try("daily", symbol, start, end))

    def intraday(self, symbol, interval="5m", days=30):
        return self._try("intraday", symbol, interval, days)


def build_chain(names: List[str], http: Optional[HttpClient] = None, csv_dir: Optional[str] = None,
                allow_synthetic: bool = False) -> FallbackProvider:
    reg = {
        "stooq": lambda: StooqProvider(http),
        "yahoo": lambda: YahooProvider(http),
        "alphavantage": lambda: AlphaVantageProvider(http=http),
        "csv": lambda: CsvDirProvider(csv_dir or "data"),
        "alpaca": lambda: AlpacaProvider(),
        "synthetic": lambda: SyntheticProvider(),
    }
    unknown = [n for n in names if n not in reg]
    if unknown:
        raise ValueError(f"unknown providers {unknown}; choose {sorted(reg)}")
    return FallbackProvider([reg[n]() for n in names], allow_synthetic=allow_synthetic)
