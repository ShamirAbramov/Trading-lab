"""Opt-in Alpaca market-data adapter for the candlestick research engine [DOT].

No broker/order API, secrets logging, network access on import, or implicit feed
fallback. Unlike the legacy archive provider, this uses the official alpaca-py
SDK and deliberately requests raw minute bars. REST and streaming share the
same complete-bucket, start-time-indexed aggregation contract.

A closed candle is not necessarily a finalized candle: Alpaca can revise minute
bars after the minute boundary. The default publication watermark is the candle
close plus 60 seconds (plus 15 minutes only for explicit delayed SIP). Updates
received before that watermark replace pending minutes; published outputs are
immutable. A caller must run the watermark timer even during quiet periods.
REST history is a subsequently retrieved snapshot, not point-in-time receipt
history; it cannot reproduce the original revision/latency path.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from tradinglab.core import calendar as exchange_calendar
from tradinglab.data.alpaca import alpaca_symbol

OHLCV = ("open", "high", "low", "close", "volume")
MINUTE = pd.Timedelta(minutes=1)
FRAMES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
STOCK_FEEDS = {"iex", "sip", "delayed_sip"}
DEFAULT_GRACE_SECONDS = 60


class DataIntegrityError(ValueError):
    """Malformed or contradictory market data must not generate a signal."""


class MarketDataUnavailable(RuntimeError):
    """The chosen feed/SDK could not provide data; never silently substitute."""


def _asset(value: str) -> str:
    if not isinstance(value, str) or value not in ("EQUITY", "CRYPTO"):
        raise ValueError("asset_class must be EQUITY or CRYPTO")
    return value


def normalize_symbol(symbol: str, asset_class: str) -> str:
    """Normalize known equity class-share spelling; require explicit crypto slash.

    This checks formatting, not exchange membership, eligibility or tradability.
    Crypto symbols intentionally cannot be guessed from concatenated strings.
    """
    asset_class = _asset(asset_class)
    if not isinstance(symbol, str):
        raise ValueError("symbol must be a string")
    sym = symbol.strip().upper()
    if asset_class == "EQUITY":
        sym = alpaca_symbol(sym)
        if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:\.[A-Z0-9]+)?", sym):
            raise ValueError("invalid equity symbol")
    elif not re.fullmatch(r"[A-Z0-9]+/[A-Z0-9]+", sym) or sym.split("/")[0] == sym.split("/")[1]:
        raise ValueError("crypto requires an explicit BASE/QUOTE symbol")
    return sym


def _symbols(symbols: Iterable[str] | str, asset_class: str) -> list[str]:
    if isinstance(symbols, str):
        symbols = [symbols]
    result = list(dict.fromkeys(normalize_symbol(s, asset_class) for s in symbols))
    if not result:
        raise ValueError("request at least one explicit symbol")
    return result


def _utc(value: Any, name: str) -> pd.Timestamp:
    # Numeric timestamps are ambiguous (seconds vs ns), and timezone-naive
    # timestamps could silently shift the market/session boundary.
    if isinstance(value, (int, float)) or value is None:
        raise DataIntegrityError(f"{name} must be a timezone-aware timestamp")
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError):
        raise DataIntegrityError(f"invalid {name}") from None
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise DataIntegrityError(f"{name} must be timezone-aware")
    return stamp.tz_convert("UTC")


def normalize_timeframe(timeframe: str) -> str:
    if not isinstance(timeframe, str):
        raise ValueError("unsupported timeframe; choose 1m, 5m, 15m or 1h")
    key = timeframe.lower()
    if key not in FRAMES:
        raise ValueError("unsupported timeframe; choose 1m, 5m, 15m or 1h")
    return key


def _duration(timeframe: str) -> pd.Timedelta:
    return pd.Timedelta(minutes=FRAMES[normalize_timeframe(timeframe)])


def _grace(seconds: int | float) -> pd.Timedelta:
    # Permit an explicit zero-grace first-closed-bar policy; don't permit a
    # negative watermark or non-finite values that would leak an open candle.
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("revision grace must be finite and non-negative")
    return pd.Timedelta(seconds=seconds)


def _feed(asset_class: str, equity_feed: str | None) -> str:
    if _asset(asset_class) == "CRYPTO":
        # Official SDK CryptoFeed.US (Alpaca US venue). Do not confuse with
        # Binance archive bars or cross-exchange volume.
        return "us"
    if equity_feed not in STOCK_FEEDS:
        raise ValueError("explicit equity_feed required: sip, iex or delayed_sip")
    return equity_feed


def _delay(feed: str) -> pd.Timedelta:
    return pd.Timedelta(minutes=15) if feed == "delayed_sip" else pd.Timedelta(0)


def _session_bounds(stamp: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    date = stamp.tz_convert("America/New_York").date()
    session = exchange_calendar.session(date)
    if session is None:
        return None
    return tuple(pd.Timestamp(s).tz_convert("UTC") for s in session)


def _bucket_start(stamp: pd.Timestamp, asset_class: str,
                  timeframe: str) -> pd.Timestamp | None:
    duration = _duration(timeframe)
    if asset_class == "CRYPTO":
        return stamp.floor(duration)
    bounds = _session_bounds(stamp)
    if bounds is None:
        return None
    start, end = bounds
    if stamp < start or stamp >= end:
        return None
    bucket = start + ((stamp - start) // duration) * duration
    # 390-minute equity RTH produces 6 completed 1H candles, not a 30-min
    # candle mislabeled 1H; similarly discard the last half-day remainder.
    return bucket if bucket + duration <= end else None


def expected_buckets(start: Any, end: Any, asset_class: str, timeframe: str) -> pd.DatetimeIndex:
    """Buckets wholly contained in [start, end), respecting regular sessions.

    A missing bucket is absent data (may be no eligible trades or a feed gap),
    not zero-volume data fabricated by the adapter.
    """
    start, end = _utc(start, "start"), _utc(end, "end")
    asset_class = _asset(asset_class)
    dur = _duration(timeframe)
    empty = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    if end - start < dur:
        return empty
    if asset_class == "CRYPTO":
        first = start.ceil(dur)
        if first + dur > end:
            return empty
        return pd.date_range(first, end - dur, freq=dur, name="timestamp")
    parts = []
    day0 = start.tz_convert("America/New_York").date()
    day1 = end.tz_convert("America/New_York").date()
    for day in exchange_calendar.trading_days(day0, day1):
        left, right = (pd.Timestamp(t).tz_convert("UTC") for t in exchange_calendar.session(day))
        if right - left < dur:
            continue
        grid = pd.date_range(left, right - dur, freq=dur)
        grid = grid[(grid >= start) & (grid + dur <= end)]
        if len(grid):
            parts.append(grid)
    return empty.append(parts).rename("timestamp") if parts else empty


@dataclass(frozen=True)
class MinuteBar:
    symbol: str
    timestamp: pd.Timestamp  # opening timestamp, never receipt time
    open: float
    high: float
    low: float
    close: float
    volume: float

    def values(self) -> tuple[float, ...]:
        return (self.open, self.high, self.low, self.close, self.volume)


_ALIASES = dict(symbol="S", timestamp="t", open="o", high="h", low="l", close="c", volume="v")


def _field(raw: Any, field: str) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(field, raw.get(_ALIASES[field]))
    return getattr(raw, field, None)


def _parse_minute(raw: Any, asset_class: str, symbol_hint: str | None = None) -> MinuteBar:
    try:
        symbol = normalize_symbol(_field(raw, "symbol") or symbol_hint, asset_class)
        if symbol_hint is not None and symbol != normalize_symbol(symbol_hint, asset_class):
            raise DataIntegrityError("symbol differs from response key")
        stamp = _utc(_field(raw, "timestamp"), "bar timestamp")
        if stamp != stamp.floor("min"):
            raise DataIntegrityError("minute timestamp is not aligned to a minute opening")
        inputs = [_field(raw, key) for key in OHLCV]
        if any(isinstance(v, bool) for v in inputs):
            raise DataIntegrityError("boolean is not a price or volume")
        o, h, l, c, v = map(float, inputs)
        if not all(math.isfinite(x) for x in (o, h, l, c, v)):
            raise DataIntegrityError("non-finite OHLCV")
        if min(o, h, l, c) <= 0 or v < 0 or not l <= min(o, c) <= max(o, c) <= h:
            raise DataIntegrityError("invalid OHLCV geometry or volume")
        return MinuteBar(symbol, stamp, o, h, l, c, v)
    except DataIntegrityError:
        raise
    except (ValueError, TypeError, OverflowError):
        raise DataIntegrityError("malformed market-data minute") from None


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=list(OHLCV), dtype=float,
                        index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))


def _aggregate(minutes: Iterable[MinuteBar], asset_class: str, timeframe: str) -> pd.DataFrame:
    """Deduplicate exactly matching minutes, reject contradictory duplicates.

    Group starts are exchange-session aligned; no partial buckets and no
    forward-fill of absent price/volume records.
    """
    unique: dict[pd.Timestamp, MinuteBar] = {}
    for bar in minutes:
        old = unique.get(bar.timestamp)
        if old is not None and old != bar:
            raise DataIntegrityError("conflicting duplicate minute in historical snapshot")
        unique[bar.timestamp] = bar
    if not unique:
        return _empty_frame()
    records = sorted(unique.values(), key=lambda r: r.timestamp)
    frame = pd.DataFrame([r.values() for r in records], columns=OHLCV,
                         index=pd.DatetimeIndex([r.timestamp for r in records], name="timestamp"))
    # Vectorized bucket assignment by session rather than per minute.
    dur = _duration(timeframe)
    if asset_class == "CRYPTO":
        keys = frame.index.floor(dur)
    else:
        keys = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        local_dates = frame.index.tz_convert("America/New_York").date
        for day in dict.fromkeys(local_dates):
            sess = exchange_calendar.session(day)
            if sess is None:
                continue
            left, right = (pd.Timestamp(t).tz_convert("UTC") for t in sess)
            ix = frame.index[(local_dates == day) & (frame.index >= left) & (frame.index < right)]
            bucket = left + ((ix - left) // dur) * dur
            ok = bucket + dur <= right
            keys.loc[ix[ok]] = bucket[ok]
    grouped = frame.groupby(keys, sort=True)
    agg = grouped.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                      close=("close", "last"), volume=("volume", "sum"))
    # Minutes are aligned and deduped, so N distinct rows inside an N-minute
    # bucket prove all expected minute timestamps were observed.
    result = agg.loc[grouped.size() == FRAMES[timeframe]].copy()
    if result.empty:
        return _empty_frame()
    result.index = pd.DatetimeIndex(result.index, tz="UTC", name="timestamp")
    if not all(math.isfinite(float(v)) for v in result["volume"]):
        raise DataIntegrityError("aggregate volume overflow")
    return result.astype(float)


def _metadata(frame: pd.DataFrame, *, symbol: str, asset_class: str, timeframe: str,
              feed: str, source: str, as_of: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    frame.attrs.update(symbol=symbol, asset_class=asset_class, timeframe=timeframe, feed=feed,
                       price_basis="raw" if asset_class == "EQUITY" else "alpaca_us_trade_or_quote_midpoint",
                       data_source=source, observed_as_of=as_of.isoformat(), closed_through=cutoff.isoformat(),
                       point_in_time_receipt_history=False, delayed=feed == "delayed_sip",
                       market_scope="IEX_ONLY" if feed == "iex" else "US_CONSOLIDATED" if asset_class == "EQUITY" else "ALPACA_US_CRYPTO",
                       session="REGULAR_XNYS" if asset_class == "EQUITY" else "UTC_24_7",
                       is_simulated_fill=False, trading_enabled=False)
    return frame


@dataclass(frozen=True)
class WarmupResult:
    bars: dict[str, pd.DataFrame]
    reasons: dict[str, tuple[str, ...]]

    @property
    def ready(self) -> bool:
        return bool(self.reasons) and all(not reason for reason in self.reasons.values())

    def is_ready(self, symbol: str) -> bool:
        return symbol in self.reasons and not self.reasons[symbol]


class AlpacaBarDataClient:
    """Read-only market-data constructor; clients can be injected in unit tests.

    Stock feed is explicit, not the SDK's IEX default. Historical delayed SIP
    maps to the documented historical `sip` endpoint and is time-capped, rather
    than passing unsupported `delayed_sip` as a historical feed.
    """
    def __init__(self, *, stock_feed: str | None = None, api_key: str | None = None,
                 secret_key: str | None = None, stock_client: Any = None,
                 crypto_client: Any = None, revision_grace_seconds: int | float = DEFAULT_GRACE_SECONDS):
        if stock_feed is not None:
            _feed("EQUITY", stock_feed)
        self.stock_feed = stock_feed
        self._api_key = api_key
        self._secret_key = secret_key
        self._stock_client = stock_client
        self._crypto_client = crypto_client
        self._grace = _grace(revision_grace_seconds)

    def _credentials(self, required: bool) -> tuple[str | None, str | None]:
        key = self._api_key if self._api_key is not None else os.environ.get("ALPACA_API_KEY_ID")
        secret = self._secret_key if self._secret_key is not None else os.environ.get("ALPACA_API_SECRET_KEY")
        if bool(key) != bool(secret) or (required and not key):
            raise MarketDataUnavailable("Alpaca credentials unavailable or incomplete")
        return key or None, secret or None

    @staticmethod
    def _sdk() -> Any:
        # Optional dependency kept off the production scanner import path.
        try:
            from alpaca.data import StockHistoricalDataClient, CryptoHistoricalDataClient
            from alpaca.data.enums import Adjustment, DataFeed, CryptoFeed
            from alpaca.data.requests import StockBarsRequest, CryptoBarsRequest
            from alpaca.data.timeframe import TimeFrame
            from alpaca.data.live import StockDataStream, CryptoDataStream
        except ImportError:
            raise MarketDataUnavailable("install the optional alpaca-py SDK for this research adapter") from None
        import types
        return types.SimpleNamespace(**{k: v for k, v in locals().items() if k != "types"})

    def historical(self, symbols: Iterable[str] | str, asset_class: str, timeframe: str,
                   start: Any, end: Any, as_of: Any) -> dict[str, pd.DataFrame]:
        """Obtain complete candles; no trading, no latest/incomplete-bar leakage.

        There is deliberately no fixed API limit (SDK follows pagination).
        Historical retrieval is a later snapshot with potential provider revisions;
        this establishes bar-time causality, not receipt-time/PIT fidelity.
        """
        asset_class, timeframe = _asset(asset_class), normalize_timeframe(timeframe)
        syms = _symbols(symbols, asset_class)
        start, end, as_of = _utc(start, "start"), _utc(end, "end"), _utc(as_of, "as_of")
        if end <= start:
            raise ValueError("end must be after start")
        feed = _feed(asset_class, self.stock_feed)
        cutoff = min(end, as_of - self._grace - _delay(feed))
        expected = expected_buckets(start, cutoff, asset_class, timeframe)
        bars: dict[str, list[MinuteBar]] = {s: [] for s in syms}
        if len(expected):
            sdk = self._sdk()
            # Endpoint end is inclusive; use the last minute OPEN that is
            # needed, never the next incomplete minute at the boundary.
            request_start = expected[0]
            request_end = expected[-1] + _duration(timeframe) - MINUTE
            params = dict(symbol_or_symbols=syms, timeframe=sdk.TimeFrame.Minute,
                          start=request_start.to_pydatetime(), end=request_end.to_pydatetime())
            try:
                if asset_class == "EQUITY":
                    client = self._stock_client
                    if client is None:
                        key, secret = self._credentials(True)
                        client = self._stock_client = sdk.StockHistoricalDataClient(key, secret)
                    req = sdk.StockBarsRequest(**params, feed=sdk.DataFeed("sip" if feed == "delayed_sip" else feed),
                                               adjustment=sdk.Adjustment.RAW, asof="-")
                    response = client.get_stock_bars(req)
                else:
                    client = self._crypto_client
                    if client is None:
                        key, secret = self._credentials(False)
                        client = self._crypto_client = sdk.CryptoHistoricalDataClient(key, secret)
                    req = sdk.CryptoBarsRequest(**params)
                    response = client.get_crypto_bars(req, feed=sdk.CryptoFeed.US)
            except MarketDataUnavailable:
                raise
            except Exception as e:
                # SDK error messages can include URL/account/request details.
                # Do not print them or expose key-bearing exception chains.
                raise MarketDataUnavailable(f"Alpaca {asset_class} feed={feed} request failed ({type(e).__name__}); no fallback") from None
            data = getattr(response, "data", None)
            if not isinstance(data, Mapping):
                raise DataIntegrityError("SDK response lacks a BarSet.data mapping")
            for raw_symbol, raw_rows in data.items():
                symbol = normalize_symbol(raw_symbol, asset_class)
                if symbol not in bars:
                    raise DataIntegrityError("unexpected symbol in BarSet")
                for raw in raw_rows:
                    # Ignore data outside the requested and closed window before
                    # accessing OHLCV, even if the endpoint gave extra records.
                    stamp = _utc(_field(raw, "timestamp"), "bar timestamp")
                    if stamp < request_start or stamp > request_end or stamp + MINUTE > cutoff:
                        continue
                    bars[symbol].append(_parse_minute(raw, asset_class, symbol))
        results = {}
        for symbol, values in bars.items():
            frame = _aggregate(values, asset_class, timeframe)
            frame = frame.loc[frame.index.isin(expected)].copy()
            _metadata(frame, symbol=symbol, asset_class=asset_class, timeframe=timeframe, feed=feed,
                      source="ALPACA_REST_SNAPSHOT", as_of=as_of, cutoff=cutoff)
            frame.attrs.update(expected_buckets=len(expected), observed_buckets=len(frame),
                               missing_buckets=len(expected) - len(frame),
                               historical_feed="sip" if feed == "delayed_sip" else feed,
                               revision_grace_seconds=self._grace.total_seconds(),
                               missing_data_policy="omit_unknown_no_fill", symbol_mapping="disabled" if asset_class == "EQUITY" else "explicit_pair")
            results[symbol] = frame
        return results

    def warmup(self, symbols: Iterable[str] | str, asset_class: str, timeframe: str,
               as_of: Any, *, min_bars: int = 100, prior_equity_sessions: int = 20) -> WarmupResult:
        """Require complete lookback instead of mistaking 100 bars for 20 sessions.

        For equities request at least 20 *complete preceding* XNYS sessions
        (more if needed for indicators, e.g. hourly candles). Missing minutes
        do not silently become zero-volume matches. Crypto needs a consecutive
        lookback. A caller uses the ready gate before enabling signal evaluation.
        """
        asset_class, timeframe = _asset(asset_class), normalize_timeframe(timeframe)
        syms, as_of = _symbols(symbols, asset_class), _utc(as_of, "as_of")
        if isinstance(min_bars, bool) or not isinstance(min_bars, int) or min_bars < 100:
            raise ValueError("warmup requires at least 100 bars")
        if isinstance(prior_equity_sessions, bool) or not isinstance(prior_equity_sessions, int) or prior_equity_sessions < 20:
            raise ValueError("equity RVOL warmup requires at least 20 prior sessions")
        cutoff = as_of - self._grace - _delay(_feed(asset_class, self.stock_feed))
        if asset_class == "CRYPTO":
            end = cutoff.floor(_duration(timeframe))
            start = end - min_bars * _duration(timeframe)
        else:
            # Use the as_of local calendar date, not the delayed feed cutoff's
            # date; the last 20 completed sessions are required before today.
            today = as_of.tz_convert("America/New_York").date()
            day = today
            count, n = 0, 0
            while n < prior_equity_sessions or count < min_bars:
                day = exchange_calendar.prev_trading_day(day)
                left, right = exchange_calendar.session(day)
                count += int((pd.Timestamp(right) - pd.Timestamp(left)) // _duration(timeframe))
                n += 1
            start = pd.Timestamp(exchange_calendar.session(day)[0]).tz_convert("UTC")
            end = as_of
        frames = self.historical(syms, asset_class, timeframe, start, end, as_of)
        expected = expected_buckets(start, cutoff, asset_class, timeframe)
        reasons = {}
        for symbol, frame in frames.items():
            failures = []
            if len(frame) < min_bars:
                failures.append("INSUFFICIENT_CLOSED_BARS")
            if len(expected.difference(frame.index)):
                failures.append("MISSING_EXPECTED_BUCKETS")
            frame.attrs.update(warmup_ready=not failures, warmup_reasons=tuple(failures),
                               warmup_min_bars=min_bars,
                               warmup_prior_equity_sessions=prior_equity_sessions if asset_class == "EQUITY" else None)
            reasons[symbol] = tuple(failures)
        return WarmupResult(frames, reasons)

    def new_stream_buffer(self, symbols: Iterable[str] | str,
                          asset_class: str, timeframe: str) -> ClosedBarBuffer:
        return ClosedBarBuffer(symbols, asset_class, timeframe, stock_feed=self.stock_feed,
                               revision_grace_seconds=self._grace.total_seconds())

    def build_stream(self, buffer: ClosedBarBuffer) -> Any:
        """Construct and register SDK streams, but never start the connection.

        Credentials/entitlement are checked by the eventual SDK connection;
        this module never calls `run`, places orders or activates a strategy.
        """
        if buffer.feed != _feed(buffer.asset_class, self.stock_feed):
            raise ValueError("stream buffer feed differs from historical adapter")
        sdk = self._sdk()
        key, secret = self._credentials(True)
        try:
            if buffer.asset_class == "EQUITY":
                stream = sdk.StockDataStream(key, secret, feed=sdk.DataFeed(buffer.feed))
            else:
                stream = sdk.CryptoDataStream(key, secret, feed=sdk.CryptoFeed.US)
            bind_stream(stream, buffer)
            return stream
        except Exception as e:
            raise MarketDataUnavailable(f"Alpaca stream construction failed ({type(e).__name__}); no fallback") from None


class ClosedBarBuffer:
    """A minute-stream watermark/aggregation state machine (no broker actions).

    In-memory pending minutes are isolated by symbol and bucket. Once advanced
    past a bucket's close+grace, that bucket is sealed permanently, even if
    incomplete. Later broker corrections are counted, not turned into new
    signals. This object must be driven by one event loop; persistent signal
    deduplication and reconnect backfill belong to the orchestration layer.
    """
    def __init__(self, symbols: Iterable[str] | str, asset_class: str, timeframe: str,
                 *, stock_feed: str | None = None,
                 revision_grace_seconds: int | float = DEFAULT_GRACE_SECONDS):
        self.asset_class = _asset(asset_class)
        self.timeframe = normalize_timeframe(timeframe)
        self.symbols = tuple(_symbols(symbols, self.asset_class))
        self.feed = _feed(self.asset_class, stock_feed)
        self._grace = _grace(revision_grace_seconds)
        self._pending: dict[tuple[str, pd.Timestamp], dict[pd.Timestamp, tuple[MinuteBar, bool, pd.Timestamp]]] = defaultdict(dict)
        self._watermark: pd.Timestamp | None = None
        self._last_received: pd.Timestamp | None = None
        self._poisoned = False
        self.diagnostics: Counter[str] = Counter()

    def ingest(self, raw: Any, received_at: Any, *, updated: bool = False) -> bool:
        """Ingest original/revised minute bar with caller's actual receipt time.

        Returns False for intentionally excluded bars (outside RTH, late update,
        duplicate or obsolete original). Unexpected data fails closed.
        """
        if self._poisoned:
            raise DataIntegrityError("buffer quarantined; discard and re-warm")
        bar = _parse_minute(raw, self.asset_class)
        receipt = _utc(received_at, "received_at")
        if bar.symbol not in self.symbols:
            raise DataIntegrityError("unexpected symbol from stream")
        if bar.timestamp + MINUTE + _delay(self.feed) > receipt:
            raise DataIntegrityError("minute is not closed/available at receipt time")
        if self._last_received is not None and receipt < self._last_received:
            raise DataIntegrityError("stream receipt clock moved backwards")
        if self._watermark is not None and receipt < self._watermark:
            raise DataIntegrityError("stream event received before existing watermark observation")
        self._last_received = receipt
        bucket = _bucket_start(bar.timestamp, self.asset_class, self.timeframe)
        if bucket is None:
            self.diagnostics["outside_complete_session_bucket"] += 1
            return False
        deadline = bucket + _duration(self.timeframe) + self._grace + _delay(self.feed)
        if ((self._watermark is not None and deadline <= self._watermark) or receipt > deadline):
            self.diagnostics["late_or_sealed_minute"] += 1
            return False
        pending = self._pending[(bar.symbol, bucket)]
        old = pending.get(bar.timestamp)
        if old is not None:
            prior, prior_updated, _ = old
            if not updated and prior_updated:
                self.diagnostics["obsolete_original"] += 1
                return False
            if prior == bar:
                # Keep revision precedence even when values match.
                if updated and not prior_updated:
                    pending[bar.timestamp] = (bar, True, receipt)
                self.diagnostics["duplicate_minute"] += 1
                return False
            if not updated:
                # Two inconsistent originals have no authoritative ordering.
                # Remove the entire bucket so corrupted data cannot generate a
                # signal. An explicit later update must not resurrect it.
                self._pending.clear()
                self._poisoned = True
                raise DataIntegrityError("conflicting original stream minutes; discard buffer and re-warm")
            self.diagnostics["applied_revision"] += 1
        pending[bar.timestamp] = (bar, updated, receipt)
        return True

    def advance(self, as_of: Any) -> dict[str, pd.DataFrame]:
        """Emit new complete closed buckets once and seal incomplete ones.

        Use actual observation time, including periodic timer ticks when no
        trade messages arrive. Empty frames carry provenance and watermark.
        """
        if self._poisoned:
            raise DataIntegrityError("buffer quarantined; discard and re-warm")
        now = _utc(as_of, "as_of")
        if ((self._watermark is not None and now < self._watermark) or
                (self._last_received is not None and now < self._last_received)):
            raise DataIntegrityError("watermark cannot move before an observation already received")
        self._watermark = now
        cutoff = now - self._grace - _delay(self.feed)
        out: dict[str, list[MinuteBar]] = {s: [] for s in self.symbols}
        due = [key for key in self._pending if key[1] + _duration(self.timeframe) <= cutoff]
        for symbol, bucket in sorted(due):
            pending = self._pending.pop((symbol, bucket))
            expected = pd.date_range(bucket, periods=FRAMES[self.timeframe], freq="min")
            if set(pending) != set(expected):
                self.diagnostics["incomplete_bucket"] += 1
                continue
            out[symbol].extend(item[0] for item in pending.values())
        result = {}
        for symbol, minutes in out.items():
            frame = _aggregate(minutes, self.asset_class, self.timeframe)
            _metadata(frame, symbol=symbol, asset_class=self.asset_class, timeframe=self.timeframe,
                      feed=self.feed, source="ALPACA_STREAM_OBSERVED", as_of=now, cutoff=cutoff)
            frame.attrs.update(revision_grace_seconds=self._grace.total_seconds(),
                               diagnostics=dict(self.diagnostics), missing_data_policy="omit_unknown_no_fill")
            result[symbol] = frame
        return result


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def bind_stream(stream: Any, buffer: ClosedBarBuffer, *, clock: Callable[[], Any] = utc_now) -> None:
    """Register SDK async minute and updated-minute handlers. No network run."""
    if not callable(getattr(stream, "subscribe_bars", None)) or not callable(getattr(stream, "subscribe_updated_bars", None)):
        raise MarketDataUnavailable("SDK stream must support original and updated minute bars")

    async def on_bar(raw: Any) -> None:
        buffer.ingest(raw, clock(), updated=False)

    async def on_updated_bar(raw: Any) -> None:
        buffer.ingest(raw, clock(), updated=True)

    stream.subscribe_bars(on_bar, *buffer.symbols)
    stream.subscribe_updated_bars(on_updated_bar, *buffer.symbols)


async def run_watermark_timer(buffer: ClosedBarBuffer,
                              on_bars: Callable[[dict[str, pd.DataFrame]], Awaitable[None]],
                              *, clock: Callable[[], Any] = utc_now,
                              poll_seconds: float = 1.0) -> None:
    """Optional caller-managed coroutine on the same loop as SDK callbacks.

    A caller can cancel this task on shutdown. It does NOT run a websocket,
    create a broker request or automatically turn raw bars into orders.
    """
    if isinstance(poll_seconds, bool) or not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    while True:
        batch = buffer.advance(clock())
        if any(not frame.empty for frame in batch.values()):
            await on_bars(batch)
        await asyncio.sleep(poll_seconds)
