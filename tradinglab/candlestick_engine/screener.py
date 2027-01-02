"""[DOT] Opt-in dynamic, causal universe screening; never place orders or run streams.

The caller supplies timestamped, feed-consistent evidence; SDK asset discovery
is read-only. Screen decisions are WATCH_ONLY and are not executable signals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Any, Iterable, Mapping

import math
import pandas as pd

from tradinglab.core import calendar
from .data_client import normalize_symbol, OHLCV, MarketDataUnavailable, AlpacaBarDataClient, _parse_minute
from .features import _validated


def _utc(x):
    t = pd.Timestamp(x)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("timezone-aware timestamp required")
    return t.tz_convert("UTC")


def _value(x, key):
    return x.get(key) if isinstance(x, Mapping) else getattr(x, key, None)


def _enum(x):
    return getattr(x, "value", x)


@dataclass(frozen=True)
class AssetSnapshot:
    records: tuple[Any, ...]
    observed_at: pd.Timestamp
    asset_class: str
    source: str = "ALPACA_CURRENT_ASSET_SNAPSHOT"

    def __post_init__(self):
        object.__setattr__(self, "observed_at", _utc(self.observed_at))
        if self.asset_class not in ("EQUITY", "CRYPTO"):
            raise ValueError("invalid asset class")


def _asset_sdk():
    try:
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
    except ImportError:
        raise MarketDataUnavailable("install optional alpaca-py") from None
    return AssetClass, AssetStatus, GetAssetsRequest


def discover_assets(client: Any, asset_class: str, *, clock=lambda: datetime.now(timezone.utc)) -> AssetSnapshot:
    """Get the current active list, not historical universe membership."""
    if asset_class not in ("EQUITY", "CRYPTO"):
        raise ValueError("invalid asset class")
    classes, statuses, request = _asset_sdk()
    try:
        rows = client.get_all_assets(request(asset_class=classes.US_EQUITY if asset_class=="EQUITY" else classes.CRYPTO,
                                            status=statuses.ACTIVE))
    except Exception as e:
        raise MarketDataUnavailable(f"Alpaca assets request failed ({type(e).__name__})") from None
    if not isinstance(rows, (list, tuple)):
        raise MarketDataUnavailable("SDK asset response must be a sequence")
    return AssetSnapshot(tuple(rows), clock(), asset_class)


@dataclass(frozen=True)
class ScreenerConfig:
    # A plan-specific capacity MUST be supplied; there is no guessed entitlement.
    subscription_capacity: int
    max_equities: int = 50
    max_crypto: int = 50
    require_fractionable: bool = False
    require_shortable: bool = False
    min_equity_price: float = 10.
    max_equity_price: float = 500.
    min_equity_adv: float = 20_000_000.
    min_equity_atr_pct: float = 1.5
    min_equity_gap_pct: float = 1.5
    min_equity_premarket_rvol: float = 1.5
    min_crypto_turnover: float = 10_000_000.
    min_crypto_atr_pct: float = 2.

    def __post_init__(self):
        for n in (self.subscription_capacity, self.max_equities, self.max_crypto):
            if isinstance(n, bool) or not isinstance(n, int) or n<1:
                raise ValueError("capacities must be positive integers")
        if self.max_equities > 50:
            raise ValueError("equity candidate cap may not exceed 50")
        for x in (self.min_equity_price,self.max_equity_price,self.min_equity_adv,
                  self.min_equity_atr_pct,self.min_equity_gap_pct,self.min_equity_premarket_rvol,
                  self.min_crypto_turnover,self.min_crypto_atr_pct):
            if not math.isfinite(x) or x<=0:
                raise ValueError("thresholds must be positive and finite")
        if self.min_equity_price > self.max_equity_price:
            raise ValueError("price range invalid")


@dataclass(frozen=True)
class Evidence:
    """Single symbol's immutable snapshots.

    Daily equity bars must be indexed at actual NYSE session opens; premarket
    minute bars at minute starts from 04:00 ET. Crypto hourly UTC bars come
    from AlpacaBarDataClient. A feed/observation timestamp must accompany each
    file or frame; receipt time never inferred from bar time.
    """
    feed: str
    observed_at: pd.Timestamp
    daily: pd.DataFrame | None = None
    premarket: pd.DataFrame | None = None
    hourly: pd.DataFrame | None = None
    price_basis: str = "raw"
    point_in_time_receipt_history: bool = False

    def __post_init__(self):
        object.__setattr__(self, "observed_at", _utc(self.observed_at))


@dataclass
class Candidate:
    symbol: str
    status: str = "WATCH_ONLY"
    reject_reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    score: float = 0.
    is_simulated_fill: bool = False


@dataclass(frozen=True)
class ScreenResult:
    as_of: pd.Timestamp
    cutoff: pd.Timestamp
    asset_class: str
    feed: str
    asset_snapshot_observed_at: pd.Timestamp
    asset_snapshot_source: str
    active_watch: tuple[Candidate, ...]
    blocked_watch: tuple[Candidate, ...]
    trading_enabled: bool = False
    point_in_time_universe_proven: bool = False


def _local(day, hour, minute=0):
    return pd.Timestamp(datetime.combine(day, time(hour, minute)), tz="America/New_York").tz_convert("UTC")


def _previous(day, count):
    dates=[]
    for _ in range(count):
        day=calendar.prev_trading_day(day)
        dates.append(day)
    return dates[::-1]


def _schedule(as_of, asset_class):
    now=_utc(as_of)
    if asset_class=="EQUITY":
        loc=now.tz_convert("America/New_York")
        if loc.hour!=9 or loc.minute!=15 or calendar.session(loc.date()) is None:
            raise ValueError("equity screen runs on a trading day at 09:15 ET")
        return _local(loc.date(),9,15)
    if now.hour%4 or now.minute not in (0,1):
        raise ValueError("crypto screen runs every 4h UTC, at the boundary or after 60s grace")
    return now.floor("h")


def _frame(frame, expected, now):
    if frame is None or frame.empty:
        return None
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("timezone-aware evidence index required")
    # Select required causal rows first; future rows cannot change metrics
    # or cause a valid earlier decision to fail due to a later malformed bar.
    needed=frame.loc[frame.index.isin(expected)]
    if not expected.isin(needed.index).all():
        return None
    data,_ = _validated(needed, now)
    return data.loc[expected]


def _atr(rows):
    high,low,close=rows.high,rows.low,rows.close
    prev=close.shift(1)
    tr=pd.concat([high-low,(high-prev).abs(),(low-prev).abs()],axis=1).max(axis=1)
    # Wilder seed uses 14 ranges with known previous close; then recursive.
    seq=tr.iloc[1:].to_numpy()
    if len(seq)<14:
        raise ValueError("insufficient ATR14 history")
    val=float(seq[:14].mean())
    for x in seq[14:]:
        val=(13*val+float(x))/14
    return val


def _reject(c, reason):
    c.reject_reason=reason
    return c


def _asset_reason(record, symbol, asset_class, cfg):
    expected="us_equity" if asset_class=="EQUITY" else "crypto"
    if _enum(_value(record,"asset_class"))!=expected:
        return "ASSET_CLASS_MISMATCH"
    if _enum(_value(record,"status"))!="active" or _value(record,"tradable") is not True:
        return "NOT_ACTIVE_TRADABLE"
    if asset_class=="CRYPTO" and not symbol.endswith("/USD"):
        return "NOT_USD_PAIR"
    if asset_class=="EQUITY" and cfg.require_fractionable and _value(record,"fractionable") is not True:
        return "NOT_FRACTIONABLE"
    if asset_class=="EQUITY" and cfg.require_shortable:
        # Accept the new borrow_status only when it agrees with explicit ETB
        # evidence where the deprecated field is still populated.
        borrow=_enum(_value(record,"borrow_status"))
        etb=_value(record,"easy_to_borrow")
        if (_value(record,"shortable") is not True or
            (borrow is not None and borrow!="easy_to_borrow") or
            (etb is not True and not (etb is None and borrow=="easy_to_borrow"))):
            return "NOT_CONFIRMED_EASY_TO_BORROW"
    return None


def _equity(c, evidence, cutoff, now, cfg):
    day=cutoff.tz_convert("America/New_York").date()
    dates=_previous(day,21)
    daily_idx=pd.DatetimeIndex([pd.Timestamp(calendar.session(d)[0]).tz_convert("UTC") for d in dates])
    daily=_frame(evidence.daily,daily_idx,now)
    if daily is None:
        return _reject(c,"MISSING_21_PRIOR_SESSIONS")
    close=float(daily.close.iloc[-1])
    adv=float((daily.close*daily.volume).iloc[-20:].mean())
    atr_pct=100*_atr(daily)/close
    c.metrics.update(last_close=close,avg_daily_dollar_volume_20d=adv,atr14_daily_pct=atr_pct)
    if not cfg.min_equity_price<=close<=cfg.max_equity_price:
        return _reject(c,"PRICE_OUTSIDE_RANGE")
    if adv<cfg.min_equity_adv:
        return _reject(c,"LOW_DAILY_DOLLAR_VOLUME")
    if atr_pct<cfg.min_equity_atr_pct:
        return _reject(c,"LOW_DAILY_ATR")
    # 04:00–09:15, excluding the bar opening at 09:15. Delayed SIP can
    # only evidence the 08:59 cutoff and is never masqueraded as live.
    # A one-minute grace is reserved for Alpaca minute revisions.
    end=cutoff-pd.Timedelta(minutes=16 if evidence.feed=="delayed_sip" else 1)
    current_idx=pd.date_range(_local(day,4),end-pd.Timedelta(minutes=1),freq="min")
    pm=evidence.premarket
    if pm is None or pm.empty:
        return _reject(c,"MISSING_PREMARKET_DATA")
    if not isinstance(pm.index,pd.DatetimeIndex) or pm.index.tz is None:
        raise ValueError("timezone-aware premarket evidence required")
    eligible=current_idx
    for prev in dates[-20:]:
        eligible=eligible.append(pd.date_range(_local(prev,4),periods=len(current_idx),freq="min"))
    observed=pm.loc[pm.index.isin(eligible)]
    if observed.empty:
        return _reject(c,"MISSING_PREMARKET_DATA")
    p,_=_validated(observed,now)
    if current_idx[-1] not in p.index:
        return _reject(c,"MISSING_FRESH_PREMARKET_PRICE")
    gap=100*(float(p.loc[current_idx[-1],"close"])/close-1)
    c.metrics["premarket_gap_pct"]=gap
    c.metrics["premarket_quote_age_minutes"]=(cutoff-end).total_seconds()/60
    rvol=None
    if current_idx.isin(p.index).all():
        sums=[]
        for prev in dates[-20:]:
            idx=pd.date_range(_local(prev,4),periods=len(current_idx),freq="min")
            if not idx.isin(p.index).all():
                break
            sums.append(float(p.loc[idx,"volume"].sum()))
        if len(sums)==20 and sum(sums)>0:
            rvol=float(p.loc[current_idx,"volume"].sum())/(sum(sums)/20)
            c.metrics["premarket_rvol"]=rvol
    if abs(gap)<cfg.min_equity_gap_pct and (rvol is None or rvol<cfg.min_equity_premarket_rvol):
        return _reject(c,"MISSING_PREMARKET_RVOL_OR_GAP" if rvol is None else "WEAK_PREMARKET_MOMENTUM")
    c.score=max(abs(gap)/cfg.min_equity_gap_pct,(rvol or 0)/cfg.min_equity_premarket_rvol)
    return c


def _crypto(c, evidence, cutoff, now,cfg):
    # 15 complete 4h candles (60 hours); 14 true ranges with a previous close.
    idx=pd.date_range(cutoff-pd.Timedelta(hours=60),periods=60,freq="h")
    hourly=_frame(evidence.hourly,idx,now)
    if hourly is None:
        return _reject(c,"MISSING_60_CLOSED_HOURS")
    bars=hourly.resample("4h",origin="epoch").agg(open=("open","first"),high=("high","max"),low=("low","min"),close=("close","last"),volume=("volume","sum"))
    close=float(bars.close.iloc[-1])
    turnover=float((hourly.close*hourly.volume).iloc[-24:].sum())
    atr_pct=100*_atr(bars)/close
    c.metrics.update(last_close=close,dollar_volume_24h=turnover,atr14_4h_pct=atr_pct)
    if turnover<cfg.min_crypto_turnover:
        return _reject(c,"LOW_24H_DOLLAR_VOLUME")
    if atr_pct<cfg.min_crypto_atr_pct:
        return _reject(c,"LOW_4H_ATR")
    c.score=turnover/cfg.min_crypto_turnover
    return c


def screen(snapshot: AssetSnapshot, evidence: Mapping[str,Evidence], as_of,
           feed: str, config: ScreenerConfig) -> ScreenResult:
    """Screen a timestamped universe without fetching data or running streams."""
    now=_utc(as_of)
    asset_class=snapshot.asset_class
    cutoff=_schedule(now,asset_class)
    if snapshot.observed_at>now:
        raise ValueError("asset universe was not observed by decision time")
    # A current universe cannot be used silently for a historic replay; require
    # snapshot collection on the relevant UTC/ET date.
    tz="America/New_York" if asset_class=="EQUITY" else "UTC"
    if snapshot.observed_at.tz_convert(tz).date()!=now.tz_convert(tz).date():
        raise ValueError("stale or non-contemporaneous asset universe")
    if feed not in (("sip","iex","delayed_sip") if asset_class=="EQUITY" else ("us",)):
        raise ValueError("explicit asset-appropriate feed required")
    grouped={}
    for record in snapshot.records:
        raw=_value(record,"symbol")
        try: symbol=normalize_symbol(raw,asset_class)
        except ValueError:
            symbol=str(raw) if raw else "UNKNOWN"
        grouped.setdefault(symbol,[]).append(record)
    accepted=[]; blocked=[]
    for symbol,records in sorted(grouped.items()):
        c=Candidate(symbol)
        try: normalize_symbol(symbol,asset_class)
        except ValueError:
            blocked.append(_reject(c,"INVALID_SYMBOL_MAPPING")); continue
        # Duplicate metadata with conflicting eligibility is not overwritten.
        reasons={_asset_reason(r,symbol,asset_class,config) for r in records}
        if len(reasons)>1:
            blocked.append(_reject(c,"CONFLICTING_ASSET_METADATA")); continue
        reason=reasons.pop()
        if reason:
            blocked.append(_reject(c,reason)); continue
        ev=evidence.get(symbol)
        if ev is None:
            blocked.append(_reject(c,"MISSING_EVIDENCE")); continue
        if ev.feed!=feed:
            blocked.append(_reject(c,"FEED_MISMATCH")); continue
        if ev.observed_at>now:
            blocked.append(_reject(c,"FUTURE_EVIDENCE")); continue
        if ev.observed_at < cutoff-pd.Timedelta(minutes=16 if feed=="delayed_sip" else 1):
            blocked.append(_reject(c,"STALE_EVIDENCE")); continue
        if asset_class=="EQUITY" and ev.price_basis!="raw":
            blocked.append(_reject(c,"PRICE_BASIS_MISMATCH")); continue
        try:
            c=_equity(c,ev,cutoff,now,config) if asset_class=="EQUITY" else _crypto(c,ev,cutoff,now,config)
        except (ValueError,TypeError,OverflowError):
            c=_reject(c,"INVALID_OHLCV")
        (blocked if c.reject_reason else accepted).append(c)
    accepted.sort(key=lambda c:(-c.score,c.symbol))
    cap=min(config.subscription_capacity,config.max_equities if asset_class=="EQUITY" else config.max_crypto)
    blocked.extend(_reject(c,"SUBSCRIPTION_CAPACITY") for c in accepted[cap:])
    return ScreenResult(now,cutoff,asset_class,feed,snapshot.observed_at,snapshot.source,tuple(accepted[:cap]),tuple(blocked))


@dataclass(frozen=True)
class SubscriptionDiff:
    keep: tuple[str,...]
    unsubscribe: tuple[str,...]
    subscribe: tuple[str,...]
    desired: tuple[str,...]


def subscription_diff(current: Iterable[str], selected: Iterable[str], *,
                      capacity: int, asset_class: str, pinned: Iterable[str]=()) -> SubscriptionDiff:
    """Plan removals first then additions; do not mutate any stream.

    Pinned symbols (e.g. active positions) always retain subscription priority.
    Caller must execute unsubscribe before subscribe and verify provider ack.
    """
    if isinstance(capacity,bool) or not isinstance(capacity,int) or capacity<1:
        raise ValueError("explicit positive plan capacity required")
    def clean(items):
        return tuple(dict.fromkeys(normalize_symbol(x,asset_class) for x in items))
    old=clean(current); pins=clean(pinned); ranked=clean(selected)
    if len(pins)>capacity:
        raise ValueError("pinned symbols exceed subscription capacity")
    want=tuple(dict.fromkeys(pins+ranked))[:capacity]
    return SubscriptionDiff(tuple(s for s in old if s in want),tuple(s for s in old if s not in want),
                            tuple(s for s in want if s not in old),want)

def collect_equity_evidence(stock_client: Any, symbols: Iterable[str], as_of, feed: str,
                            *, clock=lambda: datetime.now(timezone.utc), batch_size: int = 50) -> dict[str, Evidence]:
    """Read-only SDK evidence collector, explicit raw feed, bounded symbol batches.

    Broker credentials/client are provided by caller. Failed batches raise
    MarketDataUnavailable instead of quietly shrinking the universe. For
    efficiency call on a bounded universe or prefilter with daily evidence.
    Actual response observation time is recorded after each batch. Calling
    this for old dates provides only subsequently retrieved historical bars.
    """
    now=_utc(as_of); cutoff=_schedule(now,"EQUITY")
    if feed not in ("sip","iex","delayed_sip"):
        raise ValueError("explicit equity feed required")
    if not isinstance(batch_size,int) or isinstance(batch_size,bool) or not 1<=batch_size<=100:
        raise ValueError("batch size must be 1–100")
    syms=tuple(dict.fromkeys(normalize_symbol(s,"EQUITY") for s in symbols))
    day=cutoff.tz_convert("America/New_York").date()
    dates=_previous(day,21)
    first=dates[0]
    sdk=AlpacaBarDataClient._sdk()
    end=cutoff-pd.Timedelta(minutes=16 if feed=="delayed_sip" else 1)
    output={}
    for offset in range(0,len(syms),batch_size):
        batch=syms[offset:offset+batch_size]
        request_kw=dict(symbol_or_symbols=list(batch),feed=sdk.DataFeed("sip" if feed=="delayed_sip" else feed),
                        adjustment=sdk.Adjustment.RAW,asof="-")
        try:
            days=stock_client.get_stock_bars(sdk.StockBarsRequest(**request_kw,timeframe=sdk.TimeFrame.Day,
                   start=_local(first,0).to_pydatetime(),end=(_local(day,0)-pd.Timedelta(seconds=1)).to_pydatetime())).data
            minutes=stock_client.get_stock_bars(sdk.StockBarsRequest(**request_kw,timeframe=sdk.TimeFrame.Minute,
                   start=_local(dates[-20],4).to_pydatetime(),end=(end-pd.Timedelta(minutes=1)).to_pydatetime())).data
        except Exception as exc:
            raise MarketDataUnavailable(f"equity screening evidence request failed ({type(exc).__name__}); no feed fallback") from None
        if not isinstance(days,Mapping) or not isinstance(minutes,Mapping):
            raise MarketDataUnavailable("SDK response must contain symbol-keyed BarSet.data")
        if set(days)-set(batch) or set(minutes)-set(batch):
            raise MarketDataUnavailable("unexpected symbol in screening evidence")
        observed=_utc(clock())
        for symbol in batch:
            def as_frame(rows, daily):
                seen={}
                for raw in rows:
                    bar=_parse_minute(raw,"EQUITY",symbol)
                    local=bar.timestamp.tz_convert("America/New_York")
                    if daily:
                        if local.date() not in dates or local.time()!=time(0):
                            continue
                        key=pd.Timestamp(calendar.session(local.date())[0]).tz_convert("UTC")
                    else:
                        if local.date() not in set(dates[-20:]+[day]) or local.time()<time(4) or local.time()>=time(9,15) or bar.timestamp>=end:
                            continue
                        key=bar.timestamp
                    values=bar.values()
                    if key in seen and seen[key]!=values:
                        raise ValueError("conflicting duplicate screener bar")
                    seen[key]=values
                return pd.DataFrame(list(seen.values()),columns=OHLCV,
                      index=pd.DatetimeIndex(list(seen),tz="UTC")).sort_index()
            try:
                d=as_frame(days.get(symbol,()),True)
                p=as_frame(minutes.get(symbol,()),False)
            except (ValueError,TypeError,OverflowError):
                # Preserve the symbol as blocked missing evidence, rather than
                # silently remove it or let one malformed ticker poison all.
                continue
            output[symbol]=Evidence(feed,observed,daily=d,premarket=p)
    return output


def collect_crypto_evidence(client: AlpacaBarDataClient, symbols: Iterable[str], as_of,
                            *, clock=lambda: datetime.now(timezone.utc)) -> dict[str,Evidence]:
    now=_utc(as_of); cutoff=_schedule(now,"CRYPTO")
    frames=client.historical(symbols,"CRYPTO","1h",cutoff-pd.Timedelta(hours=60),cutoff,now)
    observed=_utc(clock())
    return {symbol:Evidence("us",observed,hourly=frame,price_basis="alpaca_us_trade_or_quote_midpoint")
            for symbol,frame in frames.items()}
