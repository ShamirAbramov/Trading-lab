"""Offline order *planning* for the candlestick engine [DOT].

No order submission, cancellation, account retrieval, or external I/O.  The
optional SDK adapter builds request models and checks a paper client's endpoint;
it never invokes the client.  Use state_manager for persistent model intents.

Alpaca's documented equity bracket entry is market/limit, not a verified
stop-limit parent. We arm a local confirmation then preview a bounded limit
BRACKET. Fractional equity uses SIMPLE/day (the fractional trading docs support
day limit orders, but the generic SDK documentation has older wording; no 422
acceptance is claimed). Crypto uses native SIMPLE stop-limit/GTC, not a bracket.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
import hashlib
import re
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

D = Decimal
PAPER_ENDPOINT = "https://paper-api.alpaca.markets"
MODE = "PAPER_DRY_RUN"
CENT = D("0.01")
SUB_DOLLAR_TICK = D("0.0001")
FRACTION_STEP = D("0.000000001")
ZERO = D(0)


class PlanningError(ValueError):
    """An intent is blocked, never force-rounded into an invalid order."""


def dec(value: Any, name: str, *, positive: bool = True) -> D:
    if isinstance(value, bool) or value is None:
        raise PlanningError(f"{name} is missing or not numeric")
    try:
        out = D(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise PlanningError(f"{name} is invalid") from exc
    if not out.is_finite() or (out <= 0 if positive else out < 0):
        raise PlanningError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return out


def utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise PlanningError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def enum_value(value: Any) -> str:
    return str(getattr(value, "value", value))


def asset_class_name(value: Any) -> str:
    raw = enum_value(value).upper()
    if raw == "US_EQUITY":
        return "EQUITY"
    if raw not in {"EQUITY", "CRYPTO"}:
        raise PlanningError("only US equities and spot crypto supported")
    return raw


def normalized_symbol(symbol: str, asset_class: str) -> str:
    if not isinstance(symbol, str) or symbol != symbol.strip():
        raise PlanningError("invalid symbol")
    symbol = symbol.upper()
    if asset_class == "EQUITY":
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", symbol):
            raise PlanningError("invalid equity ticker")
    elif not re.fullmatch(r"[A-Z0-9]{2,12}/USD", symbol):
        raise PlanningError("crypto requires a slash-delimited USD pair; other currencies need verified conversion")
    return symbol


def floor_step(value: D, step: D) -> D:
    return (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def ceil_step(value: D, step: D) -> D:
    return (value / step).to_integral_value(rounding=ROUND_CEILING) * step


def plain(value: D) -> str:
    return format(value, "f")


@dataclass(frozen=True)
class AssetRules:
    symbol: str
    asset_class: str
    tradable: bool
    active: bool
    fractionable: bool = False
    shortable: bool = False
    easy_to_borrow: bool = False
    min_order_size: Optional[D] = None
    min_trade_increment: Optional[D] = None
    price_increment: Optional[D] = None
    min_notional: Optional[D] = None
    # Timestamp at which metadata/borrow status was observed; not invented from a file's mtime.
    observed_at: Optional[datetime] = None

    @classmethod
    def from_sdk_asset(cls, asset: Any, *, observed_at: datetime) -> "AssetRules":
        """Extract verified metadata without calling the Trading API."""
        def get(name, default=None):
            if isinstance(asset, Mapping):
                return asset.get(name, default)
            return getattr(asset, name, default)
        kind = asset_class_name(get("asset_class", get("class", get("class_"))))
        sym = normalized_symbol(get("symbol"), kind)
        def metadata(name):
            val = get(name)
            return None if val is None else dec(val, name)
        return cls(
            sym, kind, get("tradable") is True, enum_value(get("status")).lower() == "active",
            get("fractionable") is True, get("shortable") is True, get("easy_to_borrow") is True,
            metadata("min_order_size"), metadata("min_trade_increment"), metadata("price_increment"),
            metadata("min_notional"), utc(observed_at, "observed_at"),
        )

    def tick(self, price: D) -> D:
        price = dec(price, "price")
        kind = asset_class_name(self.asset_class)
        if kind == "CRYPTO":
            return dec(self.price_increment, "crypto price increment")
        # Alpaca USD equity decimal constraints: sub-$1 up to four places, >=$1 two.
        base = CENT if price >= 1 else SUB_DOLLAR_TICK
        if self.price_increment is None:
            return base
        supplied = dec(self.price_increment, "price increment")
        major, minor = max(base, supplied), min(base, supplied)
        if major % minor:
            raise PlanningError("incompatible equity tick metadata")
        return major

    def round_price(self, raw: D, *, up: bool) -> D:
        value = dec(raw, "unrounded price")
        action = ceil_step if up else floor_step
        # Re-evaluate if a rounding step crossed $1.
        value = action(value, self.tick(value))
        if value <= 0:
            raise PlanningError("rounded price <= 0")
        value = action(value, self.tick(value))
        if value <= 0 or value % self.tick(value):
            raise PlanningError("unrepresentable price")
        return value


@dataclass(frozen=True)
class Signal:
    signal_id: str
    symbol: str
    asset_class: str
    direction: str
    bar_end: datetime
    timeframe_seconds: int
    high: D
    low: D
    atr: D
    confluence_passed: bool = False
    bar_closed: bool = False


@dataclass(frozen=True)
class QuoteSnapshot:
    last: D
    bid: D
    ask: D
    timestamp: datetime
    # For equities caller must explicitly verify regular-hours session.
    regular_session: bool = False


@dataclass(frozen=True)
class ExecutionPlan:
    trade_id: str
    signal_id: str
    symbol: str
    asset_class: str
    direction: str
    signal_bar_end: datetime
    timeframe_seconds: int
    entry_mode: str
    qty: D
    qty_increment: D
    min_qty: D
    trigger: D
    entry_limit: D
    stop: D
    stop_limit: D
    target: D
    risk_budget: D
    modeled_risk: D
    nominal_rr: D
    ttl_bars: int = 2
    mode: str = MODE

    @property
    def entry_client_id(self) -> str:
        return f"dot-ce-{self.trade_id[:36]}-entry"

    @property
    def is_native_bracket(self) -> bool:
        return self.entry_mode == "LOCAL_TRIGGER_BRACKET"

    @property
    def exit_side(self) -> str:
        return "sell" if self.direction == "LONG" else "buy"

    def to_dict(self) -> dict:
        d = asdict(self)
        return {key: plain(val) if isinstance(val, D) else utc(val, key).isoformat() if isinstance(val, datetime) else val
                for key, val in d.items()}

    @classmethod
    def from_dict(cls, data: Mapping) -> "ExecutionPlan":
        values = dict(data)
        for key in ("qty", "qty_increment", "min_qty", "trigger", "entry_limit", "stop", "stop_limit",
                    "target", "risk_budget", "modeled_risk", "nominal_rr"):
            values[key] = dec(values[key], key)
        values["signal_bar_end"] = utc(datetime.fromisoformat(values["signal_bar_end"]), "signal_bar_end")
        obj = cls(**values)
        if obj.mode != MODE or obj.ttl_bars != 2:
            raise PlanningError("invalid persisted paper plan")
        return obj


def plan_entry(
    signal: Signal, rules: AssetRules, account_equity: Any, buying_power: Any,
    *, risk_fraction: Any = "0.01", allow_fractional: bool = False,
    short_account_verified: bool = False, now: Optional[datetime] = None,
) -> ExecutionPlan:
    """A deterministic paper-only sizing plan; no entry at the pattern close.

    Size is bounded by equity/cash and the WORST allowed entry and modeled
    stop-limit price. Target is adjusted outward if needed for 2R even at that
    worst modeled fill. Actual losses/fills may differ or be unavailable.
    """
    if signal.bar_closed is not True or signal.confluence_passed is not True:
        raise PlanningError("closed, confluence-qualified bar required; WATCH_ONLY is not an order")
    if not isinstance(signal.signal_id, str) or not signal.signal_id.strip():
        raise PlanningError("missing stable signal identity")
    end = utc(signal.bar_end, "bar_end")
    at = utc(now, "now") if now is not None else end
    if end > at:
        raise PlanningError("unclosed or future signal bar")
    if (not isinstance(signal.timeframe_seconds, int) or isinstance(signal.timeframe_seconds, bool)
            or signal.timeframe_seconds <= 0):
        raise PlanningError("invalid timeframe")
    kind = asset_class_name(signal.asset_class)
    symbol = normalized_symbol(signal.symbol, kind)
    if kind != asset_class_name(rules.asset_class) or symbol != normalized_symbol(rules.symbol, kind):
        raise PlanningError("asset metadata mismatches signal")
    if rules.tradable is not True or rules.active is not True:
        raise PlanningError("asset is not verified active and tradable")
    direction = str(signal.direction).upper()
    if direction not in {"LONG", "SHORT"}:
        raise PlanningError("invalid direction")
    long = direction == "LONG"
    equity, buying = dec(account_equity, "account equity"), dec(buying_power, "buying power")
    risk = dec(risk_fraction, "risk fraction")
    if risk > D("0.025"):
        raise PlanningError("paper research risk cap is 2.5%")
    if not long:
        if kind == "CRYPTO":
            raise PlanningError("spot crypto cannot be shorted")
        # For this conservative paper prototype support verified easy-to-borrow
        # equities only. No HTB locate/billing workflow is implemented.
        if not (short_account_verified is True and rules.shortable is True
                and rules.easy_to_borrow is True and equity >= 2000 and rules.observed_at is not None):
            raise PlanningError("equity short requires a verified margin/borrow eligibility record")
        age = at - utc(rules.observed_at, "borrow observation")
        if not timedelta(0) <= age <= timedelta(minutes=5):
            raise PlanningError("short borrow eligibility is stale")
    high, low, atr = (dec(v, n) for v, n in ((signal.high, "high"), (signal.low, "low"), (signal.atr, "ATR")))
    if high <= low:
        raise PlanningError("nonpositive pattern range")
    anchor = high if long else low
    # Round the pattern level outward, then step twice at the currently valid
    # tick, including any transition across the USD 1 boundary.
    trigger = rules.round_price(anchor, up=long)
    for _ in range(2):
        tick = rules.tick(trigger)
        # At exactly $1 moving down, the next valid price uses the sub-dollar grid.
        if not long and trigger == D(1) and kind == "EQUITY":
            tick = rules.tick(trigger - SUB_DOLLAR_TICK)
        trigger = rules.round_price(trigger + tick if long else trigger - tick, up=long)
    stop = rules.round_price(low - D(".25") * atr if long else high + D(".25") * atr, up=not long)
    # Worst permitted entry: round INWARD relative to the max slippage buffer.
    buffer = D(".002") if kind == "CRYPTO" else D(".0005")
    limit = rules.round_price(trigger * (1 + buffer if long else 1 - buffer), up=not long)
    if (long and limit < trigger) or (not long and limit > trigger):
        raise PlanningError("unrepresentable capped entry")
    stop_limit = rules.round_price(stop * (D(".998") if long else D("1.002")), up=not long)
    modeled_distance = limit - stop_limit if long else stop_limit - limit
    if modeled_distance <= 0 or (long and not stop_limit <= stop < trigger) or (not long and not stop_limit >= stop > trigger):
        raise PlanningError("invalid protective price geometry")
    # Keep minimum RR against the conservative limit-entry / stop-limit pair.
    target = rules.round_price(limit + 2 * modeled_distance if long else limit - 2 * modeled_distance, up=long)
    reward = target - limit if long else limit - target
    rr = reward / modeled_distance
    if rr < 2:
        raise PlanningError("rounded target fails minimum 2R")
    budget = equity * risk
    raw_qty = min(budget / modeled_distance, min(equity, buying) / limit)
    if kind == "CRYPTO":
        step = dec(rules.min_trade_increment, "crypto min_trade_increment")
        minimum = dec(rules.min_order_size, "crypto min_order_size")
        mode = "NATIVE_TRIGGER_VIRTUAL_OCO"
    elif raw_qty >= 1:
        step = D(1)
        minimum = max(D(1), dec(rules.min_order_size, "min_order_size") if rules.min_order_size else D(1))
        mode = "LOCAL_TRIGGER_BRACKET"
    else:
        if not (long and allow_fractional is True and rules.fractionable is True):
            raise PlanningError("no affordable whole share and verified fractional route not allowed")
        supplied = dec(rules.min_trade_increment, "min_trade_increment") if rules.min_trade_increment else FRACTION_STEP
        if supplied < FRACTION_STEP or supplied % FRACTION_STEP:
            raise PlanningError("fractional equity increment exceeds nine-decimal precision")
        step = supplied
        minimum = dec(rules.min_order_size, "min_order_size") if rules.min_order_size else step
        mode = "LOCAL_TRIGGER_VIRTUAL_OCO"
    qty = floor_step(raw_qty, step)
    if qty <= 0 or qty < minimum:
        raise PlanningError("size below minimum, never round up risk")
    if rules.min_notional is not None and qty * limit < dec(rules.min_notional, "min_notional"):
        raise PlanningError("size below minimum notional")
    if qty * modeled_distance > budget or qty * limit > min(equity, buying):
        raise PlanningError("rounded order exceeds budget")
    # Direction is not part of this identity: opposing patterns on the same
    # symbol, timeframe and closed bar must not create two orders.
    key = f"{kind}|{symbol}|{end.isoformat()}|{signal.timeframe_seconds}"
    trade_id = hashlib.sha256(key.encode()).hexdigest()
    return ExecutionPlan(
        trade_id, signal.signal_id, symbol, kind, direction, end, signal.timeframe_seconds, mode, qty,
        step, minimum, trigger, limit, stop, stop_limit, target, budget, qty * modeled_distance, rr,
    )


def _checked_quote(plan: ExecutionPlan, quote: QuoteSnapshot, now: datetime,
                   max_age_seconds: int) -> tuple[D, D, D]:
    if plan.mode != MODE:
        raise PlanningError("only dry-run paper plans allowed")
    at, qtime = utc(now, "now"), utc(quote.timestamp, "quote timestamp")
    if at >= plan.signal_bar_end + timedelta(seconds=plan.ttl_bars * plan.timeframe_seconds):
        raise PlanningError("entry window elapsed")
    if at < plan.signal_bar_end or qtime < plan.signal_bar_end or qtime > at:
        raise PlanningError("quote time invalid for this closed signal")
    if not 0 < max_age_seconds <= 60 or at - qtime > timedelta(seconds=max_age_seconds):
        raise PlanningError("quote is stale")
    if plan.asset_class == "EQUITY" and quote.regular_session is not True:
        raise PlanningError("equity order preview is regular-hours only")
    last, bid, ask = (dec(v, name) for v, name in ((quote.last, "last"), (quote.bid, "bid"), (quote.ask, "ask")))
    if bid > ask:
        raise PlanningError("crossed quote")
    return last, bid, ask


def entry_payload(plan: ExecutionPlan, confirmed_quote: QuoteSnapshot, now: datetime,
                  *, max_quote_age_seconds: int = 30) -> dict:
    """Build a validated, serializable intent (not an order submission).

    Local triggers require a fresh observed trade crossing the trigger AND a
    marketable price within the cap. Crypto native trigger must still be ahead
    of the observed market; the dry-run planner does not chase a missed breakout.
    """
    last, bid, ask = _checked_quote(plan, confirmed_quote, now, max_quote_age_seconds)
    long = plan.direction == "LONG"
    order = {
        "symbol": plan.symbol, "qty": plain(plan.qty), "side": "buy" if long else "sell",
        "limit_price": plain(plan.entry_limit), "client_order_id": plan.entry_client_id,
        "time_in_force": "day" if plan.asset_class == "EQUITY" else "gtc",
        "order_class": "simple", "type": "limit", "extended_hours": False,
    }
    if plan.entry_mode == "NATIVE_TRIGGER_VIRTUAL_OCO":
        if plan.asset_class != "CRYPTO" or not long or max(last, ask) >= plan.trigger:
            raise PlanningError("native crypto trigger already crossed or invalid; no chase")
        order.update(type="stop_limit", stop_price=plain(plan.trigger))
        return order
    if plan.entry_mode not in {"LOCAL_TRIGGER_BRACKET", "LOCAL_TRIGGER_VIRTUAL_OCO"}:
        raise PlanningError("unknown or unsupported entry route")
    if (long and (last < plan.trigger or ask > plan.entry_limit or bid <= plan.stop)) or (
            not long and (last > plan.trigger or bid < plan.entry_limit or ask >= plan.stop)):
        raise PlanningError("trigger not confirmed, entry cap exceeded, or protective level already breached")
    if plan.is_native_bracket:
        # Require stop to be separated by at least $0.01 from both the entry
        # limit and current market, even for sub-dollar instruments.
        base = min(plan.entry_limit, last, bid) if long else max(plan.entry_limit, last, ask)
        separation = base - plan.stop if long else plan.stop - base
        if separation < CENT:
            raise PlanningError("advanced order stop must be $0.01 from entry/current market")
        if plan.qty != plan.qty.to_integral_value():
            raise PlanningError("native bracket requires whole shares")
        order.update(order_class="bracket", take_profit={"limit_price": plain(plan.target)},
                     stop_loss={"stop_price": plain(plan.stop), "limit_price": plain(plan.stop_limit)})
    return order


def exit_payload(plan: ExecutionPlan, role: str, remaining: Any, client_id: str) -> dict:
    """A virtual-OCO exit preview. Never used for a native bracket's child legs."""
    if plan.mode != MODE or plan.is_native_bracket or role not in {"TP", "STOP"}:
        raise PlanningError("invalid virtual exit")
    qty = dec(remaining, "remaining quantity")
    if qty < plan.min_qty or qty > plan.qty or qty % plan.qty_increment:
        raise PlanningError("remaining quantity below minimum/off increment or exceeds admitted size")
    payload = {
        "symbol": plan.symbol, "qty": plain(qty), "side": plan.exit_side,
        "order_class": "simple", "type": "limit" if role == "TP" else "market",
        "time_in_force": "day" if plan.asset_class == "EQUITY" else ("gtc" if role == "TP" else "ioc"),
        "client_order_id": client_id, "extended_hours": False,
    }
    if role == "TP":
        payload["limit_price"] = plain(plan.target)
    return payload


def assert_paper_client(client: Any) -> None:
    """Inspect the installed SDK's paper flag AND exact endpoint; no network calls.

    A URL override or a claimed sandbox flag alone is never sufficient.
    This is defense-in-depth, not an authorization to send any request.
    """
    base = enum_value(getattr(client, "_base_url", ""))
    parsed = urlsplit(base)
    if (getattr(client, "_sandbox", None) is not True or
            parsed.scheme != "https" or parsed.netloc != "paper-api.alpaca.markets" or
            parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username or parsed.password):
        raise PlanningError("client is not confirmed as the exact Alpaca paper endpoint")


def request_model(payload: Mapping, *, client: Any = None):
    """Instantiate real alpaca-py request models; optional client check only.

    No `submit_order` call exists in this module. Precision is checked again
    after SDK conversion into Python float fields.
    """
    if client is not None:
        assert_paper_client(client)
    try:
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import (LimitOrderRequest, MarketOrderRequest, StopLimitOrderRequest,
                                             StopLossRequest, TakeProfitRequest)
    except ImportError as exc:
        raise PlanningError("install optional alpaca-py SDK to preview request models") from exc
    p = dict(payload)
    typ = p.pop("type", None)
    if typ not in {"market", "limit", "stop_limit"}:
        raise PlanningError("unsupported preview order type")
    kind = "CRYPTO" if "/" in str(p.get("symbol", "")) else "EQUITY"
    normalized_symbol(p.get("symbol"), kind)
    side = p.get("side")
    qty = dec(p.get("qty"), "qty")
    order_class = p.get("order_class")
    tif = p.get("time_in_force")
    if p.get("extended_hours") is not False or side not in {"buy", "sell"}:
        raise PlanningError("unsupported side or session")
    if kind == "CRYPTO":
        if order_class != "simple" or tif not in {"gtc", "ioc"} or p.get("take_profit") or p.get("stop_loss"):
            raise PlanningError("crypto supports simple preview only")
        if typ == "stop_limit" and (side != "buy" or tif != "gtc"):
            raise PlanningError("unsupported crypto stop-limit route")
    else:
        if tif != "day" or order_class not in {"simple", "bracket"} or typ == "stop_limit":
            raise PlanningError("unsupported equity preview route")
        if order_class == "bracket":
            if typ != "limit" or qty != qty.to_integral_value() or not p.get("take_profit") or not p.get("stop_loss"):
                raise PlanningError("whole-share limit bracket requires both legs")
        elif p.get("take_profit") or p.get("stop_loss"):
            raise PlanningError("simple equity preview cannot carry bracket legs")
    p["side"] = OrderSide(side)
    p["time_in_force"] = TimeInForce(p["time_in_force"])
    p["order_class"] = OrderClass(p["order_class"])
    if p.get("take_profit"):
        if typ not in {"market", "limit"} or p["order_class"] != OrderClass.BRACKET:
            raise PlanningError("unsupported advanced order parent")
        p["take_profit"] = TakeProfitRequest(**p["take_profit"])
    if p.get("stop_loss"):
        p["stop_loss"] = StopLossRequest(**p["stop_loss"])
    model = {"market": MarketOrderRequest, "limit": LimitOrderRequest, "stop_limit": StopLimitOrderRequest}[typ](**p)
    for k in ("qty", "limit_price", "stop_price"):
        if k in payload and dec(getattr(model, k), k) != dec(payload[k], k):
            raise PlanningError(f"SDK precision changed {k}")
    for leg in ("take_profit", "stop_loss"):
        for k, v in (payload.get(leg) or {}).items():
            if dec(getattr(getattr(model, leg), k), k) != dec(v, k):
                raise PlanningError(f"SDK precision changed {leg}.{k}")
    return model


class PaperDryRunExecutor:
    """SDK model preview only. Deliberately has no live/paper submit method."""
    def __init__(self, client: Any):
        assert_paper_client(client)
        self._client = client

    def preview(self, plan: ExecutionPlan, quote: QuoteSnapshot, now: datetime):
        payload = entry_payload(plan, quote, now)
        return request_model(payload, client=self._client)
