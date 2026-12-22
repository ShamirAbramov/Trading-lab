"""Runner-local resume state for a capped daily sweep; never a signal or a live order.

Keep only real, fully completed series for the exact latest completed US session.
A later attempt can finish the remaining symbols without re-downloading the same
prefix. The cache is not published, and a new completed day starts a clean sweep.
"""
from datetime import timedelta
from pathlib import Path

from .core import calendar as cal
from .core.bars import Bar, Series, parse_time
from .core.io import read_json, write_json


def completed_session(now):
    day = cal.to_et(now).date()
    session = cal.session(day)
    if session and now >= session[1] + timedelta(minutes=20):
        return day
    return cal.prev_trading_day(day)


def valid_series(symbol, series, expected):
    return bool(series.symbol == symbol and not series.synthetic
                and series.timeframe == "1d" and series.bars
                and cal.to_et(series.bars[-1].time).date() == expected)


def cache_context(symbols, provider_config, provider, days=420):
    return dict(version=1, symbols=sorted(set(symbols)), days=days,
                providers=list(provider_config),
                provider_class=f"{type(provider).__module__}.{type(provider).__qualname__}",
                price_basis="provider-native-daily; per-series adjusted flag preserved")


def load_resume(path, symbols, expected, context):
    doc = read_json(str(path), {}) or {}
    if not isinstance(doc, dict) or doc.get("session") != expected.isoformat() or doc.get("context") != context:
        return {}
    out = {}
    rows = doc.get("series", {})
    if not isinstance(rows, dict):
        return out
    for symbol in symbols:
        try:
            row = rows[symbol]
            if not isinstance(row["adjusted"], bool) or not isinstance(row["source"], str):
                continue
            bars = [Bar(parse_time(b[0]), *b[1:]) for b in row["bars"]]
            series = Series(symbol, "1d", bars, row["source"], False, row["adjusted"])
            if valid_series(symbol, series, expected):
                out[symbol] = series
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            continue
    return out


def save_resume(path, data, expected, context):
    rows = {}
    for symbol, series in data.items():
        if valid_series(symbol, series, expected):
            rows[symbol] = dict(source=series.source, adjusted=series.adjusted,
                                bars=[[b.time.isoformat(), b.open, b.high, b.low, b.close, b.volume] for b in series.bars])
    write_json(str(path), dict(session=expected.isoformat(), context=context, series=rows),
               separators=(",", ":"))


def clear_resume(path):
    Path(path).unlink(missing_ok=True)
