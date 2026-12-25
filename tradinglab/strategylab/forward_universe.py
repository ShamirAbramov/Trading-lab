"""[DOT] Immutable daily research cohort from the dynamic liquid ranking, before open only."""
from __future__ import annotations
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json, re

from ..core import calendar as cal
from ..core.io import locked, read_json, write_json

UTC = timezone.utc
SYMBOL = re.compile(r"[A-Z][A-Z0-9.\-]{0,14}")


def _time(v):
    try:
        t = datetime.fromisoformat(v.replace("Z", "+00:00"))
        return t.astimezone(UTC) if t.utcoffset() is not None else None
    except (ValueError, AttributeError, OverflowError):
        return None


def _digest(doc):
    return sha256(json.dumps({k:v for k,v in doc.items() if k != "digest"},
                              sort_keys=True, separators=(",", ":")).encode()).hexdigest()


ENGINE_FILES=("data.py","features.py","strategies.py","execution.py","phase.py","track.py")


def engine_digest():
    root=Path(__file__).parent
    h=sha256()
    for name in ENGINE_FILES:
        h.update(name.encode());h.update((root/name).read_bytes())
    return h.hexdigest()


def strategy_versions(home):
    reg=read_json(str(Path(home)/"strategy_registry.json")) or {}
    return {sid: item["current"] for sid,item in (reg.get("strategies") or {}).items()
            if isinstance(item,dict) and isinstance(item.get("current"),str)}


def _path(home, day):
    return str(Path(home)/"strategy_track_universe"/f"{day.isoformat()}.json")


def _coverage_ok(evidence, symbols):
    """A prospective cohort must carry its fetch denominator and missing/invalid names."""
    if not isinstance(evidence, dict) or not isinstance(symbols, list):
        return False
    req, got, eligible = (evidence.get(k) for k in ("requested_count", "fetched_count", "eligible_history"))
    if not all(type(x) is int for x in (req, got, eligible)) or not 0 < eligible <= got <= req:
        return False
    missing = evidence.get("missing_symbols")
    invalid = evidence.get("invalid_history_symbols")
    if not isinstance(missing, list) or not isinstance(invalid, list):
        return False
    if not all(isinstance(x, str) and SYMBOL.fullmatch(x) for x in missing + invalid):
        return False
    if (len(set(missing)) != req - got or len(missing) != req - got
        or len(set(invalid)) != got - eligible or len(invalid) != got - eligible
        or set(missing) & set(invalid) or set(symbols) & set(missing + invalid)
        or len(symbols) > eligible or 100 * got < 98 * req):
        return False
    return evidence.get("status") == "RANK_READY"

def load(home, day):
    p = _path(home, day)
    d = read_json(p)
    s = cal.session(day)
    prior = cal.session(cal.prev_trading_day(day)) if s else None
    if not isinstance(d, dict) or not s or not prior:
        return None
    observed, frozen = _time(d.get("roster_updated")), _time(d.get("frozen_at"))
    symbols = d.get("symbols")
    if (d.get("day") != day.isoformat() or d.get("status") != "FROZEN_PREOPEN"
        or not observed or not frozen or not prior[1] <= observed <= frozen < s[0]
        or not isinstance(symbols, list) or not symbols
        or not all(isinstance(x, str) and SYMBOL.fullmatch(x) for x in symbols)
        or len(symbols) != len(set(symbols)) or not isinstance(d.get("engine_digest"),str)
        or not isinstance(d.get("strategy_versions"),dict) or d.get("digest") != _digest(d)
        or d.get("roster_market_as_of") != cal.prev_trading_day(day).isoformat()
        or not _coverage_ok(d.get("roster_coverage"), symbols)):
        return None
    return d


def freeze(home, day, now, roster):
    """Never freeze after opening, or substitute after-close movers/fixed bootstrap names."""
    p = _path(home, day)
    s = cal.session(day)
    if not s or now.utcoffset() is None or now >= s[0]:
        return None
    with locked(p):
        if Path(p).exists():
            return load(home, day)   # existing corrupt/invalid cohort is not silently replaced
        prior = cal.session(cal.prev_trading_day(day))
        if not isinstance(roster, dict) or not prior:
            return None
        observed = _time(roster.get("updated"))
        syms = roster.get("symbols")
        if (not observed or not prior[1] <= observed <= now < s[0]
            or not isinstance(syms, list) or not syms
            or not all(isinstance(x,str) and SYMBOL.fullmatch(x) for x in syms)
            or len(syms) != len(set(syms))
            or roster.get("market_as_of") != cal.prev_trading_day(day).isoformat()
            or not _coverage_ok(roster, syms)):
            return None
        d = dict(day=day.isoformat(), status="FROZEN_PREOPEN", source="dynamic_day_universe",
                 frozen_at=now.astimezone(UTC).isoformat(), roster_updated=observed.isoformat(),
                 roster_market_as_of=roster.get("market_as_of"), scope="ranked_liquid_subset_not_whole_exchange",
                 symbols=syms,engine_digest=engine_digest(),strategy_versions=strategy_versions(home),
                 roster_coverage={k: roster[k] for k in ("requested_count", "fetched_count", "eligible_history",
                                   "missing_symbols", "invalid_history_symbols", "status")})
        d["digest"] = _digest(d)
        write_json(p,d,indent=1)
        return d
