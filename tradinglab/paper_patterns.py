"""Two more paper strategies (owner 20.12 "להוסיף לתיק נייר"), tracked for 3 months. Paper only: no orders, no broker
calls, no change to any risk setting or to the live robot. Stdlib only.

1. HARMONIC (experiments/patterns_study.py, frozen 20.12): the five harmonic patterns BAT, GARTLEY, BUTTERFLY, CRAB,
   CYPHER on US daily closes. Point-in-time zigzag (a turn counts only on the day the close has moved th away from it,
   th = max(5%, min(25%, 4 x 20-day daily volatility))); signal = the first close of the C->D fall at or below D x 1.01
   and above the stop, on a liquid day (raw close >= $5, 20-day median dollar volume >= $20M); entry at the NEXT
   trading day's close; exits on closes: stop, target, or 40 trading days. Cost 0.10% per side.
2. OPENING15 (experiments/intraday_study.py S2, frozen 20.12): each day, the up to 60 biggest gap-ups of 4%-100% among
   liquid names (prior close >= $5, 20-day median dollar volume >= $20M); first 15 minutes' volume >= 9 x normal
   5-minute volume (20-day average daily volume / 78); buy the first 5-minute bar from 9:45 to 11:00 whose high breaks
   the 15-minute high, at max(that high, the bar's open); stop = the 15-minute low (fill at the stop, or the bar's
   open if lower, minus 0.10% slippage); otherwise out at the last close of the day. Cost 0.10% per side.
Both books only take signals from START on (the rules were frozen before). The weekly run replays each finished
trading day in order with data up to that day only, so it gives the same trades as a daily run.
"""
import math
from datetime import date, datetime, timedelta
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

from .core import calendar as _cal

START = date(2026, 12, 21)          # first trading day after the rules were frozen
COST = 0.001
SLIP = 0.001
HARM_HOLD = 40
HARM = {  # name: (AB/XA lo, hi, D ratio of XA below A, stop ratio below A or None = X - 2% XA)
    "BAT": (0.382, 0.50, 0.886, None), "GARTLEY": (0.55, 0.68, 0.786, None),
    "BUTTERFLY": (0.74, 0.83, 1.27, 1.414), "CRAB": (0.382, 0.618, 1.618, 1.75)}


# ---------------------------------------------------------------- harmonic
def _vol20(closes: Sequence[float]) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(closes)
    rets: List[Optional[float]] = [None]
    for i in range(1, len(closes)):
        a, b = closes[i - 1], closes[i]
        rets.append(b / a - 1 if a is not None and b is not None and a > 0 else None)
        w = [x for x in rets[-20:] if x is not None]
        if len(w) >= 15:
            m = sum(w) / len(w)
            out[i] = math.sqrt(sum((x - m) ** 2 for x in w) / (len(w) - 1))
    return out


def _setups(piv: List[Tuple[int, float, str]]) -> List[dict]:
    """Harmonic setups after a newly confirmed high C (the last turn): X low, A high, B low, C high."""
    if len(piv) < 4 or piv[-1][2] != "H":
        return []
    (_, X, xk), (_, A, ak), (_, B, bk), (_, C, _) = piv[-4:]
    if not (xk == "L" and ak == "H" and bk == "L"):
        return []
    XA = A - X
    if XA <= 0 or A <= B:
        return []
    ab, bc = (A - B) / XA, (C - B) / (A - B)
    out = []
    for name, (lo, hi, dr, sr) in HARM.items():
        if lo <= ab <= hi and 0.382 <= bc <= 0.886:
            D = A - dr * XA
            stop = X - 0.02 * XA if sr is None else A - sr * XA
            tgt = A if sr is None else D + 0.618 * (A - D)
            if D > 0 and 0 < stop < D:
                out.append(dict(name=name, level=D * 1.01, stop=stop, target=tgt))
    xc = (C - X) / XA
    if 0.382 <= ab <= 0.618 and 1.272 <= xc <= 1.414:
        D = C - 0.786 * (C - X)
        out.append(dict(name="CYPHER", level=D * 1.01, stop=X - 0.02 * (C - X), target=D + 0.618 * (C - D)))
    return out


def harmonic_signals(closes: Sequence[float], liquid: Sequence[bool]) -> List[Tuple[int, str, float, float]]:
    """Replays the series day by day. Returns (index of the signal day, pattern, stop price, target price)."""
    vol = _vol20(closes)
    piv: List[Tuple[int, float, str]] = []
    setups: List[dict] = []
    d, ext, ext_i = 0, None, None
    lo = hi = None
    lo_i = hi_i = 0
    out = []
    for t, p in enumerate(closes):
        if p is None or not (p > 0):
            continue
        v = vol[t]
        th = 0.05 if v is None else max(0.05, min(0.25, 4 * v))
        newp = None
        if d == 0:
            if lo is None or p < lo:
                lo, lo_i = p, t
            if hi is None or p > hi:
                hi, hi_i = p, t
            if p >= lo * (1 + th) and lo_i < t:
                newp, d, ext, ext_i = (lo_i, lo, "L"), 1, p, t
            elif p <= hi * (1 - th) and hi_i < t:
                newp, d, ext, ext_i = (hi_i, hi, "H"), -1, p, t
        elif d == 1:
            if p > ext:
                ext, ext_i = p, t
            elif p <= ext * (1 - th):
                newp, d, ext, ext_i = (ext_i, ext, "H"), -1, p, t
        else:
            if p < ext:
                ext, ext_i = p, t
            elif p >= ext * (1 + th):
                newp, d, ext, ext_i = (ext_i, ext, "L"), 1, p, t
        if newp is not None:
            piv.append(newp)
            setups = [dict(s, born=t, done=False) for s in _setups(piv)]
        for s in setups:
            if s["done"]:
                continue
            if t - s["born"] > 40 or p <= s["stop"]:
                s["done"] = True
                continue
            if p <= s["level"]:
                s["done"] = True
                if liquid[t]:
                    out.append((t, s["name"], s["stop"], s["target"]))
    return out


def liquid_flags(raw: Sequence[float], volume: Sequence[float]) -> List[bool]:
    out = []
    for i in range(len(raw)):
        w = [raw[k] * volume[k] for k in range(max(0, i - 19), i + 1)]
        out.append(i >= 14 and raw[i] >= 5 and median(w) >= 20e6)
    return out


def run_harmonic_trade(entry: float, stop: float, target: float, later: Sequence[Tuple[str, float]],
                       hold: int = HARM_HOLD) -> Tuple[Optional[str], Optional[float], str]:
    """later: (day, close) after the entry day. Exit on the first close at/under the stop or at/over the target,
    or at the `hold`-th close."""
    for k, (d, p) in enumerate(later[:hold], start=1):
        if p <= stop:
            return d, p, "stop"
        if p >= target:
            return d, p, "target"
        if k == hold:
            return d, p, "time"
    return None, None, "open"


# ---------------------------------------------------------------- opening 15 minutes
def opening15_trade(bars5: Sequence[Tuple[int, float, float, float, float, float]], normal5: float,
                    last_min: int = 385) -> Optional[dict]:
    """bars5: (minutes after 9:30, open, high, low, close, volume) of one regular session, ascending.
    last_min: minutes after 9:30 of the session's last 5-minute bar (385 on a full day, 205 on a 13:00 early close;
    see session_last_min). Returns the trade dict or None (no setup / no break / a bar missing before the exit)."""
    bars5 = _rows_per_day(bars5) if bars5 else bars5   # Codex 21.12: one bar per minute; an identical repeat counts
    if not bars5 or normal5 is None or not math.isfinite(normal5) or normal5 <= 0:   # once, two different bars at one minute drop
        return None                                               # the day; a NaN/inf baseline drops it (Codex 21.12)
    first = [b for b in bars5 if b[0] < 15]
    if [b[0] for b in first] != [0, 5, 10]:             # all three opening bars, each once, before the volume test
        return None
    if any(b[5] is None or b[5] < 0 for b in first):    # Codex 21.12: 500, -100, 500 summed to 900 and passed;
        return None                                     # a None volume crashed (Codex 22.12)
    opening_volume = sum(b[5] for b in first)           # Codex 21.12: a NaN or inf volume made the comparison pass
    if not math.isfinite(opening_volume) or opening_volume < 9 * normal5:
        return None
    def bad_low(row):                                   # Codex 21-22.12: a low that is None, NaN, inf, 0 or below
        low = row[3]                                    # can't show whether the stop was hit
        return low is None or not math.isfinite(low) or low <= 0

    def bad_open(row):                                  # Codex 22.12: an open used as a fill price
        px = row[1]
        return (px is None or not math.isfinite(px) or px <= 0 or px < row[3]   # outside its own bar's range
                or (not bad_high(row) and px > row[2]))                           # (another scale, Codex 22.12)

    def bad_high(row):                                  # Codex 22.12: the high sets the breakout level and timing
        high = row[2]
        return high is None or not math.isfinite(high) or high <= 0

    if any(bad_low(b) or bad_high(b) for b in first):
        return None
    lvl, stp = max(b[2] for b in first), min(b[3] for b in first)
    rest = [b for b in bars5 if b[0] >= 15]

    def whole(upto):                                    # Codex 21.12: every 5-minute bar from the open to the exit
        if any(bad_low(b) for b in bars5 if b[0] <= upto):   # Codex 21.12: a bar with no real low
            return False                                # can't show whether the stop was hit, so it counts as missing
        return [b[0] for b in bars5 if b[0] <= upto] == list(range(0, upto + 5, 5))   # must be there, or a stop
                                                                                       # may have hit in the gap
    for k, b in enumerate(rest):
        if b[0] > 90 or bad_high(b):                    # a broken high up to the entry drops the day (Codex 22.12)
            return None
        if b[2] > lvl:
            if bad_low(b):                              # checked before the stop test (Codex 22.12)
                return None
            if bad_open(b):                             # the fill price needs a real open (Codex 22.12)
                return None
            e = max(lvl, b[1])
            if b[3] <= stp:
                if not whole(b[0]):
                    return None
                return dict(entry_min=b[0], entry_px=e, exit_px=min(stp, b[1]) * (1 - SLIP), reason="stop",
                            ret=round(min(stp, b[1]) * (1 - SLIP) / e - 1 - 2 * COST, 5))
            for b2 in rest[k + 1:]:
                if bad_low(b2):
                    return None
                if b2[3] <= stp:
                    if not whole(b2[0]) or bad_open(b2):
                        return None
                    x = min(stp, b2[1]) * (1 - SLIP)
                    return dict(entry_min=b[0], entry_px=e, exit_px=x, reason="stop", ret=round(x / e - 1 - 2 * COST, 5))
            if not whole(last_min):                     # Codex 21.12: the close exit needs the session's own last
                return None                             # bar (from the calendar), not just the last bar that came
            final = next(b2 for b2 in bars5 if b2[0] == last_min)
            x = final[4]
            if x is None or not math.isfinite(x) or x <= 0:   # Codex 21.12: the closing price went in unchecked
                return None
            if x < final[3] or (not bad_high(final) and x > final[2]):   # Codex 22.12: a close outside its own bar
                return None                                               # (another price scale) drops the day
            return dict(entry_min=b[0], entry_px=e, exit_px=x, reason="close", ret=round(x / e - 1 - 2 * COST, 5))
    return None


def bar_minute(et: datetime) -> Optional[int]:
    """Minutes after 9:30 of a bar's start time in New York, or None when it is off the 5-minute grid (a second or a
    microsecond past the mark, or a minute that isn't a multiple of 5). Codex 21.12: cutting off the seconds let a
    15:55:01 bar stand in for a missing 15:55 bar."""
    if et.second or et.microsecond or et.minute % 5:
        return None
    return et.hour * 60 + et.minute - 570


def session_last_min(day) -> Optional[int]:
    """Minutes after 9:30 of the last 5-minute bar of `day`'s regular session (385 on a full day, 205 on a 13:00
    early close), or None when the exchange is closed."""
    d = date.fromisoformat(day) if isinstance(day, str) else day
    s = _cal.session(d)
    if s is None:
        return None
    o, c = s
    return int((c - o).total_seconds() // 60) - 5


def _rows_per_day(rows):
    """Rows sorted by their first field (a day, or minutes after the open) with one row per key: an identical repeated row is kept once, and None when one day has
    two different rows (Codex 20.12: a duplicate row filled the 20-day volume window and lifted its median)."""
    seen = {}
    for r in rows:
        r = tuple(r)
        if r[0] in seen and seen[r[0]] != r:
            return None
        seen[r[0]] = r
    return [seen[d] for d in sorted(seen)]


def gap_candidates(daily: Dict[str, List[Tuple[str, float, float, float]]], day: str, top: int = 60
                   ) -> List[Tuple[str, float, float]]:
    """daily: symbol -> [(day, open, close, volume)] split-adjusted, ascending. Returns up to `top` (symbol, gap,
    normal 5-minute volume) on `day`, biggest gap first, using only the open of `day` and earlier data."""
    out = []
    for s, rows in daily.items():
        opens = {r[1] for r in rows if r[0] == day}   # on `day` only the open is known (Codex 21.12): a second row
        if len(opens) > 1:                             # with the same open and another close or volume is fine,
            continue                                   # two different opens are not
        rows = _rows_per_day([r for r in rows if r[0] < day])    # only data known on `day`: a clash on a later
                                         # day must not drop an earlier candidate (Codex 21.12)
                                         # Codex 20.12: a repeated day counted twice in the 20-day liquidity window
        if rows is None:
            continue                     # two different bars on one day: the window can't be trusted
        if opens:
            rows.append((day, opens.pop(), None, None))
        idx = next((i for i, r in enumerate(rows) if r[0] == day), None)
        if idx is None or idx < 21:
            continue
        prev = rows[idx - 20:idx]
        pc = prev[-1][2]
        if pc < 5 or median(r[2] * r[3] for r in prev) < 20e6:
            continue
        g = rows[idx][1] / pc - 1
        if 0.04 <= g <= 1.0:
            out.append((s, g, sum(r[3] for r in prev) / 20 / 78))
    out.sort(key=lambda x: -x[1])
    return out[:top]


# ---------------------------------------------------------------- books
def empty_book(kind: str) -> dict:
    rules = {"harmonic": "BAT/GARTLEY/BUTTERFLY/CRAB/CYPHER on daily closes, entry next close, stop/target/40 days, 0.10%/side",
             "opening15": "gap-ups >=4%, break of the 15-minute high 9:45-11:00, stop 15-minute low, out at the close, 0.10%/side"}
    return {"rules": rules[kind], "start": START.isoformat(), "scanned_through": None, "cohorts": [], "tracked_until": "2027-03-21"}


STALE_DAYS = 5          # same as tradinglab.ai_paper.STALE_DAYS


HOLE_DAYS = 10          # a missing stock bar younger than this many SPY days may still arrive (see _recent_hole)


def _ny_day(d) -> Optional[date]:
    """The New York calendar day of a bar's date: a plain date (either ISO form) as is; a timestamp with a time
    zone converted to New York time first (Alpaca's daily bars are stamped at New York midnight, e.g.
    2026-03-12T04:00:00Z, which stays 12.3); a timestamp without a zone is refused. None when unreadable."""
    s = str(d)
    try:
        if "T" not in s and " " not in s:
            return date.fromisoformat(s)
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(_cal.ET).date()


def _one_per_day(rows):
    """(day, close) rows sorted with one row per day (closes that are missing, NaN, infinite or not positive are
    dropped, so the day counts as missing), or None when one day has two different closes
    (Codex 20.12: a repeated row made the losers book count it as a trading day and exit a day early)."""
    out = {}
    for d, p in rows:
        if p is None or not math.isfinite(p) or p <= 0:
            continue                                 # Codex 20.12: a bar with no usable close counts as missing,
                                                     # so the usual waits apply instead of a NaN result
        day = _ny_day(d)                             # Codex 20.12: one key per New York trading day, whatever
        if day is None:                              # the form ("20261224" == "2026-12-24"; a time with an
            continue                                 # offset is moved to New York first); unreadable = missing
        if not _cal.is_trading_day(day):
            continue                                 # Codex 20.12: a bar on an exchange holiday is not a trading
                                                     # day, so no exit (or entry) can land on it
        d = day.isoformat()
        if d in out and out[d] != p:
            return None
        out[d] = p
    return sorted(out.items())


def _recent_hole(stock_days, asof: str, entry_day: str, ex_day: str) -> bool:
    """True when the stock has no bar on an NYSE trading day between the entry and the exit (from the exchange
    calendar, not from SPY's bars, so a day missing from both still counts; holidays don't), and that day is fewer
    than HOLE_DAYS trading days before `asof`: the bar may still arrive, so an exit decided now could differ from a
    full replay (Codex 20.12). An older hole is taken as a day the stock did not trade."""
    have = set(stock_days)
    days = [d.isoformat() for d in _cal.trading_days(date.fromisoformat(entry_day) + timedelta(days=1),
                                                     date.fromisoformat(asof))]
    return any(d <= ex_day and d not in have and len(days) - 1 - i < HOLE_DAYS for i, d in enumerate(days))


def _first_day_recent_gap(signal_day: str, entry_day: str, asof: str) -> bool:
    """True when SPY's first bar after the signal is later than the exchange's first trading day after it, and that
    day is recent: both series may lack it for now, so the entry would land on the wrong day (Codex 20.12)."""
    first = _cal.next_trading_day(date.fromisoformat(signal_day)).isoformat()
    if first >= entry_day:
        return False
    return sum(1 for _ in _cal.trading_days(date.fromisoformat(first) + timedelta(days=1),
                                            date.fromisoformat(asof))) < HOLE_DAYS


def harmonic_update(book: dict, bars: Dict[str, List[Tuple[str, float]]], spy: List[Tuple[str, float]]) -> None:
    """Fill entries and exits of every harmonic trade not closed yet. bars/spy: symbol -> [(day, split-adjusted
    close)] ascending, from the earliest open signal day, all from one fetch.

    Codex 20.12 on collab #1: after a split the entry stored on an earlier run was on the old basis while the stop,
    the target and every later close are on the new one (-44.2% instead of +11.8%). The entry is now re-read from
    this fetch on every run; a fetch without the entry-day bar leaves the trade waiting. A close also waits when SPY
    has no close on the exit day, rather than freezing spy_ret=None. Incremental runs then match a full replay."""
    spy = _one_per_day(spy)
    if spy is None:                                  # Codex 20.12: two different SPY closes on one day
        book["waiting"] = "conflicting_spy_bars"
        return
    book.pop("waiting", None)
    spy_px = dict(spy)
    days_all = [d for d, _ in spy]
    for c in book["cohorts"]:
        for t in c["trades"]:
            if t["status"] == "closed":
                continue
            rows = _one_per_day(bars.get(t["symbol"], []))
            if rows is None:
                t["waiting"] = "conflicting_bars"
                continue
            ser = [(d, p) for d, p in rows if d >= c["signal_day"]]
            after = [d for d in days_all if d > c["signal_day"]]
            if not ser or ser[0][0] != c["signal_day"] or not after:
                if not after:
                    continue
                # Codex 20.12: a signal-day bar that is missing is not a stop in trading. Wait, and count the
                # 10 trading days from the run that first saw it missing (not from the signal), so an old open
                # trade that loses the bar for one run is not closed.
                since = t.setdefault("missing_since", days_all[-1])
                gone = sum(1 for _ in _cal.trading_days(date.fromisoformat(since) + timedelta(days=1),
                                                        date.fromisoformat(days_all[-1])))
                if gone >= HOLE_DAYS:
                    t.pop("missing_since", None)
                    t.update(status="closed", reason="no_bars" if not ser else "no_signal_bar")
                else:
                    t["waiting"] = "signal_bar_missing"
                continue
            t.pop("missing_since", None)
            sig_px = ser[0][1]
            stop, tgt = sig_px * t["stop_ratio"], sig_px * t["target_ratio"]
            nxt = ser[1:]
            if t["status"] == "pending":
                if nxt and nxt[0][0] < after[0]:              # the stock traded on a day SPY's fetch lacks:
                    t["waiting"] = "spy_entry_missing"          # wait rather than close it as no_entry_bar
                    continue
                if _first_day_recent_gap(c["signal_day"], after[0], days_all[-1]):
                    t["waiting"] = "spy_entry_missing"          # the first trading day is missing from both series
                    continue
                if not nxt or nxt[0][0] != after[0]:
                    if len(after) - 1 >= HOLE_DAYS:            # Codex 20.12: close only once the entry day is
                        t.update(status="closed", reason="no_entry_bar")   # old; a later bar alone waits
                    else:
                        t["waiting"] = "entry_bar_missing"
                    continue
                e = nxt[0][1]
                if e <= stop or e >= tgt:
                    t.update(status="closed", reason="past_level_at_entry", entry_day=nxt[0][0])
                    continue
                t.update(status="open", entry_day=nxt[0][0], entry_px=e, spy_entry=spy_px.get(nxt[0][0]))
            e = next((p for d, p in ser if d == t["entry_day"]), None)
            if e is None:
                t["waiting"] = "entry_bar_missing"
                continue
            if abs(e / t["entry_px"] - 1) > 1e-9:
                t["rebased"] = round(t["entry_px"] / e, 6)
            t["entry_px"] = e
            if not spy_px.get(t["entry_day"]):           # Codex 20.12: without SPY's entry-day close in this
                t["waiting"] = "spy_entry_missing"       # fetch, the stored one may be on an older basis than
                continue                                 # the exit close, so nothing is decided this run
            t["spy_entry"] = spy_px[t["entry_day"]]
            t.pop("waiting", None)
            later = [x for x in ser if x[0] > t["entry_day"]]
            ex_day, ex_px, why = run_harmonic_trade(e, stop, tgt, later)
            if ex_day is None:
                if later:
                    t.update(last_day=later[-1][0], last_px=later[-1][1], ret_open=round(later[-1][1] / e - 1 - 2 * COST, 5))
                continue
            if _recent_hole([d for d, _ in later], max(days_all[-1], ex_day), t["entry_day"], ex_day):
                t["waiting"] = "stock_bar_missing"
                continue
            spy_exit = spy_px.get(ex_day)
            if not spy_exit:
                t["waiting"] = "spy_exit_missing"
                continue
            t.update(status="closed", exit_day=ex_day, exit_px=ex_px, reason=why, ret=round(ex_px / e - 1 - 2 * COST, 5),
                     spy_ret=round(spy_exit / t["spy_entry"] - 1, 5) if t.get("spy_entry") else None)
            for k in ("ret_open", "last_day", "last_px"):
                t.pop(k, None)
