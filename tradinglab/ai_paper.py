"""AI paper book (owner 19.12: "כן, להוסיף"): every 4 weeks the frozen AI model picks 20 US stocks among the 500
most traded, and the book only RECORDS what would have happened, against SPY over the same days.

Paper only: no orders, no broker calls, no change to any risk setting or to the live books. Stdlib only.

Rules are the ones tested in experiments/ai_daily_edge.py --top 500, variant V3, frozen before any forward data:
  signal at the close of the last trading day of an anchor week (every 28 days from Friday 2026-12-18);
  entry at the NEXT trading day's close; exits on closes only: stop at -7% from entry, trailing stop 15% below the
  highest close since entry, otherwise out after 60 trading days; a stock that stops trading is sold at its last
  close. Cost 0.25% per side. Benchmark: SPY close-to-close over the same entry..exit days.
The verdict needs fresh data: the history 2019-2026 was already used twice, so only these forward trades count.
"""
import json
import math
import os
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from .core import calendar as _cal

ANCHOR = date(2026, 12, 18)
EVERY_DAYS = 28
TOP_N = 20
STOP = -0.07
TRAIL = 0.15
MAX_DAYS = 60
COST = 0.0025
STALE_DAYS = 5          # no bar for this many SPY trading days while held -> treat as stopped trading
BOOK_DIR = os.path.join("lab", "ai_paper")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "ai_paper_v3_top500.json")


# ---------------------------------------------------------------- frozen model (exported sklearn trees)
class TreeModel:
    """Pure-python predictor for a HistGradientBoostingClassifier exported by experiments/ai_paper_train.py."""

    def __init__(self, doc: dict):
        self.features: List[str] = doc["features"]
        self.baseline: float = float(doc["baseline"])
        self.trees: List[List[list]] = doc["trees"]        # node = [is_leaf, value, feature, threshold, nan_left, l, r]
        self.meta = {k: v for k, v in doc.items() if k not in ("trees", "selftest")}
        self.selftest = doc.get("selftest") or []

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "TreeModel":
        with open(path) as fh:
            m = cls(json.load(fh))
        m.check()
        return m

    def raw(self, x: Sequence[float]) -> float:
        s = self.baseline
        for nodes in self.trees:
            i = 0
            while True:
                n = nodes[i]
                if n[0]:
                    s += n[1]
                    break
                v = x[n[2]]
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    i = n[5] if n[4] else n[6]
                else:
                    i = n[5] if v <= n[3] else n[6]
        return s

    def proba(self, x: Sequence[float]) -> float:
        z = self.raw(x)
        return 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0

    def check(self, tol: float = 1e-6) -> None:
        """The export carries rows scored by sklearn itself; refuse to run if this predictor disagrees."""
        for row in self.selftest:
            p = self.proba(row["x"])
            if abs(p - row["p"]) > tol:
                raise ValueError(f"model self-test failed: {p} vs {row['p']}")


# ---------------------------------------------------------------- calendar
def signal_due(day: date) -> bool:
    """True if `day` falls in an anchor week (Mon..Sun of ANCHOR + 28k days, k >= 0)."""
    d = (day - ANCHOR).days
    if d < -4:
        return False
    k = round(d / EVERY_DAYS)
    anchor_k = ANCHOR + timedelta(days=EVERY_DAYS * k)
    return k >= 0 and abs((day - anchor_k).days) <= 4 and day.isocalendar()[:2] == anchor_k.isocalendar()[:2]


def anchor_week_of(day: date) -> Optional[date]:
    d = (day - ANCHOR).days
    k = round(d / EVERY_DAYS)
    a = ANCHOR + timedelta(days=EVERY_DAYS * k)
    return a if k >= 0 and day.isocalendar()[:2] == a.isocalendar()[:2] else None


# ---------------------------------------------------------------- one trade under the V3 rules
def run_trade(entry_px: float, closes: Sequence[Tuple[str, float]]) -> Tuple[Optional[str], Optional[float], str]:
    """closes: (day, close) AFTER the entry day, in order. Returns (exit_day, exit_px, reason) or (None, None, 'open')."""
    peak = entry_px
    for n, (d, p) in enumerate(closes, start=1):
        peak = max(peak, p)
        if p <= entry_px * (1 + STOP):
            return d, p, "stop"
        if p <= peak * (1 - TRAIL):
            return d, p, "trail"
        if n >= MAX_DAYS:
            return d, p, "time"
    return None, None, "open"


def net(entry_px: float, exit_px: float) -> float:
    return exit_px / entry_px - 1 - 2 * COST


# ---------------------------------------------------------------- the book
def empty_book() -> dict:
    return {"rules": {"anchor": ANCHOR.isoformat(), "every_days": EVERY_DAYS, "top": TOP_N, "universe": 500,
                      "stop": STOP, "trail": TRAIL, "max_days": MAX_DAYS, "cost_per_side": COST},
            "cohorts": []}


def load_book(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return empty_book()


def save_book(book: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(book, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def add_cohort(book: dict, signal_day: str, picks: List[Tuple[str, float]], model_meta: Optional[dict] = None) -> bool:
    if any(c["signal_day"] == signal_day for c in book["cohorts"]):
        return False
    book["cohorts"].append({"signal_day": signal_day, "model": (model_meta or {}).get("name"),
                            "trades": [{"symbol": s, "score": round(sc, 5), "status": "pending"} for s, sc in picks]})
    return True


def _same_basis(t: dict, ser: List[Tuple[str, float]], spy_px: Dict[str, float]) -> bool:
    """Put an open trade's entry price and its SPY entry on the basis of the prices fetched now.
    Alpaca's split adjustment is applied to the whole history as of the fetch, so after a split (or a reverse split)
    the entry stored on an earlier run is on the old basis while every later close is on the new one. Re-reading the
    entry day's close from the same fetch keeps incremental runs equal to a full replay. The factor is logged.
    Returns False when this fetch has no bar on the entry day (Codex 20.12): the basis can't be checked, so the
    trade waits untouched for a run that has it, rather than mixing an old entry with new closes."""
    if not ser or ser[0][0] != t.get("entry_day") or not spy_px.get(t.get("entry_day")):
        t["waiting"] = "entry_bar_missing"
        return False
    t.pop("waiting", None)
    new, old = ser[0][1], t.get("entry_px")
    if old and abs(new / old - 1) > 1e-9:
        t["rebased"] = round(old / new, 6)
    t["entry_px"] = new
    t["spy_entry"] = spy_px[t["entry_day"]]
    return True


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


def update(book: dict, bars: Dict[str, List[Tuple[str, float]]], spy: List[Tuple[str, float]]) -> None:
    """bars/spy: symbol -> [(day 'YYYY-MM-DD', split-adjusted close)] ascending. Fills entries and exits in place.
    Each decision uses that day's close only, so running it late gives the same result as running it daily."""
    spy = _one_per_day(spy)
    if spy is None:                                  # Codex 20.12: two different SPY closes on one day; dict()
        book["waiting"] = "conflicting_spy_bars"     # would keep whichever came last, so nothing moves this run
        return
    book.pop("waiting", None)
    spy_days = [d for d, _ in spy]
    spy_px = dict(spy)
    last_spy = spy_days[-1] if spy_days else None
    for c in book["cohorts"]:
        after = [d for d in spy_days if d > c["signal_day"]]
        if not after:
            continue
        entry_day = after[0]
        for t in c["trades"]:
            if t["status"] == "closed":
                continue
            first = next((d for d, _ in _one_per_day(bars.get(t["symbol"], [])) or [] if d > c["signal_day"]), None)
            if first and first < entry_day:          # Codex 20.12: the stock traded on a day this SPY fetch lacks,
                t["waiting"] = "spy_entry_missing"   # so after[0] is not the first trading day: wait, fix nothing
                continue
            if _first_day_recent_gap(c["signal_day"], entry_day, spy_days[-1]):
                t["waiting"] = "spy_entry_missing"   # Codex 20.12: the first trading day is missing from both series
                continue
            if t["status"] == "open" and t.get("entry_day") != entry_day:
                t["status"] = "pending"              # entry was fixed on a day that is not the first one: redo it
            rows = _one_per_day(bars.get(t["symbol"], []))
            if rows is None:
                t["waiting"] = "conflicting_bars"
                continue
            ser = [(d, p) for d, p in rows if d >= entry_day]
            if t["status"] == "pending":
                if not ser or ser[0][0] != entry_day:
                    if len(after) - 1 >= HOLE_DAYS:          # Codex 20.12: close only once the entry day is old
                        t.update(status="closed", reason="no_entry_bar", entry_day=None)
                    else:                                    # enough that its bar won't come; a later bar alone
                        t["waiting"] = "entry_bar_missing"   # no longer closes it
                    continue
                t.update(status="open", entry_day=entry_day, entry_px=ser[0][1], spy_entry=spy_px.get(entry_day))
            if not _same_basis(t, ser, spy_px):
                continue
            entry = t["entry_px"]
            ex_day, ex_px, why = run_trade(entry, ser[1:])
            if why == "open" and ser:
                held = [d for d in spy_days if d > ser[-1][0]]
                if len(held) >= STALE_DAYS:                     # stopped trading: out at its last close
                    ex_day, ex_px, why = ser[-1][0], ser[-1][1], "stopped_trading"
            if why == "open":
                last = ser[-1] if ser else (entry_day, entry)
                t.update(last_day=last[0], last_px=last[1], ret_open=round(net(entry, last[1]), 5))
                continue
            if why != "stopped_trading" and _recent_hole([d for d, _ in ser], max(spy_days[-1], ex_day), t["entry_day"], ex_day):
                t["waiting"] = "stock_bar_missing"
                continue
            spy_exit = spy_px.get(ex_day)
            if not spy_exit:                                  # Codex 20.12: no SPY close on the exit day in this
                t["waiting"] = "spy_exit_missing"             # fetch; an earlier day's close would freeze a wrong
                continue                                      # benchmark, so the close waits for a full fetch
            t.update(status="closed", exit_day=ex_day, exit_px=ex_px, reason=why, ret=round(net(entry, ex_px), 5),
                     spy_ret=round(spy_exit / t["spy_entry"] - 1, 5) if t.get("spy_entry") else None)
            for k in ("ret_open", "last_day", "last_px"):            # open-trade fields, stale once closed
                t.pop(k, None)


# ---------------------------------------------------------------- second paper strategy: the week's losers
# Owner 19.12 "כן, להוסיף" after experiments/blindspot.py: every week the 20 US stocks with the worst 5-day return
# (raw close >= $5, 20-day median dollar volume >= $20M), entry at the next close, out 5 closes later. Cost 0.10% per
# side (realistic for these names at a commission-free broker). Paper only: logged, never traded.
LOSERS_N = 20
LOSERS_HOLD = 5
LOSERS_COST = 0.001


def empty_losers_book() -> dict:
    return {"rules": {"every": "week (last trading day)", "top": LOSERS_N, "rank": "worst 5-day return",
                      "universe": "raw close >= $5, 20-day median dollar volume >= $20M", "hold_days": LOSERS_HOLD,
                      "cost_per_side": LOSERS_COST}, "cohorts": []}


def update_fixed(book: dict, bars: Dict[str, List[Tuple[str, float]]], spy: List[Tuple[str, float]],
                 hold: int = LOSERS_HOLD, cost: float = LOSERS_COST) -> None:
    """Entry at the first close after the signal day, out `hold` closes later (or at the last close of a stock
    that stops trading). Same bookkeeping fields as update(), so summary() and report_md() work on both books."""
    spy = _one_per_day(spy)
    if spy is None:                                  # Codex 20.12: two different SPY closes on one day; dict()
        book["waiting"] = "conflicting_spy_bars"     # would keep whichever came last, so nothing moves this run
        return
    book.pop("waiting", None)
    spy_days = [d for d, _ in spy]
    spy_px = dict(spy)
    for c in book["cohorts"]:
        after = [d for d in spy_days if d > c["signal_day"]]
        if not after:
            continue
        entry_day = after[0]
        for t in c["trades"]:
            if t["status"] == "closed":
                continue
            first = next((d for d, _ in _one_per_day(bars.get(t["symbol"], [])) or [] if d > c["signal_day"]), None)
            if first and first < entry_day:          # Codex 20.12: the stock traded on a day this SPY fetch lacks,
                t["waiting"] = "spy_entry_missing"   # so after[0] is not the first trading day: wait, fix nothing
                continue
            if _first_day_recent_gap(c["signal_day"], entry_day, spy_days[-1]):
                t["waiting"] = "spy_entry_missing"   # Codex 20.12: the first trading day is missing from both series
                continue
            if t["status"] == "open" and t.get("entry_day") != entry_day:
                t["status"] = "pending"              # entry was fixed on a day that is not the first one: redo it
            rows = _one_per_day(bars.get(t["symbol"], []))
            if rows is None:
                t["waiting"] = "conflicting_bars"
                continue
            ser = [(d, p) for d, p in rows if d >= entry_day]
            if t["status"] == "pending":
                if not ser or ser[0][0] != entry_day:
                    if len(after) - 1 >= HOLE_DAYS:          # Codex 20.12: same as in update()
                        t.update(status="closed", reason="no_entry_bar", entry_day=None)
                    else:
                        t["waiting"] = "entry_bar_missing"
                    continue
                t.update(status="open", entry_day=entry_day, entry_px=ser[0][1], spy_entry=spy_px.get(entry_day))
            if not _same_basis(t, ser, spy_px):
                continue
            entry = t["entry_px"]
            later = ser[1:]
            ex = None
            if len(later) >= hold:
                ex = (later[hold - 1][0], later[hold - 1][1], "time")
            elif ser and len([d for d in spy_days if d > ser[-1][0]]) >= STALE_DAYS:
                ex = (ser[-1][0], ser[-1][1], "stopped_trading")
            if not ex:
                last = ser[-1] if ser else (entry_day, entry)
                t.update(last_day=last[0], last_px=last[1], ret_open=round(last[1] / entry - 1 - 2 * cost, 5))
                continue
            if ex[2] == "time" and _recent_hole([d for d, _ in ser], max(spy_days[-1], ex[0]), t["entry_day"], ex[0]):
                t["waiting"] = "stock_bar_missing"
                continue
            spy_exit = spy_px.get(ex[0])
            if not spy_exit:                                  # Codex 20.12: same as in update()
                t["waiting"] = "spy_exit_missing"
                continue
            t.update(status="closed", exit_day=ex[0], exit_px=ex[1], reason=ex[2],
                     ret=round(ex[1] / entry - 1 - 2 * cost, 5),
                     spy_ret=round(spy_exit / t["spy_entry"] - 1, 5) if t.get("spy_entry") else None)
            for k in ("ret_open", "last_day", "last_px"):            # open-trade fields, stale once closed
                t.pop(k, None)


def pick_losers(closes: Dict[str, List[Tuple[str, float, float, float]]], signal_day: str) -> List[Tuple[str, float]]:
    """closes: symbol -> [(day, split close, raw close, volume)] ascending, up to signal_day. Returns the 20 worst
    5-day returns among eligible names, as (symbol, 5-day return)."""
    from statistics import median
    out = []
    for s, rows in closes.items():
        rows = [r for r in rows if r[0] <= signal_day]
        if len(rows) < 21 or rows[-1][0] != signal_day:
            continue
        dv = median(r[2] * r[3] for r in rows[-20:])
        if rows[-1][2] < 5 or dv < 20e6:
            continue
        out.append((s, rows[-1][1] / rows[-6][1] - 1))
    out.sort(key=lambda x: x[1])
    return [(s, round(r, 5)) for s, r in out[:LOSERS_N]]


def summary(book: dict) -> dict:
    closed = [t for c in book["cohorts"] for t in c["trades"] if t["status"] == "closed" and "ret" in t]
    opened = [t for c in book["cohorts"] for t in c["trades"] if t["status"] == "open"]
    r = [t["ret"] for t in closed]
    w = [x for x in r if x > 0]
    l = [x for x in r if x <= 0]
    s = [t["spy_ret"] for t in closed if t.get("spy_ret") is not None]
    out = {"cohorts": len(book["cohorts"]), "closed_trades": len(r), "open_trades": len(opened)}
    if r:
        out.update(win_rate=round(len(w) / len(r), 3), avg_win=round(sum(w) / len(w), 4) if w else None,
                   avg_loss=round(sum(l) / len(l), 4) if l else None,
                   profit_factor=round(sum(w) / -sum(l), 3) if l and sum(l) < 0 else None,
                   expectancy=round(sum(r) / len(r), 4),
                   spy_same_days=round(sum(s) / len(s), 4) if s else None)
    # weeks that count toward the 20-separate-weeks rule: cohorts whose trades have all closed
    out["finished_cohorts"] = sum(1 for c in book["cohorts"] if c["trades"] and all(t["status"] == "closed" for t in c["trades"]))
    return out


def report_md(book: dict, title: str = "# ספר נייר של הבינה (רק רישום, בלי כסף)",
              rules: str = "כל 4 שבועות: 20 המניות שהבינה מדרגת ראשונות מתוך 500 הסחירות ביותר. עצירת הפסד 7%, "
                           "עצירה נגררת 15%, עד 60 ימי מסחר. עמלה 0.25% לכל צד. מול S&P באותם ימים.") -> str:
    s = summary(book)
    lines = [title, "", rules, "",
             f"- קבוצות: {s['cohorts']} (הסתיימו: {s['finished_cohorts']}, צריך לפחות 20 לפני מסקנה)",
             f"- עסקאות סגורות: {s['closed_trades']}, פתוחות: {s['open_trades']}"]
    if s["closed_trades"]:
        lines += [f"- אחוז הצלחה: {s['win_rate']:.0%}",
                  f"- ממוצע לעסקה אחרי עמלות: {s['expectancy']:+.2%}, S&P באותם ימים: "
                  + (f"{s['spy_same_days']:+.2%}" if s.get("spy_same_days") is not None else "-")]
    for c in book["cohorts"][-3:]:
        lines += ["", f"## איתות {c['signal_day']}"]
        for t in c["trades"]:
            if t["status"] == "closed" and "ret" in t:
                lines.append(f"- {t['symbol']}: נסגר {t['exit_day']} ({t['reason']}), {t['ret']:+.2%}")
            elif t["status"] == "open":
                lines.append(f"- {t['symbol']}: פתוח מ-{t['entry_day']}, כרגע {t.get('ret_open', 0):+.2%}")
            elif t["status"] == "closed":
                lines.append(f"- {t['symbol']}: לא נכנס ({t.get('reason', '')})")
            else:
                lines.append(f"- {t['symbol']}: מחכה לכניסה")
    return "\n".join(lines) + "\n"
