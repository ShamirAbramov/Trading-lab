"""Daily "missed moves" report (owner 14.12: "אנחנו רק בהפסדים ויש תזוזות יפות בשוק").

After each close (Tel Aviv after 17:40 Israel, New York after its close) list the day's biggest movers among liquid
stocks and, for each one, whether the opening-momentum setups would have caught it in real time: which setup, at
what time and price, with what stop, and what it would have made after costs (target 2x the risk, else out at the
close). Next to the movers it also scores EVERY signal those setups gave that day on all liquid stocks, because
looking only at the winners after the fact flatters any method. Record-only: it never trades.

Setups (long only, 5-minute candles, entries use only candles up to that moment, price above VWAP at entry):
  orb5      break of the first 5-minute candle's high (first 2 hours); stop at that candle's low
  pullback  a first push of 2%+ above the open in the first 30 min, a dip of 20-60% of it that holds VWAP,
            then a break of the previous candle's high; stop at the dip low
  vwap      up 2%+ on the day, closes under VWAP, then back above: enter on the next candle; stop at the dip low
"""
import os
import re
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from .core.io import read_json, write_json

IL = ZoneInfo("Asia/Jerusalem")
ET = ZoneInfo("America/New_York")
SETUPS = ("orb5", "pullback", "vwap")
SETUP_HE = {"orb5": "פריצת 5 הדקות הראשונות", "pullback": "תיקון ראשון", "vwap": "חזרה מעל VWAP"}
COST = {"tase": 0.35, "us": 0.25}                 # round trip incl. spread and slippage, % of the trade
MIN_TURN = {"tase": 2e6, "us": 2e7}               # liquid enough: day turnover in ILS / USD
TOP = 10
TASE_PAGES = ["TA-35_Index", "TA-125_Index", "TA-90_Index"]


def _dir(home):
    d = os.path.join(home, "missed")
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------ universe
def tase_tickers(home: str, http=None, now: Optional[datetime] = None) -> List[str]:
    """Tel Aviv index members from the Wikipedia index pages, cached for a week (lab/tase_universe.json)."""
    path = os.path.join(home, "tase_universe.json")
    doc = read_json(path) or {}
    now = now or datetime.now(timezone.utc)
    if doc.get("symbols") and doc.get("updated", "") >= (now - timedelta(days=7)).isoformat():
        return doc["symbols"]
    if http is None:
        from .data.http import HttpClient
        http = HttpClient()
    found = set()
    for p in TASE_PAGES:
        try:
            txt = http.get(f"https://en.wikipedia.org/w/index.php?title={p}&action=raw", ttl=0).decode("utf-8", "replace")
        except Exception:
            continue
        found |= set(re.findall(r"(?:TASE|tase)\s*[|:]\s*([A-Z][A-Z0-9.]{1,7})", txt))
        found |= set(re.findall(r"\|\s*([A-Z]{2,6})\s*(?:\|\||\n)", txt))
    if not found:
        return doc.get("symbols") or []
    syms = sorted(s + ".TA" for s in found)
    write_json(path, dict(updated=now.isoformat(), symbols=syms))
    return syms


# ------------------------------------------------------------------ setups
def vwap(bars) -> List[float]:
    pv = v = 0.0
    out = []
    for b in bars:
        tp = (b.high + b.low + b.close) / 3
        pv += tp * (b.volume or 0)
        v += b.volume or 0
        out.append(pv / v if v else tp)
    return out


def signals(bars) -> Dict[str, tuple]:
    """{setup: (index, entry, stop)} from candles up to each point only."""
    out: Dict[str, tuple] = {}
    if len(bars) < 2:              # each setup checks its own minimum below (orb5: 2 candles, vwap: 5, pullback: 3)
        return out
    vw = vwap(bars)
    o = bars[0].open
    above = lambda i, e: e > vw[max(0, i - 1)]          # noqa: E731
    hi, lo = bars[0].high, bars[0].low
    for j in range(1, min(len(bars), 25)):
        if bars[j].high > hi:
            e = max(hi, bars[j].open)
            if above(j, e):
                out["orb5"] = (j, e, lo)
            break
    push_hi, push_j = None, None
    for j in range(min(len(bars), 6)):
        if bars[j].high >= o * 1.02 and (push_hi is None or bars[j].high > push_hi):
            push_hi, push_j = bars[j].high, j
    if push_hi:
        move, dip = push_hi - o, None
        for j in range(push_j + 1, min(len(bars), 18)):
            b = bars[j]
            if b.high > push_hi and dip is None:
                push_hi, push_j, move = b.high, j, b.high - o
                continue
            dip = b.low if dip is None else min(dip, b.low)
            depth = (push_hi - dip) / move if move else 0
            if depth > 0.6 or b.close < vw[j]:
                break
            if j + 1 < len(bars) and depth >= 0.2 and bars[j + 1].high > b.high:
                e = max(b.high, bars[j + 1].open)
                if above(j + 1, e):
                    out["pullback"] = (j + 1, e, dip)
                break
    dipped, dip_low = False, None
    for j in range(3, len(bars) - 1):
        b = bars[j]
        if b.close < vw[j] and b.close > o:
            dipped, dip_low = True, min(dip_low or b.low, b.low)
        elif dipped and b.close > vw[j] and b.close >= o * 1.02:
            out["vwap"] = (j + 1, bars[j + 1].open, dip_low)
            break
        if dipped:
            dip_low = min(dip_low, b.low)
    return out


def run_trade(bars, i, e, stop, target):
    for k, b in enumerate(bars[i:]):
        if (b.low <= stop) if k else (b.close <= stop):          # entry candle: its low may predate the entry
            return 100 * ((min(stop, b.open) if k else stop) / e - 1), "stop"
        if target and b.high >= target:
            return 100 * (max(target, b.open if k else target) / e - 1), "target"
    return 100 * (bars[-1].close / e - 1), "close"


def trades_for(bars, cost: float, tz) -> List[dict]:
    out = []
    for s, (i, e, stop) in signals(bars).items():
        risk = 100 * (1 - stop / e) if e else 0
        if not (0.3 <= risk <= 6):
            continue
        r, how = run_trade(bars, i, e, stop, e * (1 + 2 * risk / 100))
        out.append(dict(setup=s, setup_he=SETUP_HE[s], at=bars[i].time.astimezone(tz).strftime("%H:%M"),
                        entry=round(e, 4), stop=round(stop, 4), risk_pct=round(risk, 2),
                        ret_pct=round(r - cost, 2), how=how))
    return sorted(out, key=lambda t: t["at"])


# ------------------------------------------------------------------ the report
def session_bars(bars, market: str, d: date):
    tz = IL if market == "tase" else ET
    lo, hi = ((9, 59), (17, 15)) if market == "tase" else ((9, 30), (16, 0))
    return [b for b in bars if b.time.astimezone(tz).date() == d and lo <= (b.time.astimezone(tz).hour,
                                                                            b.time.astimezone(tz).minute) < hi]


def analyse(market: str, d: date, series: Dict[str, list], robot: Dict[str, str], names: Optional[dict] = None) -> dict:
    """series: {symbol: 5-minute bars covering d and the day before}; robot: {symbol: what the robot did}."""
    tz = IL if market == "tase" else ET
    cost = COST[market]
    rows, all_trades = [], []
    for sym, bars in series.items():
        day = session_bars(bars, market, d)
        prev = [b for b in bars if b.time.astimezone(tz).date() < d]
        if len(day) < 12 or not prev:
            continue
        pc = prev[-1].close
        # Yahoo quotes most Tel Aviv shares in agorot: turnover in ILS = price * volume / 100
        turn = sum(b.close * (b.volume or 0) for b in day) / (100 if market == "tase" else 1)
        if turn < MIN_TURN[market] or not pc:
            continue
        o, c = day[0].open, day[-1].close
        hi, lo = max(b.high for b in day), min(b.low for b in day)
        tr = trades_for(day, cost, tz)
        for t in tr:
            all_trades.append(dict(t, symbol=sym))
        base = sym.replace(".TA", "")
        rows.append(dict(symbol=sym, name=(names or {}).get(base) or (names or {}).get(sym) or base,
                         chg_pct=round(100 * (c / pc - 1), 2), gap_pct=round(100 * (o / pc - 1), 2),
                         run_up_pct=round(100 * (hi / o - 1), 2), drop_pct=round(100 * (lo / o - 1), 2),
                         turnover=round(turn), caught=tr[0] if tr else None, signals=tr,
                         robot=robot.get(base) or robot.get(sym)))
    movers = sorted(rows, key=lambda r: -max(abs(r["chg_pct"]), r["run_up_pct"]))[:TOP]
    up = [m for m in movers if m["run_up_pct"] >= 3]
    caught = [m for m in up if m["caught"]]
    summ = dict(stocks=len(rows), movers_up=len(up), caught=len(caught),
                caught_ret=round(sum(m["caught"]["ret_pct"] for m in caught), 2),
                all_signals=len(all_trades), all_ret_sum=round(sum(t["ret_pct"] for t in all_trades), 2),
                all_ret_avg=round(mean(t["ret_pct"] for t in all_trades), 3) if all_trades else None,
                all_wins=sum(1 for t in all_trades if t["ret_pct"] > 0))
    by = {}
    for s in SETUPS:
        ts = [t for t in all_trades if t["setup"] == s]
        if ts:
            by[s] = dict(n=len(ts), sum=round(sum(t["ret_pct"] for t in ts), 2), wins=sum(1 for t in ts if t["ret_pct"] > 0))
    summ["by_setup"] = by
    return dict(market=market, day=d.isoformat(), cost_pct=cost, movers=movers, summary=summ)


def run(home: str, market: str, provider, d: date, symbols: List[str], robot: Dict[str, str],
        names: Optional[dict] = None, notes: Optional[List[str]] = None, now: Optional[datetime] = None) -> dict:
    from .core.parallel import pmap
    got = pmap(lambda s: provider.intraday(s, "5m", 5), symbols, workers=8)
    series = {s: ser.bars for s, (ok, ser) in got.items() if ok and getattr(ser, "bars", None)}
    doc = analyse(market, d, series, robot, names)
    doc["summary"]["requested"] = len(symbols)
    doc["summary"]["received"] = len(series)
    doc["notes"] = notes or []
    doc["made_at"] = (now or datetime.now(timezone.utc)).isoformat()
    write_json(os.path.join(_dir(home), f"{d.isoformat()}-{market}.json"), doc)
    return doc


def latest(home: str, n: int = 10) -> dict:
    d = _dir(home)
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))[-n:]
    return dict(reports=[read_json(os.path.join(d, f)) for f in reversed(files)])


def phone_text(doc: dict) -> tuple:
    s = doc["summary"]
    mk = "תל אביב" if doc["market"] == "tase" else "ניו יורק"
    if not s.get("stocks"):
        # no usable data is not "nothing moved": say so instead of reporting 0 movers
        got = f" (התקבלו נתונים ל-{s.get('received', 0)} מתוך {s['requested']} מניות)" if s.get("requested") else ""
        return (f"⚠️ {mk}: אין נתונים לדוח ההזדמנויות שפוספסו",
                "\n".join([f"לא התקבלו נתוני מסחר של היום{got}, אז אין דוח. זה לא אומר שאף מניה לא עלתה."]
                          + doc.get("notes", [])))
    title = f"📈 {mk}: {s['movers_up']} מניות עלו 3%+ ממחיר הפתיחה, השיטות היו תופסות {s['caught']}"
    lines = []
    for m in doc["movers"][:6]:
        c = m["caught"]
        got = (f"{c['setup_he']} ב-{c['at']}, {'+' if c['ret_pct'] >= 0 else ''}{c['ret_pct']:.1f}%" if c else "לא היה איתות")
        lines.append(f"{m['name']}: {m['chg_pct']:+.1f}% (שיא +{m['run_up_pct']:.1f}%) · {got}")
    if s["all_signals"]:
        lines.append(f"כל האיתותים היום ({s['all_signals']}): {s['all_wins']} ברווח, סה\"כ {s['all_ret_sum']:+.1f}% אחרי עלויות")
    return title, "\n".join(lines + doc.get("notes", []))
