"""Opening momentum in New York, virtual money (owner 14.12: pasted the guide, then "כן, להפעיל היום").

Its own ₪20,000 virtual account, separate from the robot. Every ~2 minutes from the live loop:
  pre-market 08:00-09:29 ET (15:00-16:29 Israel): scan for "stocks in play": price $5-100, gap 3%+ from yesterday's
      close, pre-market volume 200k+ shares (Yahoo shows none: then $20M+ normal daily turnover, see pick()); keep the top 5 by gap x dollar volume. One phone message ~09:15 ET.
  09:30-15:55 ET: on each watched stock, on closed 5-minute candles only, look for the guide's setups:
      orb5      break of the first 5-minute candle's high (first 2 hours); stop at that candle's low
      gapgo     break of the pre-market high in the first 30 min; stop at the lowest low so far
      pullback  first push of 2%+ above the open in the first 30 min, a dip of 20-60% of it that holds VWAP, then a
                break of the previous candle's high; stop at the dip low
      vwap      up 2%+ on the day, closes under VWAP, then back above; stop at the dip low
    Entry only above VWAP, with SPY above its own open ("market strength"), and relative volume of the first candle
    2x+ the same candle on the previous days. Risk 0.5% of the account per trade (size = risk / stop distance,
    at most half the account), target 2x the risk, at most 3 trades open, one trade per stock per day,
    and new entries only until 11:30 ET (18:30 Israel), two hours after the open (owner 14.12).
  Exits: stop, target, or the 15:55 candle's close. Each entry and exit goes to the phone with the reason.
The guide's thresholds are starting points, not proven: the backtest (experiments/opening_momentum.py) runs in
parallel. Nothing here touches a real broker.
"""
import os
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Dict, List, Optional

from .core import calendar as cal
from .core.io import read_json, write_json
from .missed import vwap  # noqa: F401

START_ILS = 20000.0
RISK = 0.005
MAX_POS = 0.5
MAX_OPEN = 3
ENTRY_UNTIL = 11 * 60 + 30        # owner 14.12: "נכנסים לעסקאות עד שעתיים אחרי פתיחת המסחר, לא נכנסים אחרי זה"
TOP = 15                    # owner 14.12: "היינו אמורים לראות את זה ולא לדלג" (SKYD was 6th and was cut)
COST = 0.0015                     # per side estimate (spread + slippage + commission), counted in the result
INDEXES = ("SPY", "QQQ")
INDEX_HE = {"SPY": "S&P 500", "QQQ": "נאסד״ק 100"}
SETUP_HE = {"orb5": "פריצת 5 הדקות הראשונות", "gapgo": "פריצת השיא של לפני הפתיחה", "pullback": "תיקון ראשון",
            "vwap": "חזרה מעל VWAP"}


VARIANTS = {"": "", "novol": " [בלי סינון נפח]"}      # "novol": owner 14.12 "עזוב את הנפח" - same rules, no RVOL gate


def path(home, variant=""):
    return os.path.join(home, f"opening_{variant}.json" if variant else "opening.json")


def load(home, variant="") -> dict:
    doc = read_json(path(home, variant)) or {}
    doc.setdefault("start_ils", START_ILS)
    doc.setdefault("cash_ils", START_ILS)
    doc.setdefault("days", {})
    doc.setdefault("closed", [])
    return doc


def save(home, doc, now, variant=""):
    doc["updated"] = now.isoformat()
    closed = doc["closed"]
    doc["summary"] = dict(trades=len(closed), wins=sum(1 for t in closed if t["pnl_ils"] > 0),
                          pnl_ils=round(sum(t["pnl_ils"] for t in closed), 2),
                          equity_ils=round(doc["cash_ils"] + sum(t["size_ils"] for d in doc["days"].values()
                                                                for t in (d.get("trades") or {}).values() if not t.get("exit")), 2))
    write_json(path(home, variant), doc)


def mkt_line(m: Optional[dict]) -> str:
    if not m:
        return ""
    return " · ".join(f"{INDEX_HE.get(k, k)} {v['chg_pct']:+.2f}%" + (f" ({'מעל' if v['above_vwap'] else 'מתחת ל'}VWAP)" if 'above_vwap' in v else "")
                      for k, v in m.items())


# ------------------------------------------------------------------ pre-market scanner
def pick(snap: Dict[str, dict], liq: Optional[Dict[str, float]] = None, now: Optional[datetime] = None) -> List[dict]:
    """Yahoo reports zero pre-market volume (checked 14.12 on 400 stocks), so the guide's "200k shares before the
    open" can't be read there. When the volume is missing, a stock passes only if it is liquid on normal days
    ($20M+ a day) and its pre-market price is fresh (traded in the last 30 minutes). The first candle's volume
    (2x+ normal) is checked again at the open before any entry."""
    rows = []
    for s, v in snap.items():
        p, g, vol = v.get("price"), v.get("gap_pct"), v.get("volume") or 0
        if not p or g is None or not (5 <= p <= 100) or g < 3:
            continue
        if vol:
            if vol < 200_000:
                continue
        else:
            dv = (liq or {}).get(s, 0)
            fresh = True
            if now and v.get("time"):
                fresh = (now - datetime.fromisoformat(v["time"])).total_seconds() <= 1800
            if dv < 2e7 or not fresh:
                continue
        dv = (liq or {}).get(s, 0)
        rows.append(dict(symbol=s, price=round(p, 2), gap_pct=round(g, 2), pm_volume=int(vol) or None, price_check=v.get("price_check"),
                         pm_dollar=round(p * vol), day_dollar=round(dv) or None, prev_close=v.get("prev_close")))
    rows.sort(key=lambda r: -(r["gap_pct"] * min(r["pm_dollar"] or r["day_dollar"] or 0, 5e7)))
    return rows[:TOP]


def alpaca_premarket(syms: List[str], now: datetime, alpaca=None) -> Dict[str, dict]:
    """Pre-market volume and last price from Alpaca's free data (all US exchanges, available 15 minutes late),
    for the stocks that gap. Turns on by itself once the secrets ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY exist;
    without them it returns {} and the scan works on Yahoo alone (owner 14.12: "לא נסתמך רק על יאהו")."""
    if alpaca is None:
        from .data.alpaca import AlpacaData
        alpaca = AlpacaData()
    if not syms or not alpaca.available:
        return {}
    et = now.astimezone(cal.ET)
    start = et.replace(hour=4, minute=0, second=0, microsecond=0)
    end = now - timedelta(minutes=16)
    if end <= start:
        return {}
    out = {}
    for i in range(0, len(syms), 100):
        try:
            got = alpaca.bars(syms[i:i + 100], "5Min", start, end, feed="sip")
        except Exception:
            return out
        for s, rows in got.items():
            pre = [r for r in rows if r.time.astimezone(cal.ET) < et.replace(hour=9, minute=30, second=0, microsecond=0)]
            if pre:
                out[s] = dict(volume=int(sum(r.volume for r in pre)), price=pre[-1].close)
    return out


def scan(home, yp, syms: List[str], now: datetime, notify=None, liq: Optional[Dict[str, float]] = None, alpaca=None) -> dict:
    from .core.parallel import pmap
    et = now.astimezone(cal.ET)
    day = et.date().isoformat()
    doc = load(home)
    dd = doc["days"].setdefault(day, {})
    if dd.get("locked"):
        return dict(skipped="scan locked at the open")
    snap = {k: r for k, (ok, r) in pmap(yp.premarket, syms, workers=8).items() if ok and r}
    alp = alpaca_premarket([k for k, v in snap.items() if (v.get("gap_pct") or 0) >= 3], now, alpaca)
    for k, a in alp.items():          # a second source: real pre-market volume (all exchanges, 15 min late)
        v = snap[k]
        v["volume"] = a["volume"]
        v["alpaca_price"] = a["price"]
        v["price_check"] = round(100 * (a["price"] / v["price"] - 1), 2) if v.get("price") else None
    picks = pick(snap, liq, now)
    pm = {k: r for k, (ok, r) in pmap(yp.premarket, list(INDEXES), workers=2).items() if ok and r}
    dd["premarket_market"] = {k: dict(chg_pct=r["gap_pct"]) for k, r in pm.items()}
    for p in picks:            # pre-market high, for "gap and go"
        try:
            js = yp._get(f"{yp.BASE}{p['symbol']}?range=1d&interval=5m&includePrePost=true", ttl=60)
            r = js["chart"]["result"][0]
            reg = ((r.get("meta") or {}).get("currentTradingPeriod") or {}).get("regular", {}).get("start")
            hs = r["indicators"]["quote"][0]["high"]
            p["pm_high"] = max(h for t, h in zip(r["timestamp"], hs) if h and (not reg or t < reg))
        except Exception:
            pass
    dd.update(scanned_at=now.isoformat(), checked=len(snap), watch=picks, second_source=bool(alp))
    sent = False
    if notify and et.hour * 60 + et.minute >= 9 * 60 + 15 and not dd.get("brief_sent"):
        lines = [f"{p['symbol']} {p['gap_pct']:+.1f}% · ${p['price']}" + (f" · {p['pm_volume'] / 1000:,.0f} אלף מניות לפני הפתיחה" if p.get("pm_volume")
                 else f" · מחזור רגיל ${p['day_dollar'] / 1e6:,.0f} מיליון ביום") for p in picks]
        body = ("\n".join(lines) if lines else "אין היום מניה שעוברת את כל התנאים (פער 3%+, מחיר $5-100, מניה נזילה). יום בלי עסקה זה בסדר.") + \
               "\nהמדדים לפני הפתיחה: " + (mkt_line(dd.get("premarket_market")) or "אין נתון") + \
               "\nנכנסים רק בפריצה לפי אחת מ-4 השיטות, כש-S&P 500 ונאסד״ק מעל ה-VWAP שלהם, עם סיכון 0.5% מהחשבון (כסף וירטואלי)."
        sent = notify(f"🚀 מומנטום בפתיחה: {len(picks)} מניות במעקב היום", body, f"opening-brief-{day}")
        dd["brief_sent"] = True
    save(home, doc, now)
    return dict(checked=len(snap), picks=[p["symbol"] for p in picks], brief=bool(sent), new_alerts=int(bool(sent)))


# ------------------------------------------------------------------ setups on closed candles
def setups(bars, pm_high: Optional[float]) -> Dict[str, tuple]:
    from .missed import signals
    out = dict(signals(bars))
    if pm_high:
        for j in range(0, min(len(bars), 6)):
            if bars[j].high > pm_high and (j or bars[0].open <= pm_high):
                out["gapgo"] = (j, max(pm_high, bars[j].open), min(x.low for x in bars[:j + 1]))
                break
    return out


def _session(bars, d, now):
    out = []
    for b in bars:
        t = b.time.astimezone(cal.ET)
        if t.date() == d and (9, 30) <= (t.hour, t.minute) < (16, 0) and b.time + timedelta(minutes=5) <= now:
            out.append(b)
    return out


FRESH_MIN = 10                    # a price older than this is "stale": no entry on it
DAY_LOSS = 0.02                   # the momentum account stops for the day at -2% (closed + open), like the robot
SLIP = 0.0005                     # extra slippage on the simulated fill, on top of COST


def _close_trade(doc, day, t, px, at, why):
    gross = t["shares"] * (px - t["entry"]) * t["fx"]
    fees = 2 * COST * t["size_ils"]
    t.update(exit=round(px, 4), exit_at=at, exit_reason=why, pnl_ils=round(gross - fees, 2),
             ret_pct=round(100 * (px / t["entry"] - 1) - 200 * COST, 2))
    doc["cash_ils"] += t["size_ils"] + t["pnl_ils"]
    doc["closed"].append(dict(t, day=day))


def _carry_over(doc, today: str):
    """A position left open on an earlier day (a crash, a missed close): closed at its last known price."""
    out = []
    for day, dd in doc["days"].items():
        if day >= today:
            continue
        for t in (dd.get("trades") or {}).values():
            if not t.get("exit"):
                _close_trade(doc, day, t, t.get("last") or t["entry"], t.get("last_at") or t.get("fill_at") or t.get("at"), "carry_over")
                out.append(t)
    return out


def live(home, yp, now: datetime, fx: float, notify=None, kill_switch: Optional[str] = None, variant: str = "") -> dict:
    """Audit 14.12 (outside review), stage 1:
      - no retroactive entries: a signal counts only on the LAST closed candle; it is detected now, the order is
        sent now and filled at the price available now (the newest bar's close, plus slippage), never at a past price
      - every trade keeps signal_at / detected_at / order_at / fill_at / fill_price
      - hard gates: RVOL, SPY and QQQ must be known and fresh (<= 10 min), else no entry
      - the 2-hour entry limit is checked on the fill time; exits only on candles that START after the fill
      - risk per trade includes the round-trip costs; the account has its own day-loss stop and obeys the kill switch
      - a position left from an earlier day is closed first; a short session ends at its own close"""
    et = now.astimezone(cal.ET)
    d = et.date()
    day = d.isoformat()
    doc = load(home, variant)
    if variant:                                   # a parallel virtual account trades the main scanner's list
        src = load(home)["days"].get(day) or {}
        if src.get("watch"):
            mine = doc["days"].setdefault(day, {})
            known = {w["symbol"]: w for w in mine.get("watch") or []}
            own = ("last", "spark", "rvol", "why_not")      # this account's own view, never the main account's reasons
            mine["watch"] = [dict({k: v for k, v in w.items() if k not in own},
                                  **{k: known[w["symbol"]][k] for k in own if k in known.get(w["symbol"], {})
                                     and not (variant == "novol" and k == "why_not" and "מחזור יחסי" in str(known[w["symbol"]][k]))})
                             for w in src["watch"]]
            for k in ("premarket_market", "scanned_at", "checked"):
                if k in src:
                    mine[k] = src[k]
    events = [("out", t) for t in _carry_over(doc, day)]
    dd = doc["days"].get(day)
    if not dd or not dd.get("watch"):
        save(home, doc, now, variant)
        return dict(skipped="nothing watched today")
    sess = cal.session(d)
    if not sess:
        save(home, doc, now, variant)
        return dict(skipped="no session")
    close_at = sess[1] - timedelta(minutes=5)                      # short days end early
    entry_until = min(et.replace(hour=ENTRY_UNTIL // 60, minute=ENTRY_UNTIL % 60, second=0, microsecond=0),
                      sess[1] - timedelta(minutes=30))
    dd["locked"] = True
    trades = dd.setdefault("trades", {})
    log = dd.setdefault("log", [])
    idx = {}                       # the market's direction (owner: "צריך לבדוק גם את המדדים נאסד״ק וכדומה")
    for ix in INDEXES:
        try:
            ib = _session(yp.intraday(ix, "5m", 1).bars, d, now)
        except Exception:
            ib = []
        if ib:
            vw = vwap(ib)
            idx[ix] = dict(open=ib[0].open, last=ib[-1].close, last_end=ib[-1].time + timedelta(minutes=5),
                           chg_pct=round(100 * (ib[-1].close / ib[0].open - 1), 2), above_vwap=ib[-1].close > vw[-1])
    dd["market"] = {k: dict(chg_pct=v["chg_pct"], above_vwap=v["above_vwap"]) for k, v in idx.items()}

    def market_gate(stock_chg):
        for ix in INDEXES:                                         # missing or stale index data blocks the entry
            v = idx.get(ix)
            if not v or (now - v["last_end"]).total_seconds() > FRESH_MIN * 60:
                return f"אין נתון עדכני על {INDEX_HE[ix]}"
            if not v["above_vwap"]:
                return f"{INDEX_HE[ix]} מתחת ל-VWAP"
        if stock_chg <= idx["QQQ"]["chg_pct"]:
            return "המניה לא חזקה יותר מהנאסד״ק"
        return None

    killed = bool(kill_switch and os.path.exists(kill_switch))
    eq_start = dd.setdefault("equity_start", round(doc["cash_ils"] + sum(
        t["size_ils"] for t in trades.values() if not t.get("exit")), 2))
    if not dd.get("day_stopped") and sum(x.get("pnl_ils", 0) for x in trades.values() if x.get("exit")) <= -DAY_LOSS * eq_start:
        dd["day_stopped"] = now.isoformat()                    # closed losses alone already reach the limit
    prices = {}
    for w in dd["watch"]:
        s = w["symbol"]
        try:
            allb = yp.intraday(s, "5m", 15).bars
        except Exception:
            continue
        raw = [b for b in allb if b.time.astimezone(cal.ET).date() == d and (9, 30) <= (b.time.astimezone(cal.ET).hour,
                                                                                         b.time.astimezone(cal.ET).minute) < (16, 0)]
        bars = _session(allb, d, now)
        if not raw:
            continue
        # the price available NOW: the newest bar (it may still be forming) and when it was seen
        px_now, px_at = raw[-1].close, min(now, raw[-1].time + timedelta(minutes=5))
        fresh = (now - raw[-1].time).total_seconds() <= FRESH_MIN * 60
        prices[s] = (px_now, fresh)
        w["last"] = round(px_now, 4)
        w["spark"] = [round(b.close, 3) for b in raw][:80]
        prev_first = []
        for dd_ in sorted({b.time.astimezone(cal.ET).date() for b in allb if b.time.astimezone(cal.ET).date() < d})[-14:]:
            fb = [b for b in allb if b.time.astimezone(cal.ET).date() == dd_]
            if fb:
                prev_first.append(fb[0].volume or 0)
        rvol = (bars[0].volume or 0) / mean(prev_first) if bars and len(prev_first) >= 5 and mean(prev_first) else None
        w["rvol"] = round(rvol, 2) if rvol else None
        t = trades.get(s)
        if t is None and bars:
            sig = setups(bars, w.get("pm_high"))
            last_i = len(bars) - 1
            fresh_sig = {k: v for k, v in sig.items() if v[0] == last_i}      # only a signal on the newest closed candle
            for name, (i, lvl, stop) in fresh_sig.items():
                why = None
                if killed:
                    why = "מתג העצירה פעיל"
                elif dd.get("day_stopped"):
                    why = "החשבון הגיע היום להפסד של 2%"
                elif now >= entry_until:
                    why = "עברו שעתיים מהפתיחה"
                elif sum(1 for x in trades.values() if not x.get("exit")) >= MAX_OPEN:
                    why = "כבר 3 עסקאות פתוחות"
                elif not fresh:
                    why = "המחיר של המניה לא עדכני"
                elif rvol is None and variant != "novol":
                    why = "אין נתון מחזור יחסי"
                elif variant != "novol" and rvol < 2:
                    why = f"מחזור יחסי {rvol:.1f} (צריך 2+)"
                else:
                    why = market_gate(100 * (px_now / bars[0].open - 1))
                fill = px_now * (1 + SLIP)
                if not why and fill <= stop:
                    why = "המחיר כבר מתחת לסטופ"
                if not why:
                    per = (fill - stop) + 2 * COST * fill                 # risk per share including the costs
                    risk = (fill - stop) / fill
                    if not (0.003 <= risk <= 0.06):
                        why = "מרחק הסטופ לא בטווח 0.3%-6%"
                if why:
                    w["why_not"] = why
                    sig = bars[i].time.isoformat()
                    if not any(x.get("symbol") == s and x.get("setup") == name and x.get("signal_at") == sig
                               and x.get("skipped") == why for x in log[-60:]):   # checks every 30 s: log each rejection once
                        log.append(dict(symbol=s, setup=name, signal_at=sig, detected_at=now.isoformat(), skipped=why))
                    continue
                eq = doc["cash_ils"] + sum(x["size_ils"] for x in trades.values() if not x.get("exit"))
                shares = int(min(eq * RISK / (per * fx), eq * MAX_POS / (fill * fx), doc["cash_ils"] / (fill * fx)))
                if shares < 1:
                    w["why_not"] = "החשבון קטן מדי לעסקה הזאת"
                    continue
                t = dict(symbol=s, setup=name, setup_he=SETUP_HE[name], signal_at=bars[i].time.isoformat(),
                         signal_level=round(lvl, 4), detected_at=now.isoformat(), order_at=now.isoformat(),
                         fill_at=px_at.isoformat(), at=px_at.isoformat(), fill_price=round(fill, 4), entry=round(fill, 4),
                         stop=round(stop, 4), target=round(fill + 2 * (fill - stop), 4), shares=shares, fx=fx,
                         size_ils=round(shares * fill * fx, 2), risk_ils=round(shares * per * fx, 2),
                         gap_pct=w["gap_pct"], rvol=w.get("rvol"), market=dd["market"])
                trades[s] = t
                doc["cash_ils"] -= t["size_ils"]
                events.append(("in", t))
                break
        if t and not t.get("exit"):
            fill_at = datetime.fromisoformat(t["fill_at"])
            for b in [b for b in bars if b.time >= fill_at]:              # only candles that START after the fill
                px, why = None, None
                if b.low <= t["stop"]:
                    px, why = min(t["stop"], b.open), "stop"
                elif b.high >= t["target"]:
                    px, why = max(t["target"], b.open), "target"
                elif b.time + timedelta(minutes=5) >= close_at:
                    px, why = b.close, "close"
                if px:
                    _close_trade(doc, day, t, px, (b.time + timedelta(minutes=5)).isoformat(), why)
                    events.append(("out", t))
                    break
            if not t.get("exit"):
                t["last"], t["last_at"] = w["last"], now.isoformat()
                if now >= close_at and fresh:
                    _close_trade(doc, day, t, px_now, now.isoformat(), "close")
                    events.append(("out", t))
    # the account's own day-loss stop: closed P&L today + open trades at the price now
    pnl = sum(x.get("pnl_ils", 0) for x in trades.values() if x.get("exit")) + sum(
        x["shares"] * ((prices.get(x["symbol"], (x["entry"],))[0]) - x["entry"]) * x["fx"] for x in trades.values() if not x.get("exit"))
    if pnl <= -DAY_LOSS * eq_start and not dd.get("day_stopped"):
        dd["day_stopped"] = now.isoformat()
        for x in trades.values():
            if not x.get("exit"):
                _close_trade(doc, day, x, prices.get(x["symbol"], (x.get("last") or x["entry"],))[0], now.isoformat(), "day_stop")
                events.append(("out", x))
    dd["log"] = log[-200:]
    save(home, doc, now, variant)
    tag = VARIANTS.get(variant, "")
    if notify:
        for kind, t in events:
            if kind == "in":
                notify(f"🚀 נכנסנו ל-{t['symbol']} (וירטואלי{tag}): {t['setup_he']}",
                       f"כניסה ${t['entry']} · סטופ ${t['stop']} · יעד ${t['target']}\n{t['shares']} מניות (₪{t['size_ils']:,.0f}), "
                       f"סיכון ₪{t['risk_ils']:,.0f} כולל עמלות = עד 0.5% מהחשבון\nלמה: פער {t['gap_pct']:+.1f}% לפני הפתיחה"
                       + (f", מחזור פי {t['rvol']} מהרגיל" if t.get("rvol") else "") + ", מעל VWAP, חזקה מהנאסד״ק, ו-S&P 500 ונאסד״ק מעל ה-VWAP שלהם\n"
                       + mkt_line(dd.get("market")), f"opening{variant}-in-{day}-{t['symbol']}")
            else:
                why = {"stop": "🛑 בסטופ", "target": "🎯 ביעד", "close": "⏰ בסגירת היום", "day_stop": "🛡️ בעצירה יומית (2%-)",
                       "carry_over": "⚠️ נשארה מיום קודם"}.get(t["exit_reason"], "")
                notify(f"{t['symbol']}{tag} נסגרה {why}: {'+' if t['pnl_ils'] >= 0 else '-'}₪{abs(t['pnl_ils']):,.0f}",
                       f"כניסה ${t['entry']} → יציאה ${t['exit']} ({t['ret_pct']:+.2f}% אחרי עלויות)", f"opening{variant}-out-{t['symbol']}-{t['exit_at']}")
    return dict(watch=len(dd["watch"]), open=sum(1 for x in trades.values() if not x.get("exit")),
                new=[e[1]["symbol"] for e in events if e[0] == "in"], new_alerts=len(events))
