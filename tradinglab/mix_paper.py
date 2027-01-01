"""Combined paper book: crypto + New York (owner 22.12 "ניו יורק וקריפטו לבד?", then "4 אחוז ממוצע חודשי" and
"אתה תעשה הכל כדי שזה יקרה"). PAPER ONLY: no keys, no broker, no orders, no link to the live robot's money.

The mix that came out best in experiments/portfolio_mix.py (2023-01..2026-11, by month: +4.4% average, worst month
-20.8%, drawdown -33%; weights set by volatility measured on 2017-2022 only):
  62.9% crypto   the resting-limit rule (Rule 2 of tradinglab/crypto_paper.py, book lab/crypto_paper/limit.json):
                 each closed trade is a third of its book, so it moves this sleeve by a third of its return.
  37.1% New York SOXL held overnight: bought at the close, sold at the next open, 0.05% a side. The rule holds every
                 night with no choice, fixed here before START, so reading a finished night's official close and the
                 next official open from daily bars is not an entry back in time.
Money: ₪20,000 on START, ₪2,000 deposited on the first day of each month from 2027-01, the sleeves set back to the
weights at each deposit, profits stay in. Return is measured per unit (deposits excluded), like a fund's price.
Not proven forward: crypto's edge was about 0 in 2025-2026, and the overnight hold was not significant (p 0.2).
"""
import json
import os
from datetime import date, datetime
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from . import lowvol as LV

IL = ZoneInfo("Asia/Jerusalem")
NY = ZoneInfo("America/New_York")
START = "2026-12-23"
ACCOUNT_ILS, DEPOSIT_ILS = 20000.0, 2000.0
W_CRYPTO, W_NY = 0.629, 0.371
# Owner 27.12 "1, להוסיף ביטקוין": from BTC_SINCE 30% of the book is a BTC trend sleeve (experiments/combo_btc_trend.py,
# 2023-01..2026-11: +3.9% a month, worst month -16.7%, drawdown -25.4%, vs +4.4% / -20.8% / -33.0% without it).
# Rule (experiments/crypto_btc_regime.py S3, fixed before any result): hold BTC on UTC day d when the close of d-1 is
# above the average of the 100 closes up to d-1, else cash; held from the open of d to the open of d+1; 0.25% a side
# on each switch. The other 70% stays 62.9/37.1.
BTC_SINCE = "2026-12-28"
W_BTC = 0.30
BTC_MA, BTC_COST = 100, 0.0025


# Owner 27.12 "אנחנו רוצים כמה שפחות הפסדים" (option 3): from LOWVOL_SINCE 30% of the book is the S&P 500
# low-volatility sleeve (tradinglab/lowvol.py); the other three shrink pro rata (combo_lowvol.py lowvol30).
LOWVOL_SINCE = "2026-12-28"
W_LOWVOL = 0.30


# Owner 29.12 "חלוקה שמפסידה פחות": from the close of INVVOL_SESSION the four sleeves take inverse-volatility weights
# (experiments/combo_walkforward.py W2, the weights it used for 2026, from monthly returns before 2026: 2023-26
# +2.08% a month, worst month -6.6%, drawdown -11.2%, vs +2.97% / -9.7% / -18% for the weights above). The switch is
# fixed here ahead of that session and booked at its close, like a low-volatility entry; buying the extra
# low-volatility share costs 0.1% of the amount added.
INVVOL_SESSION = "2026-12-30"
W_INVVOL = dict(crypto=0.158, ny=0.119, btc=0.139, lowvol=0.584)


# Owner 01.01.2027 "להוסיף את המדד": from the close of IDX_SESSION (the first New York session of 2027) an S&P 500 index
# sleeve (SPY) is the fifth part, and the five parts take inverse-volatility weights (experiments/index_core.py inv5,
# the weights it used for 2026 from monthly returns before 2026: 2019-26 +2.12% a month, worst month -13.5%, drawdown
# -20.9%; 2023-26 +1.86% / -4.74% / -9.8%, vs the four-part book +2.00% / -6.5% / -10.8%). Fixed here ahead of that
# session and booked at its close; buying SPY costs 0.05% of the amount bought. The sleeve is marked at SPY's official
# close of each completed session (price only: dividends are not added, about 1.3% a year left out).
IDX_SESSION = "2027-01-04"
IDX_ETF, IDX_COST = "SPY", 0.0005
W_IDX = dict(crypto=0.108, ny=0.082, btc=0.095, lowvol=0.399, spy=0.316)


def weights_on(day: str) -> Dict[str, float]:
    if day >= BTC_SINCE:
        k = W_LOWVOL if day >= LOWVOL_SINCE else 0.0
        return dict(crypto=W_CRYPTO * (1 - W_BTC) * (1 - k), ny=W_NY * (1 - W_BTC) * (1 - k), btc=W_BTC * (1 - k),
                    lowvol=k)
    return dict(crypto=W_CRYPTO, ny=W_NY, btc=0.0, lowvol=0.0)
ETF, NY_COST = "SOXL", 0.0005
TAX = 0.25


def empty_book() -> dict:
    return dict(kind="mix_crypto_ny", start=START, weights=dict(crypto=W_CRYPTO, ny=W_NY), etf=ETF,
                crypto_ils=ACCOUNT_ILS * W_CRYPTO, ny_ils=ACCOUNT_ILS * W_NY, units=ACCOUNT_ILS, deposited=ACCOUNT_ILS,
                deposits=[dict(day=START, ils=ACCOUNT_ILS)], crypto_done=[], nights=[], months={})


def idx_value(book: dict) -> float:
    sl = book.get("spy")
    return sl["units"] * sl["last"] + sl.get("cash", 0.0) if sl else 0.0


def equity(book: dict) -> float:
    lv = LV.value(book["lowvol"]) if book.get("lowvol") else 0.0
    return book["crypto_ils"] + book["ny_ils"] + book.get("btc_ils", 0.0) + lv + idx_value(book)


def nav(book: dict) -> float:
    return equity(book) / book["units"] if book["units"] else 1.0


def _month_mark(book: dict, day: str) -> None:
    m = day[:7]
    if m not in book["months"]:
        book["months"][m] = dict(nav_start=round(nav(book), 6))
    book["months"][m]["nav_end"] = round(nav(book), 6)


def deposit_due(book: dict, today: date) -> None:
    """₪2,000 on the first day of each month from 2027-01, then the sleeves go back to the weights."""
    y, m = int(START[:4]), int(START[5:7]) + 1
    if m > 12:
        y, m = y + 1, 1
    while (y, m) <= (today.year, today.month):
        d = f"{y}-{m:02d}-01"
        if not any(x["day"] == d for x in book["deposits"]):
            _month_mark(book, d)
            book["units"] += DEPOSIT_ILS / nav(book)
            tot = equity(book) + DEPOSIT_ILS
            w = dict(W_IDX) if book.get("idx_done") else dict(W_INVVOL) if book.get("invvol_done") else weights_on(d)
            if book.get("lowvol") is None and w["lowvol"]:   # a sleeve not started yet takes no share
                w = {k: (v / (1 - w["lowvol"]) if k != "lowvol" else 0.0) for k, v in w.items()}
            book["crypto_ils"], book["ny_ils"] = tot * w["crypto"], tot * w["ny"]
            book["btc_ils"] = tot * w["btc"]
            if book.get("lowvol"):
                v = LV.value(book["lowvol"])
                if v > 0:
                    LV.scale(book["lowvol"], tot * w["lowvol"] / v)
                else:
                    book["lowvol"]["cash"] = tot * w["lowvol"]
            if book.get("spy"):
                sp = book["spy"]
                want, have = tot * w.get("spy", 0.0), idx_value(book)
                sp["units"] += (want - have) / sp["last"] if sp["last"] else 0.0
            book["deposited"] += DEPOSIT_ILS
            book["deposits"].append(dict(day=d, ils=DEPOSIT_ILS))
            book["months"][d[:7]] = dict(nav_start=round(nav(book), 6), nav_end=round(nav(book), 6))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def add_crypto(book: dict, limit_book: dict) -> List[dict]:
    """Closed trades of the limit book that were entered on or after START, each once, in closing order."""
    new = []
    done = set(book["crypto_done"])
    for t in sorted(limit_book.get("closed", []), key=lambda t: t.get("closed_at") or ""):
        key = f"{t['coin']}@{t['signal_bar']}"
        ent = datetime.fromisoformat(t["entered_at"]).astimezone(IL).date().isoformat()
        if key in done or ent < START or t.get("ret_pct") is None:
            continue
        r = t["ret_pct"] / 100 / 3
        book["crypto_ils"] *= 1 + r
        book["crypto_done"].append(key)
        done.add(key)
        day = datetime.fromisoformat(t["closed_at"]).astimezone(IL).date().isoformat()
        _month_mark(book, day)
        new.append(dict(coin=t["coin"], ret_pct=t["ret_pct"], sleeve_pct=round(100 * r, 3), day=day))
    return new


def add_nights(book: dict, bars: List) -> List[dict]:
    """bars: daily bars of the ETF (bar.time = the day, .open, .close), oldest first. A night counts once both its
    close (day d >= START) and the next open (day d+1) exist; d's close is final once d+1 has a bar."""
    seen = {n["day"] for n in book["nights"]}
    out = []
    bs = sorted(bars, key=lambda b: b.time)
    for a, b in zip(bs, bs[1:]):
        d = a.time.astimezone(NY).date().isoformat()
        if d < START or d in seen or not a.close > 0 or not b.open > 0:
            continue
        r = b.open / a.close - 1 - 2 * NY_COST
        book["ny_ils"] *= 1 + r
        n = dict(day=d, next=b.time.astimezone(NY).date().isoformat(), close=round(a.close, 4), open=round(b.open, 4),
                 ret_pct=round(100 * r, 3))
        book["nights"].append(n)
        seen.add(d)
        _month_mark(book, n["next"])
        out.append(n)
    return out


def start_btc(book: dict, today: str) -> bool:
    """On the first update from BTC_SINCE: move the book to its three weights once (recorded)."""
    if today < BTC_SINCE or book.get("btc_started"):
        return False
    tot = equity(book)
    w = weights_on(today)
    book["crypto_ils"], book["ny_ils"], book["btc_ils"] = tot * w["crypto"], tot * w["ny"], tot * w["btc"]
    if w["lowvol"] and book.get("lowvol") is None:     # 28.12: both sleeves start on the same run
        book["lowvol"] = LV.empty()
        book["lowvol"]["cash"] = tot * w["lowvol"]
        book["lowvol_started"] = today
    book["btc_started"] = today
    book["weights"] = {k: round(v, 4) for k, v in w.items()}
    book.setdefault("btc_days", [])
    book.setdefault("rebalances", []).append(dict(day=today, why="owner 27.12: 30% BTC trend sleeve", equity_ils=round(tot, 2)))
    return True


def start_lowvol(book: dict, today: str) -> bool:
    """On the first update from LOWVOL_SINCE (after the BTC start): move 30% of the book into the sleeve as cash,
    which buys its first picks at the close after the first completed New York session."""
    if today < LOWVOL_SINCE or book.get("lowvol") is not None or not book.get("btc_started"):
        return False
    tot = equity(book)
    w = weights_on(today)
    book["crypto_ils"], book["ny_ils"], book["btc_ils"] = tot * w["crypto"], tot * w["ny"], tot * w["btc"]
    book["lowvol"] = LV.empty()
    book["lowvol"]["cash"] = tot * w["lowvol"]
    book["lowvol_started"] = today
    book["weights"] = {k: round(v, 4) for k, v in w.items()}
    book.setdefault("rebalances", []).append(dict(day=today, why="owner 27.12: 30% S&P 500 low-volatility sleeve",
                                                  equity_ils=round(tot, 2)))
    return True


def update_lowvol(book: dict, session: str, closes: Dict[str, List[float]], last: Dict[str, float]) -> Optional[dict]:
    """session: the latest completed New York session; closes: member -> completed closes up to it (for a signal);
    last: member -> that session's close. Marks, enters a pending pick, or sets this month's signal."""
    sl = book.get("lowvol")
    if sl is None:
        return None
    out = LV.enter(sl, session, last)
    LV.mark(sl, last)
    if out is None and LV.signal_due(sl, session) and closes:
        LV.set_signal(sl, session, LV.pick(closes))
        out = dict(signal=session, picks=sl["pending"]["picks"])
    _month_mark(book, session)
    return out


def rebalance_invvol(book: dict, session: str) -> Optional[dict]:
    """At the close of INVVOL_SESSION (once, after that session's marks): move the book to W_INVVOL."""
    sl = book.get("lowvol")
    if session < INVVOL_SESSION or book.get("invvol_done") or sl is None or not book.get("btc_started"):
        return None
    tot = equity(book)
    v = LV.value(sl)
    fee = LV.COST * max(0.0, tot * W_INVVOL["lowvol"] - v)
    tot2 = tot - fee
    w = W_INVVOL
    book["crypto_ils"], book["ny_ils"], book["btc_ils"] = tot2 * w["crypto"], tot2 * w["ny"], tot2 * w["btc"]
    if v > 0:
        LV.scale(sl, tot2 * w["lowvol"] / v)
    else:
        sl["cash"] = tot2 * w["lowvol"]
    book["invvol_done"] = session
    book["weights"] = {k: round(x, 4) for k, x in w.items()}
    row = dict(day=session, why="owner 29.12: inverse-volatility weights (loses less)", equity_ils=round(tot, 2),
               cost_ils=round(fee, 2))
    book.setdefault("rebalances", []).append(row)
    _month_mark(book, session)
    return row


def index_step(book: dict, session: str, close: float) -> Optional[dict]:
    """session: the latest completed New York session; close: SPY's official close on it. Marks the index sleeve, and
    once, at the close of IDX_SESSION, moves the book to W_IDX with the index as its fifth part."""
    if not close or close <= 0:
        return None
    sp = book.get("spy")
    if sp is not None:
        if session > sp.get("day", ""):
            sp["last"], sp["day"] = float(close), session
        return None
    if session < IDX_SESSION or book.get("lowvol") is None or not book.get("btc_started"):
        return None
    tot = equity(book)
    v = LV.value(book["lowvol"])
    fee = IDX_COST * tot * W_IDX["spy"] + LV.COST * max(0.0, tot * W_IDX["lowvol"] - v)
    tot2 = tot - fee
    w = W_IDX
    book["crypto_ils"], book["ny_ils"], book["btc_ils"] = tot2 * w["crypto"], tot2 * w["ny"], tot2 * w["btc"]
    if v > 0:
        LV.scale(book["lowvol"], tot2 * w["lowvol"] / v)
    else:
        book["lowvol"]["cash"] = tot2 * w["lowvol"]
    book["spy"] = dict(etf=IDX_ETF, units=tot2 * w["spy"] / float(close), last=float(close), day=session,
                       entry=float(close), since=session)
    book["idx_done"] = session
    book["weights"] = {k: round(x, 4) for k, x in w.items()}
    row = dict(day=session, why="owner 01.01.2027: S&P 500 index as the fifth part", equity_ils=round(tot, 2),
               cost_ils=round(fee, 2))
    book.setdefault("rebalances", []).append(row)
    _month_mark(book, session)
    return row


def add_btc(book: dict, daily: List[dict]) -> List[dict]:
    """daily: UTC daily BTC-USD bars {day, open, close}, oldest first. Day d is booked once the open of d+1 is known."""
    if not book.get("btc_started"):
        return []
    bs = sorted(daily, key=lambda b: b["day"])
    seen = {x["day"] for x in book.get("btc_days", [])}
    prev_on = bool(book["btc_days"][-1]["on"]) if book.get("btc_days") else False
    out = []
    for i in range(BTC_MA, len(bs) - 1):
        d = bs[i]["day"]
        if d < book["btc_started"] or d in seen:
            continue
        closes = [b["close"] for b in bs[i - BTC_MA:i]]
        on = closes[-1] > sum(closes) / BTC_MA
        r = (bs[i + 1]["open"] / bs[i]["open"] - 1) if on else 0.0
        r -= BTC_COST if on != prev_on else 0.0
        book["btc_ils"] *= 1 + r
        row = dict(day=d, on=on, ret_pct=round(100 * r, 3))
        book["btc_days"].append(row)
        seen.add(d)
        prev_on = on
        _month_mark(book, bs[i + 1]["day"])
        out.append(row)
    return out


def mark_curve(book: dict, day: str) -> dict:
    """One value point a day (Israel date) for the site chart (owner 30.12 "תתקדם את הגרפים"). Written forward
    only: the first call seeds the start (the first deposit) and the recorded rebalance values before it, nothing
    else from the past; later calls replace today's point. Reads the book, changes no sleeve."""
    c = book.setdefault("curve", [])
    if not c:
        first = book["deposits"][0]
        c.append(dict(day=first["day"], equity=round(first["ils"], 2), nav=1.0, deposited=round(first["ils"], 2)))
        for r in sorted(book.get("rebalances", []), key=lambda r: r["day"]):
            if c[-1]["day"] < r["day"] < day and r.get("equity_ils") and len(book["deposits"]) == 1:
                c.append(dict(day=r["day"], equity=round(r["equity_ils"], 2),
                              nav=round(r["equity_ils"] / first["ils"], 6), deposited=round(first["ils"], 2)))
    pt = dict(day=day, equity=round(equity(book), 2), nav=round(nav(book), 6), deposited=round(book["deposited"], 2))
    if c[-1]["day"] == day:
        c[-1] = pt
    elif c[-1]["day"] < day:
        c.append(pt)
    return pt


def summary(book: dict) -> Dict:
    # The first month starts at nav 1.0 on START: its row was first marked on a later day (28.12), which hid the
    # loss of 23-27.12 from the site's month bar (fixed 30.12; the book's own rows are left as they are).
    months = {m: round(100 * (v["nav_end"] / (1.0 if m == book["start"][:7] else v["nav_start"]) - 1), 2)
              for m, v in sorted(book["months"].items()) if v.get("nav_start")}
    gain = equity(book) - book["deposited"]
    tax = TAX * max(0.0, gain)                       # owner 22.12: 25% capital-gains tax, as if all sold today
    return dict(equity_ils=round(equity(book), 2), deposited_ils=round(book["deposited"], 2),
                tax_if_sold_ils=round(tax, 2), after_tax_equity_ils=round(equity(book) - tax, 2),
                return_pct=round(100 * (nav(book) - 1), 2), crypto_ils=round(book["crypto_ils"], 2),
                ny_ils=round(book["ny_ils"], 2), btc_ils=round(book.get("btc_ils", 0.0), 2),
                lowvol_ils=round(LV.value(book["lowvol"]), 2) if book.get("lowvol") else 0.0,
                spy_ils=round(idx_value(book), 2),
                lowvol_names=sorted((book.get("lowvol") or {}).get("units") or {}),
                btc_on=(book.get("btc_days") or [{}])[-1].get("on"), btc_days=len(book.get("btc_days") or []),
                crypto_trades=len(book["crypto_done"]), nights=len(book["nights"]),
                months_pct=months, curve=(book.get("curve") or [])[-400:],
                invvol_done=book.get("invvol_done"))


def load(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return empty_book()


def save(path: str, book: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(book, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
