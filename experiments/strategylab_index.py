"""Index strategies (owner 14.12.2026: "מדדים יותר אמין ממניות לאורך טווח לא?", "מדד תל אביב דווקא מתפוצץ").
Free daily data from Yahoo's chart API (adjusted close where Yahoo gives one), as long as Yahoo has it.

PRE-REGISTERED (15.12.2026 ~02:15 UTC, before any result is read; textbook parameters, nothing tuned):
Instruments: Tel Aviv TA-125 (^TA125.TA), TA-35 (TA35.TA), TA-90 (TA90.TA); S&P 500 (^GSPC, history from the 1920s,
for long history and down periods), SPY, QQQ; sector ETFs XLK XLF XLE XLV XLI XLY XLP XLU XLB (for rotation).
Signals are computed on the close of day d and traded at the next day's open (close if no open). Long or cash; cash
earns nothing (conservative for timing rules: in reality it would earn the deposit rate).
  bh        buy and hold (the baseline every rule must beat)
  sma200    in the market while the close is above its 200-day average
  sma50_200 in the market while the 50-day average is above the 200-day average
  donchian  enter when the close makes a 50-day high, exit when it makes a 20-day low (multi-week breakout)
  monthly10 checked on the last trading day of each month only: in while the close is above its 10-month (210-day)
            average (Faber's rule; fewest trades)
  dip       inside an uptrend (close above its 200-day average) buy when RSI(2) < 10, sell when the close is above its
            5-day average or after 10 days (buying dips)
  rotation  (sector ETFs) on each month's last day hold the 3 sectors with the best 6-month return, each only if above
            its 200-day average; the rest in cash
Costs: one-way 0.05% / 0.125% / 0.25% (round trip 0.10 / 0.25 / 0.50%), main 0.125% one-way.
Periods: every instrument over all its data, by calendar year, and split in two: DEV = up to 2015-12-31, TEST = from 2016
(rules are not chosen on DEV, so both halves are out-of-sample for the rules; DEV is reported to show stability).
Statistics: CAGR, total return, max drawdown, trades, time in the market, Sharpe; versus buy and hold the difference
in daily returns with a 20-day block bootstrap CI; Holm over all rule x instrument pairs on TEST. 'Better than holding'
needs a higher CAGR on TEST with Holm p < 0.05, or the same CAGR within 1 point a year with a max drawdown at least a
third smaller. 20,000 account = the equity curve scaled to 20,000. Prints 'IX {json}'."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

if not os.environ.get("IX_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy"], check=True)
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import stats  # noqa: E402

TA = ["^TA125.TA", "TA35.TA", "TA90.TA"]
US = ["^GSPC", "SPY", "QQQ"]
SECT = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
RULES = ["bh", "sma200", "sma50_200", "donchian", "monthly10", "dip"]
COSTS = (0.0005, 0.00125, 0.0025)
MAIN = 0.00125
SPLIT = np.datetime64("2016-01-01")


def out(tag, obj):
    print("IX " + json.dumps({"tag": tag, "data": obj},
                             default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def yahoo(sym):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(sym)}"
           f"?period1=0&period2={int(time.time())}&interval=1d&events=div%2Csplits")
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                js = json.loads(r.read())
            res = js["chart"]["result"][0]
            ts = np.array(res["timestamp"], dtype="int64")
            q = res["indicators"]["quote"][0]
            c = np.array(q["close"], dtype=float)
            o = np.array(q["open"], dtype=float)
            adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
            a = np.array(adj, dtype=float) if adj else c.copy()
            f = a / c                                           # adjust the open by the same factor
            d = (ts // 86400).astype("datetime64[D]")
            ok = np.isfinite(c) & np.isfinite(a) & (c > 0)
            o = np.where(np.isfinite(o) & (o > 0), o * f, a)
            return dict(d=d[ok], c=a[ok], o=o[ok])
        except Exception as e:  # noqa: BLE001
            if k == 3:
                return dict(err=str(e)[:100])
            time.sleep(4 * (k + 1))


def sma(x, n):
    c = np.cumsum(np.insert(x, 0, 0.0))
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        r[n - 1:] = (c[n:] - c[:-n]) / n
    return r


def rsi2(c):
    d = np.diff(c, prepend=c[0])
    up, dn = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    a = 0.5
    u = np.zeros(len(c))
    w = np.zeros(len(c))
    for i in range(1, len(c)):
        u[i] = (1 - a) * u[i - 1] + a * up[i]
        w[i] = (1 - a) * w[i - 1] + a * dn[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + u / w)


def positions(x, rule):
    """Desired position (0/1) decided at each day's close."""
    c, d = x["c"], x["d"]
    n = len(c)
    if rule == "bh":
        return np.ones(n)
    s200 = sma(c, 200)
    if rule == "sma200":
        return np.where(np.isfinite(s200), (c > s200).astype(float), 0.0)
    if rule == "sma50_200":
        s50 = sma(c, 50)
        return np.where(np.isfinite(s200), (s50 > s200).astype(float), 0.0)
    if rule == "donchian":
        p = np.zeros(n)
        hold = 0
        for i in range(50, n):
            if not hold and c[i] > c[i - 50:i].max():
                hold = 1
            elif hold and c[i] < c[i - 20:i].min():
                hold = 0
            p[i] = hold
        return p
    if rule == "monthly10":
        s210 = sma(c, 210)
        p = np.zeros(n)
        m = d.astype("datetime64[M]")
        last = np.append(m[1:] != m[:-1], True)
        hold = 0.0
        for i in range(n):
            if last[i] and np.isfinite(s210[i]):
                hold = float(c[i] > s210[i])
            p[i] = hold
        return p
    if rule == "dip":
        r2, s5 = rsi2(c), sma(c, 5)
        p = np.zeros(n)
        hold, age = 0, 0
        for i in range(200, n):
            if hold:
                age += 1
                if c[i] > s5[i] or age >= 10:
                    hold = 0
            elif c[i] > s200[i] and r2[i] < 10:
                hold, age = 1, 0
            p[i] = hold
        return p
    raise ValueError(rule)


def daily_returns(x, pos, cost):
    """Position decided at close i is traded at open i+1: return of day i+1 = held part from the open."""
    c, o = x["c"], x["o"]
    n = len(c)
    r = np.zeros(n)
    trades = 0
    for i in range(1, n):
        prev_p, new_p = pos[i - 2] if i >= 2 else 0.0, pos[i - 1]
        if new_p != prev_p:                                     # trade at today's open
            trades += 1
            on = o[i] / c[i - 1] - 1                             # overnight part belongs to the old position
            intraday = c[i] / o[i] - 1
            r[i] = (1 + prev_p * on) * (1 + new_p * intraday) - 1 - cost * abs(new_p - prev_p)
        else:
            r[i] = new_p * (c[i] / c[i - 1] - 1)
    return r, trades


def metrics(d, r, held, trades, start=20000.0):
    if len(r) < 20:
        return dict(days=len(r))
    eq = start * np.cumprod(1 + r)
    yrs = max((d[-1] - d[0]).astype(int) / 365.25, 1e-9)
    peak = np.maximum.accumulate(np.concatenate([[start], eq]))
    dd = float(np.max((peak - np.concatenate([[start], eq])) / peak))
    sh = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else None
    return dict(start=str(d[0]), end=str(d[-1]), years=round(yrs, 1), total_pct=round(100 * (eq[-1] / start - 1), 1),
                cagr_pct=round(100 * ((eq[-1] / start) ** (1 / yrs) - 1), 2), max_dd_pct=round(100 * dd, 1),
                sharpe=round(sh, 2) if sh is not None else None, trades=trades,
                in_market_pct=round(100 * float(held.mean()), 1), end_20000=round(float(eq[-1]), 0))


def block_boot(diff, block=20, iters=2000, seed=5):
    n = len(diff)
    k = max(n // block, 1)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(n - block, 1), size=(iters, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(iters, -1) % n
    return diff[idx].mean(1)


def rotation(data, cost):
    """Monthly top-3 sectors by 6-month return, each only if above its 200-day average; equal thirds; cash otherwise."""
    syms = [s for s in SECT if s in data]
    common = sorted(set.intersection(*[set(data[s]["d"].tolist()) for s in syms]))
    d = np.array(common, dtype="datetime64[D]")
    C = np.stack([np.interp(d.astype(int), data[s]["d"].astype(int), data[s]["c"]) for s in syms], 1)
    n = len(d)
    w = np.zeros((n, len(syms)))
    m = d.astype("datetime64[M]")
    last = np.append(m[1:] != m[:-1], True)
    cur = np.zeros(len(syms))
    s200 = np.stack([sma(C[:, j], 200) for j in range(len(syms))], 1)
    for i in range(n):
        if last[i] and i >= 200:
            mom = C[i] / C[i - 126] - 1
            top = np.argsort(-mom)[:3]
            cur = np.zeros(len(syms))
            for j in top:
                if C[i, j] > s200[i, j]:
                    cur[j] = 1 / 3
        w[i] = cur
    r = np.zeros(n)
    trades = 0
    for i in range(1, n):
        dr = C[i] / C[i - 1] - 1
        turn = np.abs(w[i - 1] - (w[i - 2] if i >= 2 else 0)).sum()
        trades += int(turn > 0)
        r[i] = float((w[i - 1] * dr).sum()) - cost * turn
    held = (w.sum(1) > 0).astype(float)
    eq_w = np.full(len(syms), 1 / len(syms))
    rb = np.zeros(n)
    rb[1:] = (C[1:] / C[:-1] - 1) @ eq_w
    return d, r, held, trades, rb


def main():
    out("preregistered", dict(rules=RULES + ["rotation"], costs_one_way=COSTS, main=MAIN, split=str(SPLIT),
                              note="cash earns nothing; next-open execution; adjusted closes"))
    data, errs = {}, {}
    for s in TA + US + SECT:
        x = yahoo(s)
        if x.get("err") or len(x.get("c", [])) < 300:
            errs[s] = x.get("err", "too short")
        else:
            data[s] = x
    out("data", dict(loaded={s: [str(v["d"][0]), str(v["d"][-1]), len(v["c"])] for s, v in data.items()}, errors=errs))
    res, keys, pv = {}, [], []
    for s in [x for x in TA + US if x in data]:
        x = data[s]
        bh_r = {}
        for rule in RULES:
            pos = positions(x, rule)
            row = {}
            for cst in COSTS:
                r, tr = daily_returns(x, pos, cst)
                if rule == "bh":
                    bh_r[cst] = r
                row[f"{100 * cst:.3f}%"] = {}
                for per, m in (("all", np.ones(len(r), bool)), ("dev", x["d"] < SPLIT), ("test", x["d"] >= SPLIT)):
                    if m.sum() < 60:
                        continue
                    held = np.concatenate([[0], pos[:-1]])[m]
                    k = int(np.sum(np.abs(np.diff(np.concatenate([[0], pos]))[m])))
                    met = metrics(x["d"][m], r[m], held, k)
                    if rule != "bh":
                        diff = r[m] - bh_r[cst][m]
                        bd = block_boot(diff)
                        met["vs_hold_daily_bp"] = round(1e4 * float(diff.mean()), 2)
                        met["vs_hold_ci_bp"] = [round(1e4 * float(q), 2) for q in np.percentile(bd, [2.5, 97.5])]
                        met["p_beat_hold"] = float((np.sum(bd <= 0) + 1) / (len(bd) + 1))
                    row[f"{100 * cst:.3f}%"][per] = met
            res[(s, rule)] = row
            t = row[f"{100 * MAIN:.3f}%"].get("test")
            if rule != "bh" and t:
                keys.append((s, rule))
                pv.append(t["p_beat_hold"])
        # by year for the main cost: every rule's yearly return vs holding
        yr = x["d"].astype("datetime64[Y]").astype(int) + 1970
        by = {}
        for rule in RULES:
            r, _ = daily_returns(x, positions(x, rule), MAIN)
            by[rule] = {int(y): round(100 * float(np.prod(1 + r[yr == y]) - 1), 1) for y in np.unique(yr)}
        out("by_year_pct", dict(symbol=s, years=by))
    adj = dict(zip(keys, stats.holm(pv))) if pv else {}
    for (s, rule), row in res.items():
        out("result", dict(symbol=s, rule=rule, holm_p_test=round(adj[(s, rule)], 4) if (s, rule) in adj else None, **row))
    if all(s in data for s in SECT[:5]):
        for cst in COSTS:
            d, r, held, tr, rb = rotation(data, cst)
            o = {}
            for per, m in (("all", np.ones(len(r), bool)), ("dev", d < SPLIT), ("test", d >= SPLIT)):
                if m.sum() < 60:
                    continue
                met = metrics(d[m], r[m], held[m], tr)
                met["equal_weight_sectors"] = metrics(d[m], rb[m], np.ones(m.sum()), 0)
                diff = r[m] - rb[m]
                bd = block_boot(diff)
                met["vs_equal_ci_bp"] = [round(1e4 * float(q), 2) for q in np.percentile(bd, [2.5, 97.5])]
                o[per] = met
            out("rotation", dict(cost=cst, **o))
    better = []
    for (s, rule) in keys:
        t = res[(s, rule)][f"{100 * MAIN:.3f}%"]["test"]
        b = res[(s, "bh")][f"{100 * MAIN:.3f}%"]["test"]
        if (t["cagr_pct"] > b["cagr_pct"] and adj[(s, rule)] < 0.05) or (
                t["cagr_pct"] >= b["cagr_pct"] - 1 and t["max_dd_pct"] <= b["max_dd_pct"] * 2 / 3):
            better.append(dict(symbol=s, rule=rule, cagr=t["cagr_pct"], hold_cagr=b["cagr_pct"], dd=t["max_dd_pct"],
                               hold_dd=b["max_dd_pct"], holm_p=round(adj[(s, rule)], 4)))
    out("verdict", dict(better_than_holding=better, tested=len(keys)))
    out("done", dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds")))


if __name__ == "__main__":
    main()
