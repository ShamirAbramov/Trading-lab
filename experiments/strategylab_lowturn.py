"""Low-turnover families (owner 14.12.2026: "המטרה למצוא מה כן רווחי, לא משנה מה האסטרטגיה הכללית"; ChatGPT's
review: costs kill short-horizon edges, lower-turnover momentum is the better-supported direction).
Daily bars from the Hugging Face minute data, ~2,400 current US index members (survivorship bias: flattering).

PRE-REGISTERED (15.12.2026 ~07:15 UTC, before any result is read; textbook parameters, nothing tuned):
Universe on a decision day: close >= $5, 20-day average dollar volume >= $20M.
Decisions on a close, trades at the next open; equal weight; cash otherwise; costs one-way 0.05 / 0.125 / 0.25%
(round trip 0.10 / 0.25 / 0.50%), main 0.125% one-way, charged on turnover.
  mom12_1   monthly: on the last trading day of a month hold the 20 stocks with the best return from 252 to 21 trading
            days ago (classic 12-1 momentum), for one month
  mom12_1_t the same, only while SPY is above its 200-day average (else cash)
  rev5      weekly: on the last trading day of a week hold the 20 biggest 5-day losers among stocks above their
            200-day average, for one week (short-term reversal)
  lowvol    monthly: the 20 stocks with the lowest 60-day volatility (low-volatility anomaly)
  ovn       every day: buy the close, sell the next open, 20 stocks that closed in the top 10% of their day's range
            on 2x volume (overnight drift); its break-even cost is reported
Benchmarks: SPY held, and the equal-weight universe (all eligible stocks, monthly rebalanced).
Periods: DEV 2016-01..2023-12, TEST 2024-01..2026-10. Statistics: CAGR, max drawdown, 20,000 account, daily excess
over SPY with a 20-day block bootstrap CI and one-sided p; Holm over the 5 rules on TEST. 'Pass' = TEST CAGR above
SPY's with Holm p < 0.05 at 0.125% one-way. Prints 'LT {json}'.

ROBUSTNESS of mom12_1, ADDED 15.12.2026 ~07:40 UTC after the first run showed it beating SPY in both periods but not
significantly (Holm 0.28); declared before any of these is read, all reported whatever they show:
  size 10 / 30 / 50 stocks; S&P 500 members only (less survivorship bias: big caps rarely vanish); one-way cost
  0.5%; skip-month variants none (12-0) and 6-1; by calendar year vs SPY; and the share of the gain from the 5 best
  single stock-months (concentration). LT_ROBUST=1 runs only this block."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

for _a in sys.argv[1:]:
    if "=" in _a:
        os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
if not os.environ.get("LT_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp(os.environ.get("LT_START", "2015-01-01"), tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
DEV_FROM = np.datetime64(os.environ.get("LT_DEV_FROM", "2016-01-01"))
TEST_FROM = np.datetime64("2024-01-01")
COSTS = (0.0005, 0.00125, 0.0025)
MAIN = 0.00125
TOP = 20
RULES = ("mom12_1", "mom12_1_t", "rev5", "lowvol", "ovn")
MAX_SYMS = int(os.environ.get("LT_MAX_SYMS", "0") or 0)
T0 = time.time()
G_FIRST = []


def out(tag, obj):
    print("LT " + json.dumps({"tag": tag, "data": obj},
                             default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def daily(sym):
    try:
        raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
        df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = sdata.research_timestamps(df["ts"])
        df = df[(df["ts"] >= START) & (df["ts"] < END)]
        if len(df) < 20000:
            return sym, None
        if sym == "SPY":
            G_FIRST.append(str(df["ts"].iloc[0])[:10])
        sd = sdata.from_dataframe(sym, df)
        ok = sd.quality >= 0.5
        bad = np.array([np.datetime64(x[0]) for x in sd.split_rejected], dtype="datetime64[D]")
        return sym, dict(d=sd.dates[ok], o=sd.O[ok, 0], h=np.nanmax(sd.H[ok], 1), l=np.nanmin(sd.L[ok], 1),
                         c=sd.C[ok, -1], v=np.nansum(sd.V[ok], 1), bad=bad)
    except Exception:  # noqa: BLE001
        return sym, None


def universe():
    import csv
    rows = []
    for g in ("SP500", "NAS100", "MID_CAP", "SMALL_CAP"):
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{g}.csv").decode())))
        h = [x.lower() for x in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    s = sorted(set(rows) - {"SPY", "QQQ"})
    return s[:MAX_SYMS] if MAX_SYMS else s


def panel(data, days):
    """Matrices (days x stocks) aligned on the trading days of SPY; NaN where a stock has no bar.
    Days within 5 sessions of a suspected data error (unconfirmed split-shaped jump) are blanked."""
    syms = sorted(data)
    idx = {d: i for i, d in enumerate(days.tolist())}
    M = {k: np.full((len(days), len(syms)), np.nan) for k in "ohlcv"}
    for j, s in enumerate(syms):
        x = data[s]
        rows = np.array([idx.get(d, -1) for d in x["d"].tolist()])
        m = rows >= 0
        for k in "ohlcv":
            M[k][rows[m], j] = x[k][m]
        for b in x["bad"]:
            i = idx.get(b)
            if i is not None:
                for k in "ohlcv":
                    M[k][max(0, i - 5):i + 6, j] = np.nan
    return syms, M


def roll_mean(a, n):
    out_ = np.full_like(a, np.nan)
    c = np.nancumsum(np.nan_to_num(a), axis=0)
    out_[n - 1:] = (c[n - 1:] - np.vstack([np.zeros((1, a.shape[1])), c[:-n]])) / n
    return out_


def weights(rule, d, M, spy_c, top=TOP, lb=252, skip=21, only=None):
    """Target weights decided at each day's close (rows), held from the next open."""
    o, h, l, c, v = (M[k] for k in "ohlcv")
    D, N = c.shape
    dv20 = roll_mean(c * v, 20)
    elig = (c >= 5) & (dv20 >= 20e6) & np.isfinite(c)
    if only is not None:
        elig = elig & only[None, :]
    W = np.full((D, N), np.nan)                       # NaN = keep previous weights
    m = d.astype("datetime64[M]")
    month_end = np.append(m[1:] != m[:-1], True)
    wk = (d.astype("int64") + 3) // 7
    week_end = np.append(wk[1:] != wk[:-1], True)
    spy_s200 = pd.Series(spy_c).rolling(200, min_periods=200).mean().to_numpy()
    ret = np.vstack([np.full((1, N), np.nan), c[1:] / c[:-1] - 1])
    vol60 = pd.DataFrame(ret).rolling(60, min_periods=50).std().to_numpy()
    s200 = pd.DataFrame(c).rolling(200, min_periods=200).mean().to_numpy()
    for i in range(260, D):
        if rule in ("mom12_1", "mom12_1_t", "lowvol") and month_end[i]:
            if rule == "lowvol":
                score = np.where(elig[i] & np.isfinite(vol60[i]), -vol60[i], -np.inf)
            else:
                score = np.where(elig[i], c[i - skip] / c[i - lb] - 1, -np.inf)
                score = np.where(np.isfinite(score), score, -np.inf)
            w = np.zeros(N)
            top_ = np.argsort(-score)[:top]
            top_ = top_[np.isfinite(score[top_])]
            if len(top_) and not (rule == "mom12_1_t" and not spy_c[i] > spy_s200[i]):
                w[top_] = 1 / len(top_)
            W[i] = w
        elif rule == "rev5" and week_end[i]:
            r5 = np.where(elig[i] & (c[i] > s200[i]), c[i] / c[i - 5] - 1, np.inf)
            r5 = np.where(np.isfinite(r5), r5, np.inf)
            w = np.zeros(N)
            top = np.argsort(r5)[:TOP]
            top = top[np.isfinite(r5[top])]
            if len(top):
                w[top] = 1 / len(top)
            W[i] = w
    return W


def run_rule(W, M, cost):
    """Daily returns of weights decided at close i and traded at open i+1 (held open->close, then close->close)."""
    o, c = M["o"], M["c"]
    D, N = c.shape
    r = np.zeros(D)
    cur = np.zeros(N)
    turn_days = 0
    for i in range(1, D):
        tgt = W[i - 1]
        if np.isfinite(tgt).all():                     # rebalance at today's open
            on = np.nan_to_num(o[i] / c[i - 1] - 1)
            intr = np.nan_to_num(c[i] / o[i] - 1)
            turn = np.abs(tgt - cur).sum()
            r[i] = float((cur * on).sum()) + float((tgt * intr).sum()) - cost * turn
            cur = tgt.copy()
            turn_days += int(turn > 0)
        else:
            r[i] = float((cur * np.nan_to_num(c[i] / c[i - 1] - 1)).sum())
    return r, turn_days


def overnight(M, cost):
    """Buy the close of strong-closing stocks on 2x volume, sell the next open."""
    o, h, l, c, v = (M[k] for k in "ohlcv")
    D, N = c.shape
    v50 = np.vstack([np.full((1, N), np.nan), roll_mean(v, 50)[:-1]])
    dv20 = roll_mean(c * v, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = (c - l) / (h - l)
        sig = (c >= 5) & (dv20 >= 20e6) & (pos >= 0.9) & (v >= 2 * v50)
    r = np.zeros(D)
    gross = []
    for i in range(1, D):
        s = np.where(sig[i - 1])[0]
        if len(s):
            g = np.nanmean(o[i, s] / c[i - 1, s] - 1)
            if np.isfinite(g):
                r[i] = g - 2 * cost
                gross.append(g)
    return r, len(gross), float(np.mean(gross)) if gross else None


def metrics(d, r, start=20000.0):
    eq = start * np.cumprod(1 + r)
    yrs = max((d[-1] - d[0]).astype(int) / 365.25, 1e-9)
    pk = np.maximum.accumulate(np.concatenate([[start], eq]))
    dd = float(np.max((pk - np.concatenate([[start], eq])) / pk))
    return dict(cagr_pct=round(100 * ((eq[-1] / start) ** (1 / yrs) - 1), 2), total_pct=round(100 * (eq[-1] / start - 1), 1),
                max_dd_pct=round(100 * dd, 1), end_20000=round(float(eq[-1]), 0),
                sharpe=round(float(r.mean() / r.std() * np.sqrt(252)), 2) if r.std() > 0 else None)


def block_boot(diff, block=20, iters=2000, seed=5):
    n = len(diff)
    k = max(n // block, 1)
    starts = np.random.default_rng(seed).integers(0, max(n - block, 1), size=(iters, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(iters, -1) % n
    return diff[idx].mean(1)


def robust(days, M, names, sc, spy_r, sp500):
    per = {"dev": (days >= DEV_FROM) & (days < TEST_FROM), "test": days >= TEST_FROM}
    only = np.array([s in sp500 for s in names])
    variants = [("base_20", {}), ("top10", dict(top=10)), ("top30", dict(top=30)), ("top50", dict(top=50)),
                ("sp500_only", dict(only=only)), ("12_0", dict(skip=1)), ("6_1", dict(lb=126))]
    res = {}
    for name, kw in variants:
        W = weights("mom12_1", days, M, sc, **kw)
        for cst in (MAIN, 0.005):
            r, _ = run_rule(W, M, cst)
            res[f"{name}|{100 * cst:.3f}%"] = {p: metrics(days[mk], r[mk]) for p, mk in per.items()}
            if name == "base_20" and cst == MAIN:
                yr = days.astype("datetime64[Y]").astype(int) + 1970
                res["by_year_vs_spy"] = {int(y): [round(100 * float(np.prod(1 + r[yr == y]) - 1), 1),
                                                  round(100 * float(np.prod(1 + spy_r[yr == y]) - 1), 1)]
                                         for y in np.unique(yr) if y >= 2016}
                # concentration: monthly contribution of each held stock, share of the total from the top 5
                c, o = M["c"], M["o"]
                contrib = []
                rows = np.where(np.isfinite(W).all(1))[0]
                for a, b in zip(rows[:-1], rows[1:]):
                    if days[a] < DEV_FROM or b + 1 >= len(days):
                        continue
                    w = W[a]
                    held = np.where(w > 0)[0]
                    if len(held):
                        g = np.nan_to_num(c[b, held] / o[a + 1, held] - 1)
                        contrib += list(w[held] * g)
                cs = np.sort(np.array(contrib))[::-1]
                res["top5_stock_months_share_of_sum_pct"] = round(100 * float(cs[:5].sum() / cs.sum()), 1) if cs.sum() > 0 else None
    # every 2-year window (rolling yearly), base rule vs SPY: how often does it win?
    W = weights("mom12_1", days, M, sc)
    r, _ = run_rule(W, M, MAIN)
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    wins = {}
    for y in range(int(yr[0]) + 1, int(yr[-1])):
        mk = (yr == y) | (yr == y + 1)
        if mk.sum() > 300:
            wins[f"{y}-{y + 1}"] = [round(100 * float(np.prod(1 + r[mk]) - 1), 1), round(100 * float(np.prod(1 + spy_r[mk]) - 1), 1)]
    res["two_year_windows_vs_spy"] = wins
    res["windows_won"] = f"{sum(a > b for a, b in wins.values())}/{len(wins)}"
    out("robust_mom12_1", res)


def main():
    if os.environ.get("LT_ROBUST"):
        syms = universe()
        import csv
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/SP500.csv").decode())))
        h = [x.lower() for x in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        sp500 = {x[col].strip().upper() for x in r[1:] if x and x[col].strip()}
        _, spy = daily("SPY")
        with ProcessPoolExecutor(4) as pool:
            data = {s: x for s, x in pool.map(daily, syms, chunksize=8) if x is not None and len(x["c"]) > 260}
        days = spy["d"]
        names, M = panel(data, days)
        sc = spy["c"]
        spy_r = np.concatenate([[0.0], sc[1:] / sc[:-1] - 1])
        out("data", dict(stocks=len(names), sp500_in_data=int(sum(s in sp500 for s in names)), first_day=str(days[0]),
                         start_requested=str(START.date())))
        robust(days, M, names, sc, spy_r, sp500)
        out("done", dict(minutes=round((time.time() - T0) / 60, 1)))
        return
    out("preregistered", dict(rules=RULES, top=TOP, costs_one_way=COSTS, main=MAIN, dev="2016..2023", test="2024..2026-10"))
    syms = universe()
    _, spy = daily("SPY")
    with ProcessPoolExecutor(4) as pool:
        data = {s: x for s, x in pool.map(daily, syms, chunksize=8) if x is not None and len(x["c"]) > 260}
    days = spy["d"]
    names, M = panel(data, days)
    sc, so = spy["c"], spy["o"]
    spy_r = np.concatenate([[0.0], sc[1:] / sc[:-1] - 1])
    out("data", dict(stocks=len(names), days=len(days), minutes=round((time.time() - T0) / 60, 1)))
    # equal-weight universe benchmark (monthly)
    c = M["c"]
    dv20 = roll_mean(c * M["v"], 20)
    m = days.astype("datetime64[M]")
    W_eq = np.full(c.shape, np.nan)
    for i in np.where(np.append(m[1:] != m[:-1], True))[0]:
        e = (c[i] >= 5) & (dv20[i] >= 20e6)
        W_eq[i] = np.where(e, 1 / max(e.sum(), 1), 0)
    eq_r, _ = run_rule(W_eq, M, MAIN)
    per = {"dev": (days >= DEV_FROM) & (days < TEST_FROM), "test": days >= TEST_FROM}
    bench = {p: dict(spy=metrics(days[mk], spy_r[mk]), equal_universe=metrics(days[mk], eq_r[mk])) for p, mk in per.items()}
    out("benchmarks", bench)
    res, keys, pv = {}, [], []
    for rule in RULES:
        row = {}
        for cst in COSTS:
            if rule == "ovn":
                r, n_tr, g = overnight(M, cst)
                extra = dict(nights=n_tr, avg_gross_overnight_pct=round(100 * g, 4) if g is not None else None)
            else:
                r, n_tr = run_rule(weights(rule, days, M, sc), M, cst)
                extra = dict(rebalance_days=n_tr)
            row[f"{100 * cst:.3f}%"] = {}
            for p, mk in per.items():
                met = metrics(days[mk], r[mk])
                diff = r[mk] - spy_r[mk]
                bd = block_boot(diff)
                met["vs_spy_daily_bp"] = round(1e4 * float(diff.mean()), 2)
                met["vs_spy_ci_bp"] = [round(1e4 * float(q), 2) for q in np.percentile(bd, [2.5, 97.5])]
                met["p_beat_spy"] = float((np.sum(bd <= 0) + 1) / (len(bd) + 1))
                row[f"{100 * cst:.3f}%"][p] = dict(met, **extra)
        res[rule] = row
        keys.append(rule)
        pv.append(row[f"{100 * MAIN:.3f}%"]["test"]["p_beat_spy"])
        out("rule", dict(rule=rule, **row))
    adj = dict(zip(keys, stats.holm(pv)))
    passed = [k for k in keys if adj[k] < 0.05 and res[k][f"{100 * MAIN:.3f}%"]["test"]["cagr_pct"] > bench["test"]["spy"]["cagr_pct"]]
    out("verdict", dict(holm=adj, passed=passed, spy_test_cagr=bench["test"]["spy"]["cagr_pct"]))
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
