"""Bigger returns, with the risk next to them. Real data, read-only research.
A. Tel Aviv gap trade with the WHOLE paper account every day (split equally over the day's signals) instead of
   ₪3,000 a trade: the live rule (gap 1-6%, last-20 record filter, sell at the New York price else the close, 0.2%).
B. Trend + leverage: hold a 3x fund (TQQQ on the Nasdaq 100, UPRO on the S&P 500) only while the index is above its
   200-day average (checked at the close), else cash; 0.1% per switch. Plus the plain funds for comparison.
For each: CAGR, worst drop from a peak, worst month, longest run of losing months, each year, both halves."""
import os
import sys

if len(sys.argv) > 1 and sys.argv[1] == "long":
    os.environ["LONG_ONLY"] = "1"
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.tase_improve import signals  # noqa: E402
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402


def report(name, daily):
    """daily: list of (date, return)."""
    if not daily:
        return
    eq = peak = 1.0
    mdd = 0.0
    months = defaultdict(lambda: 1.0)
    years = defaultdict(lambda: 1.0)
    for d, r in daily:
        eq *= 1 + r
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
        months[d.strftime("%Y-%m")] *= 1 + r
        years[d.year] *= 1 + r
    yrs = (daily[-1][0] - daily[0][0]).days / 365.25
    cagr = eq ** (1 / yrs) - 1 if yrs > 0 else 0
    mr = [v - 1 for _, v in sorted(months.items())]
    st = cur = 0
    for x in mr:
        cur = cur + 1 if x < 0 else 0
        st = max(st, cur)
    h = len(daily) // 2

    def c(part):
        e = 1.0
        for _, r in part:
            e *= 1 + r
        y = max(1e-9, (part[-1][0] - part[0][0]).days / 365.25)
        return 100 * (e ** (1 / y) - 1)
    print("RESULT", name, f"CAGR={100 * cagr:+.1f}% maxDD={100 * mdd:.1f}% worst_month={100 * min(mr):+.1f}% "
          f"lose_streak={st}m pos_months={100 * mean(x > 0 for x in mr):.0f}% halves {c(daily[:h]):+.1f}% {c(daily[h:]):+.1f}%",
          {y: round(100 * (v - 1), 1) for y, v in sorted(years.items())}, flush=True)


def tase_full():
    rows = signals(ml_tase.fetch(YahooProvider(HttpClient()), datetime.now(timezone.utc).date()))
    rows = [r for r in rows if r["gap"] < 6.0]
    hist = defaultdict(list)
    keep = []
    for r in rows:
        h = hist[r["sym"]]
        if not (len(h) >= 20 and mean(h[-20:]) < 0):
            keep.append(r)
        h.append(r["close"])
    by = defaultdict(list)
    for r in keep:
        if os.environ.get("LONG_ONLY") and not r["long"]:
            continue
        by[r["day"]].append(r["tp100"] / 100)
    all_days = sorted({r["day"] for r in rows} | set(by))
    first = min(by)
    days = [d for d in all_days if d >= first]
    for cap, label in ((1.0, "split all"), (0.5, "max half per stock"), (1 / 3, "max a third per stock")):
        daily = []
        for d in days:
            xs = by.get(d, [])
            w = min(cap, 1 / len(xs)) if xs else 0
            daily.append((date.fromisoformat(d), sum(w * x for x in xs)))
        report(f"TA whole account ({label})", daily)
        if cap == 0.5:
            m = defaultdict(lambda: 1.0)
            for d, r in daily:
                if d.year == 2026:
                    m[d.strftime("%m")] *= 1 + r
            print("RESULT 2026 months (max half)", {k: round(100 * (v - 1), 1) for k, v in sorted(m.items())}, flush=True)
    report("TA ₪3,000 per trade of ₪20,000", [(date.fromisoformat(d), sum(0.15 * x for x in by.get(d, []))) for d in days])


def trend():
    prov = YahooProvider(HttpClient())
    end = date.today()
    for idx, lev in (("QQQ", "TQQQ"), ("SPY", "UPRO")):
        I = prov.daily(idx, end - timedelta(days=5800), end).bars
        L = {b.time.date(): b.close for b in prov.daily(lev, end - timedelta(days=5800), end).bars}
        dates = [b.time.date() for b in I]
        cl = [b.close for b in I]
        out, plain, lev_bh = [], [], []
        held = False
        for i in range(201, len(I)):
            d, p = dates[i], dates[i - 1]
            if d not in L or p not in L:
                continue
            sma = mean(cl[i - 201:i - 1])
            want = cl[i - 1] > sma                      # decided at yesterday's close
            r = L[d] / L[p] - 1 if want else 0.0
            if want != held:
                r -= 0.001
                held = want
            out.append((d, r))
            plain.append((d, cl[i] / cl[i - 1] - 1))
            lev_bh.append((d, L[d] / L[p] - 1))
        report(f"{idx} plain", plain)
        report(f"{lev} always (3x)", lev_bh)
        report(f"{lev} only above 200-day", out)


tase_full()
if not os.environ.get("LONG_ONLY"):
    trend()
