"""Tel Aviv improved rule: enter at the open, or wait 5 / 15 / 30 minutes (only if the gap to the New York price is
still >= 1%)? ~58 days of real 5-minute bars. Exit at the New York price or the last bar; 0.2% cost; gaps 1%-6%;
stocks with a negative 5-year record skipped. Read-only research."""
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean, median
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import MIN_TURNOVER_ILS, PAIRS, ratio  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
BAD = {"ICL", "TSEM"}          # the two clearly negative 5-year records (experiments/tase_improve.py)


def main():
    prov = YahooProvider(HttpClient())
    end = date.today()
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    D = {s: r for s, (ok, r) in pmap(lambda s: prov.daily(s, end - timedelta(days=420), end).bars, syms, workers=6).items() if ok}
    I = {s: r for s, (ok, r) in pmap(lambda s: prov.intraday(s, "5m", 59).bars, list(PAIRS.values()), workers=6).items() if ok}
    fx = {b.time.date(): b.close for b in D["ILS=X"]}
    res = defaultdict(list)
    for us, ta in PAIRS.items():
        if us in BAD or us not in D or ta not in D or ta not in I:
            continue
        U, T = D[us], D[ta]
        by = defaultdict(list)
        for b in I[ta]:
            by[b.time.astimezone(IL).date()].append(b)
        for d, bars in sorted(by.items()):
            past_t = [b for b in T if b.time.date() < d]
            k = ratio([b for b in U if b.time.date() < d], past_t, [b for b in D["ILS=X"] if b.time.date() < d])
            prev = [b.time.date() for b in U if b.time.date() < d]
            if not k or not prev or len(past_t) < 20 or (d - prev[-1]).days > 4 or prev[-1] not in fx:
                continue
            unit = 100.0 if k > 20 else 1.0
            if median(b.close * b.volume / unit for b in past_t[-20:]) < MIN_TURNOVER_ILS:
                continue
            implied = next(b.close for b in U if b.time.date() == prev[-1]) * k * fx[prev[-1]]
            dev0 = 100 * (implied / bars[0].open - 1)
            if not (1.0 <= abs(dev0) < 6.0):
                continue
            s = 1 if dev0 > 0 else -1
            for wait in (0, 1, 3, 6):                      # bars to wait (0 = the open)
                if wait >= len(bars) - 1:
                    continue
                entry = bars[wait].open
                dev = 100 * (implied / entry - 1)
                if wait and not (1.0 <= s * dev):         # gap closed (or flipped) already: no trade
                    res[wait].append((d, None))
                    continue
                ex = next((implied for b in bars[wait:] if (s > 0 and b.high >= implied) or (s < 0 and b.low <= implied)), bars[-1].close)
                res[wait].append((d, s * 100 * (ex / entry - 1) - 0.2))
    for wait, v in sorted(res.items()):
        xs = [x for _, x in v if x is not None]
        days = sorted({d for d, _ in v})
        mid = days[len(days) // 2]
        a = [x for d, x in v if x is not None and d < mid]
        b = [x for d, x in v if x is not None and d >= mid]
        print("RESULT wait", wait * 5, "min", f"signals={len(v)} traded={len(xs)} avg={mean(xs):+.3f}% total={sum(xs):+.1f}%",
              f"win={100 * mean(x > 0 for x in xs):.0f}% halves {mean(a):+.3f} {mean(b):+.3f}", flush=True)


if __name__ == "__main__":
    main()
