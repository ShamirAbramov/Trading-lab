"""Tel Aviv gap trade, ~5 years of daily bars: which exit and which entry filters really help?

Same signal as the live robot (tradinglab/ml_tase.samples). Entry at the Tel Aviv open, 0.2% round-trip cost.
Exits that daily bars can price exactly (take-profit only, no stop: if the day's high/low reached the target it was
filled there, else out at the close): close, take profit at 25% / 50% / 75% / 100% of the way to the New York price.
Filters: minimum / maximum gap, buys only / shorts only, gap vs the stock's normal drift, skipping stocks whose own
past record (earlier signals only) is negative.
Honest selection: every year the best combination is picked on the years BEFORE it and used on that year only.
Read-only research.
"""
import itertools
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

COST = 0.2


def signals(D):
    FX = D.get("ILS=X") or []
    out = []
    for us, ta in ml_tase.PAIRS.items():
        U, T = D.get(us) or [], D.get(ta) or []
        if not U or not T or not FX:
            continue
        hist = []
        for i in range(40, len(T)):
            b = T[i]
            if not b.open or not b.close:
                continue
            f = ml_tase.feature_row(U, T[:i], FX, b.time.date(), b.open, 0.5)
            if not f or f["turnover"] < ml_tase.MIN_TURNOVER_ILS or not (ml_tase.THRESHOLD <= abs(f["diff"]) < ml_tase.MAX_GAP):
                continue
            s = 1 if f["long"] else -1
            o, imp = b.open, f["implied_raw"]
            r = dict(day=b.time.date().isoformat(), sym=us, long=f["long"], gap=abs(f["diff"]), gap_z=f["x"]["gap_z"],
                     past=mean(hist) if len(hist) >= 20 else None, close=s * 100 * (b.close / o - 1) - COST)
            for frac in (0.25, 0.5, 0.75, 1.0):
                tgt = o + frac * (imp - o)
                hit = b.high >= tgt if s > 0 else b.low <= tgt
                r[f"tp{int(frac * 100)}"] = (s * 100 * (tgt / o - 1) if hit else s * 100 * (b.close / o - 1)) - COST
            out.append(r)
            hist.append(r["close"])
    out.sort(key=lambda r: (r["day"], r["sym"]))
    return out


EXITS = ["close", "tp25", "tp50", "tp75", "tp100"]
GRID = dict(min_gap=[1.0, 1.5, 2.0, 3.0], max_gap=[15.0, 6.0], side=["both", "long", "short"], min_z=[0.0, 1.0, 2.0],
            skip_bad=[False, True], exit=EXITS)


def keep(r, c):
    if r["gap"] < c["min_gap"] or r["gap"] >= c["max_gap"] or r["gap_z"] < c["min_z"]:
        return False
    if c["side"] == "long" and not r["long"] or c["side"] == "short" and r["long"]:
        return False
    if c["skip_bad"] and r["past"] is not None and r["past"] < 0:
        return False
    return True


def stats(rows, c):
    xs = [r[c["exit"]] for r in rows if keep(r, c)]
    return (len(xs), mean(xs) if xs else 0.0, sum(xs))


def main():
    now = datetime.now(timezone.utc)
    rows = signals(ml_tase.fetch(YahooProvider(HttpClient()), now.date()))
    years = sorted({r["day"][:4] for r in rows})
    print("RESULT signals", len(rows), rows[0]["day"], rows[-1]["day"], "years", years, flush=True)
    base = dict(min_gap=1.0, max_gap=15.0, side="both", min_z=0.0, skip_bad=False)
    for ex in EXITS:
        c = dict(base, exit=ex)
        per = {y: stats([r for r in rows if r["day"][:4] == y], c) for y in years}
        n, a, t = stats(rows, c)
        print("RESULT exit", ex, f"n={n} avg={a:+.3f}% win={100 * mean(r[ex] > 0 for r in rows):.1f}%",
              {y: round(v[1], 3) for y, v in per.items()}, flush=True)
    for side in ("long", "short"):
        for ex in ("close", "tp50"):
            n, a, _ = stats(rows, dict(base, side=side, exit=ex))
            print("RESULT side", side, ex, n, round(a, 3), flush=True)
    for mg in GRID["min_gap"]:
        n, a, _ = stats(rows, dict(base, min_gap=mg, exit="tp50"))
        print("RESULT min_gap", mg, n, round(a, 3), flush=True)
    for z in GRID["min_z"]:
        n, a, _ = stats(rows, dict(base, min_z=z, exit="tp50"))
        print("RESULT min_z", z, n, round(a, 3), flush=True)
    n, a, _ = stats(rows, dict(base, skip_bad=True, exit="tp50"))
    print("RESULT skip_bad tp50", n, round(a, 3), flush=True)
    by = defaultdict(list)
    for r in rows:
        by[r["sym"]].append(r["tp50"])
    print("RESULT per stock tp50", {k: (len(v), round(mean(v), 3)) for k, v in sorted(by.items())}, flush=True)
    for ex in ("close", "tp75", "tp100"):
        c = dict(base, max_gap=6.0, skip_bad=True, exit=ex)
        n, a, t = stats(rows, c)
        per = {y: (stats([r for r in rows if r["day"][:4] == y], c)[0], round(stats([r for r in rows if r["day"][:4] == y], c)[1], 3)) for y in years}
        print("RESULT fixed max6+skipbad", ex, f"n={n} avg={a:+.3f}%", per, flush=True)
    # honest selection: pick the best combo on earlier years (enough trades), use it the next year
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    wf = []
    for y in years[1:]:
        past = [r for r in rows if r["day"][:4] < y]
        cur = [r for r in rows if r["day"][:4] == y]
        best = None
        for c in combos:
            n, a, t = stats(past, c)
            if n < 150 * len({r["day"][:4] for r in past}) / 4:          # needs a real number of trades
                continue
            if best is None or t > best[0]:
                best = (t, c)
        if not best:
            continue
        n, a, t = stats(cur, best[1])
        nb, ab, tb = stats(cur, dict(base, exit="close"))
        wf.append((y, n, a, t, nb, ab, tb))
        print("RESULT wf", y, "picked", best[1], f"-> n={n} avg={a:+.3f}% sum={t:+.1f}% | live rule n={nb} avg={ab:+.3f}% sum={tb:+.1f}%", flush=True)
    if wf:
        print("RESULT wf total picked", round(sum(x[3] for x in wf), 1), "% over", sum(x[1] for x in wf), "trades | live rule",
              round(sum(x[6] for x in wf), 1), "% over", sum(x[4] for x in wf), flush=True)


if __name__ == "__main__":
    main()
