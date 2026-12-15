"""Re-run of the Tel Aviv "skip stocks with a negative recent record" test, on raw vs clean daily bars.

Why: experiments/tase_data_quality.py (15.12) found ~10.8% of Tel Aviv examples sit on untradeable Yahoo bars (open
copied from yesterday's close, no volume, flat day) that look profitable. The skip-list test behind tase.bad_stocks
(experiments/tase_sizing.py on exp/intraday, 14.12: +0.216%/trade) used the same bars.

Same signal and exit as that test (gap 1-6%, entry at the Tel Aviv open, sell at the New York price if reached else at
the close, 0.2% cost). A stock's record = average of its earlier signals only. Reported for RAW and CLEAN (bad bars
dropped with ml_tase.bad_bar, both from the trades and from the records):
  all      every signal, no skip
  skip20   skip stocks whose last-20 record is negative (the live rule)
  honest   each year, pick the window (20/40/60/100) that did best in the years before, use it that year only
Read-only research. Run in the sandbox (experiment.yml). Writes out/tase_skip_clean.json.
"""
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

COST = 0.2
WINDOWS = (20, 40, 60, 100)


def signals(D, clean):
    FX = D.get("ILS=X") or []
    out = []
    for us, ta in ml_tase.PAIRS.items():
        U, T = D.get(us) or [], D.get(ta) or []
        if not U or not T or not FX:
            continue
        for i in range(40, len(T)):
            b = T[i]
            if not b.open or not b.close:
                continue
            if clean and ml_tase.bad_bar(b, T[i - 1]):
                continue
            f = ml_tase.feature_row(U, T[:i], FX, b.time.date(), b.open, 0.5)
            if not f or f["turnover"] < ml_tase.MIN_TURNOVER_ILS or not (ml_tase.THRESHOLD <= abs(f["diff"]) < ml_tase.MAX_GAP):
                continue
            if abs(f["diff"]) >= 6.0:
                continue
            s = 1 if f["long"] else -1
            o, tgt = b.open, f["implied_raw"]
            hit = b.high >= tgt if s > 0 else b.low <= tgt
            tp = (s * 100 * (tgt / o - 1) if hit else s * 100 * (b.close / o - 1)) - COST
            out.append(dict(day=b.time.date().isoformat(), sym=us, close=s * 100 * (b.close / o - 1) - COST, tp100=tp))
    out.sort(key=lambda r: (r["day"], r["sym"]))
    hist = defaultdict(list)
    for r in out:
        h = hist[r["sym"]]
        for n in WINDOWS:
            r[f"roll{n}"] = mean(h[-n:]) if len(h) >= 20 else None
        h.append(r["close"])
    return out


def kept(rs, n):
    return [r for r in rs if r[f"roll{n}"] is None or r[f"roll{n}"] >= 0]


def summary(rows):
    years = sorted({r["day"][:4] for r in rows})
    avg = lambda v: round(mean(v), 3) if v else None  # noqa: E731
    by_year = lambda rs: {y: dict(n=sum(r["day"][:4] == y for r in rs), avg=avg([r["tp100"] for r in rs if r["day"][:4] == y]))  # noqa: E731
                          for y in years}
    k20 = kept(rows, 20)
    tot, picks = [], {}
    for y in years[1:]:
        past = [r for r in rows if r["day"][:4] < y]
        best = max(WINDOWS, key=lambda n: sum(r["tp100"] for r in kept(past, n)))
        cur = kept([r for r in rows if r["day"][:4] == y], best)
        picks[y] = dict(window=best, n=len(cur), avg=avg([r["tp100"] for r in cur]))
        tot += [r["tp100"] for r in cur]
    return dict(all=dict(n=len(rows), avg=avg([r["tp100"] for r in rows]), by_year=by_year(rows)),
                skip20=dict(n=len(k20), avg=avg([r["tp100"] for r in k20]), by_year=by_year(k20)),
                honest=dict(n=len(tot), avg=avg(tot), picks=picks))


def main():
    D = ml_tase.fetch(YahooProvider(), datetime.now(timezone.utc).date())
    doc = dict(run=datetime.now(timezone.utc).isoformat(), raw=summary(signals(D, False)), clean=summary(signals(D, True)))
    os.makedirs("out", exist_ok=True)
    with open("out/tase_skip_clean.json", "w") as fh:
        json.dump(doc, fh, indent=1)
    print("RESULT_JSON " + json.dumps(doc))


if __name__ == "__main__":
    main()
