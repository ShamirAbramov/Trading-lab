"""D2 (AI track, Trading-lab-collab#1): are the Tel Aviv gap-model examples built on bad daily bars?

Pre-registered 2026-12-15 13:20 UTC, before any run. The Tel Aviv model (tradinglab/ml_tase.py) learns from ~5 years of
Yahoo daily bars. Yahoo's Tel Aviv bars sometimes carry a made-up open (copied from yesterday's close), no volume, or a
flat day. A made-up open creates a fake gap and a fake open->close result, so the model would learn from trades that
could never have happened.

Flags on the signal day's Tel Aviv bar (all from data, nothing invented):
  zero_vol     volume is 0
  flat         high == low
  stale_open   open equals yesterday's close to 4 decimals
  open_out     open outside the day's low..high
  prev_zero    yesterday's Tel Aviv volume was 0
Measures:
  1. share of the model's examples with any flag;
  2. average result (after the 0.2% cost) of flagged vs clean examples, with a bootstrap 90% interval of the difference;
  3. the same walk-forward test the live model uses (logit and gbm), on all examples vs clean examples only.
Decision rule (fixed now): add a quality filter to training if flagged examples are >= 2% of all AND either their
average differs from clean with the interval excluding 0, or dropping them moves the chosen model's top-half average
by >= 0.05 percentage points. Otherwise report "no filter needed".
Nothing here changes a trade. Run in the sandbox (experiment.yml): python experiments/tase_data_quality.py
Writes out/tase_quality.json (artifact).
"""
import json
import os
import random
import sys
from datetime import date, datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from tradinglab.tase import PAIRS  # noqa: E402

FLAGS = ("zero_vol", "flat", "stale_open", "open_out", "prev_zero")


def flags_for(T, day):
    idx = {b.time.date().isoformat(): i for i, b in enumerate(T)}
    i = idx.get(day)
    if i is None or i == 0:
        return ["missing"]
    b, p = T[i], T[i - 1]
    f = []
    if not b.volume:
        f.append("zero_vol")
    if b.high == b.low:
        f.append("flat")
    if p.close and round(b.open, 4) == round(p.close, 4):
        f.append("stale_open")
    if b.open > b.high + 1e-9 or b.open < b.low - 1e-9:
        f.append("open_out")
    if not p.volume:
        f.append("prev_zero")
    return f


def boot_diff(a, b, n=2000, seed=7):
    if len(a) < 5 or len(b) < 5:
        return None
    rnd = random.Random(seed)
    m = lambda v: sum(v) / len(v)  # noqa: E731
    ds = sorted(m([rnd.choice(a) for _ in a]) - m([rnd.choice(b) for _ in b]) for _ in range(n))
    return [round(ds[int(0.05 * n)], 3), round(ds[int(0.95 * n)], 3)]


def wf_summary(rows):
    out, full = {}, {}
    for k in ml_tase.KINDS:
        full[k] = wf = ml_tase.walk_forward(rows, kind=k)
        out[k] = {x: wf.get(x) for x in ("n_test", "auc", "all_avg", "top_half_avg", "bottom_half_avg",
                                         "quarters_top_beat", "quarters")}
    # the model the live build would choose (same rule as ml_tase.build)
    pick = max(ml_tase.KINDS, key=lambda k: ml_tase._sort_quality(full[k], "quarters", "top_half_avg", "bottom_half_avg"))
    return out, pick


def main():
    D = ml_tase.fetch(YahooProvider(), datetime.now(timezone.utc).date())
    rows = ml_tase.samples(D)
    for r in rows:
        r["flags"] = flags_for(D.get(PAIRS[r["symbol"]]) or [], r["day"])
    flagged = [r for r in rows if r["flags"]]
    clean = [r for r in rows if not r["flags"]]
    avg = lambda v: round(sum(x["ret"] for x in v) / len(v), 3) if v else None  # noqa: E731
    by_flag = {f: dict(n=sum(f in r["flags"] for r in rows), avg=avg([r for r in rows if f in r["flags"]]))
               for f in FLAGS + ("missing",)}
    by_sym = {}
    for r in flagged:
        by_sym[r["symbol"]] = by_sym.get(r["symbol"], 0) + 1
    (wf_all, pick), (wf_clean, _) = wf_summary(rows), wf_summary(clean)
    share = len(flagged) / len(rows) if rows else 0
    ci = boot_diff([r["ret"] for r in flagged], [r["ret"] for r in clean])
    move = (wf_clean[pick]["top_half_avg"] or 0) - (wf_all[pick]["top_half_avg"] or 0)
    need = share >= 0.02 and ((ci is not None and (ci[0] > 0 or ci[1] < 0)) or abs(move) >= 0.05)
    doc = dict(run=datetime.now(timezone.utc).isoformat(), n=len(rows), n_flagged=len(flagged),
               share_flagged=round(share, 4), avg_all=avg(rows), avg_flagged=avg(flagged), avg_clean=avg(clean),
               diff_ci90=ci, by_flag=by_flag, flagged_by_symbol=dict(sorted(by_sym.items(), key=lambda kv: -kv[1])),
               walk_forward_all=wf_all, walk_forward_clean=wf_clean, kind_compared=pick,
               top_half_move=round(move, 3), verdict="filter_needed" if need else "no_filter_needed",
               first_day=rows[0]["day"] if rows else None, last_day=rows[-1]["day"] if rows else None)
    os.makedirs("out", exist_ok=True)
    with open("out/tase_quality.json", "w") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("walk_forward_all", "walk_forward_clean")}, indent=1))
    print("walk-forward all:", json.dumps(wf_all))
    print("walk-forward clean:", json.dumps(wf_clean))


if __name__ == "__main__":
    main()
