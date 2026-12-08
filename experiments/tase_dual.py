"""Israeli dual-listed stocks: does one market tell us where the other will go? Real 5-minute data, ~60 sessions.

The two markets trade at different hours (Israel time): Tel Aviv ~10:00-17:25, New York 16:30-23:00.
So each morning Tel Aviv trades with fresh information while New York is closed, and each evening New York trades
while Tel Aviv is closed. For each stock the ratio between the two listings (ADR ratio, agorot, shekel/dollar) is
measured from the hour both trade at the same time, so no assumption about share ratios is needed.

TEST 1 (trade in New York): price in Tel Aviv just before the New York open, in dollars -> 'implied' New York price.
  gap_diff = implied / New York open - 1.  If New York opens BELOW what Tel Aviv implies (gap_diff > 0), does it
  catch up during the day?  Outcome: New York open -> 30 min, -> close.
TEST 2 (trade in Tel Aviv): New York's last price the evening before, in shekels -> implied Tel Aviv price.
  gap_diff = implied / Tel Aviv open - 1.  Does Tel Aviv catch up from its open to 16:25 (before New York opens)?
Costs not deducted here (shown per bucket); a real trade would pay ~0.1-0.2% round trip.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import timedelta
from statistics import mean, median
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
PAIRS = {"TEVA": "TEVA.TA", "NICE": "NICE.TA", "ESLT": "ESLT.TA", "ICL": "ICL.TA", "TSEM": "TSEM.TA",
         "NVMI": "NVMI.TA", "CAMT": "CAMT.TA", "PERI": "PERI.TA", "ORA": "ORA.TA", "ELBT": "ELBT.TA",
         "CRNT": "CRNT.TA", "AUDC": "AUDC.TA", "MGIC": "MGIC.TA", "SPNS": "SPNS.TA", "ENLT": "ENLT.TA",
         "NNOX": "NNOX.TA", "INMD": "INMD.TA", "PLTK": "PLTK.TA", "ALLT": "ALLT.TA", "GILT": "GILT.TA"}


def bucket(x):
    for lo, hi, lab in ((-99, -1.0, "a. < -1%"), (-1.0, -0.3, "b. -1%..-0.3%"), (-0.3, 0.3, "c. ~0"),
                        (0.3, 1.0, "d. +0.3%..+1%"), (1.0, 99, "e. > +1%")):
        if lo <= x < hi:
            return lab


def show(title, rows, keys):
    print(f"--- {title}: n={len(rows)}", flush=True)
    by = defaultdict(list)
    for r in rows:
        by[bucket(r["diff"])].append(r)
    for b in sorted(by):
        g = by[b]
        parts = " | ".join(f"{k}: avg {mean(r[k] for r in g):+.2f}% med {median(r[k] for r in g):+.2f}% "
                           f"same-dir {100 * sum((r[k] > 0) == (r['diff'] > 0) for r in g) / len(g):3.0f}%" for k in keys)
        print(f"RESULT {title[:6]} {b:16s} n={len(g):4d} | {parts}", flush=True)
    # simple trade: follow the gap when |diff| >= 0.5%
    for thr in (0.5, 1.0):
        t = [(r[keys[-1]] if r["diff"] > 0 else -r[keys[-1]]) for r in rows if abs(r["diff"]) >= thr]
        if t:
            print(f"RESULT {title[:6]} TRADE |diff|>={thr}%: n={len(t)} avg {mean(t):+.3f}% before costs, "
                  f"win {100 * sum(x > 0 for x in t) / len(t):.0f}%", flush=True)


def main():
    prov = YahooProvider(HttpClient())
    syms = list(PAIRS) + list(PAIRS.values()) + ["ILS=X"]
    res = pmap(lambda s: prov.intraday(s, "5m", 59), syms, workers=6)
    B = {}
    for s, (ok, ser) in res.items():
        if ok and getattr(ser, "bars", None):
            B[s] = sorted(ser.bars, key=lambda b: b.time)
    print("loaded:", {s: len(v) for s, v in B.items()}, flush=True)
    if "TEVA.TA" in B:
        tv = B["TEVA.TA"]
        per = defaultdict(int)
        for b in tv:
            per[b.time.astimezone(IL).date()] += 1
        print("TEVA.TA days", len(per), "bars/day", sorted(per.items())[-5:], "sample", [b.time.astimezone(IL).strftime("%m-%d %H:%M") for b in tv[-12:]], flush=True)
    fx = B.get("ILS=X") or []
    fxt = [b.time for b in fx]

    def fx_at(t):
        import bisect
        i = bisect.bisect_right(fxt, t) - 1
        return fx[i].close if i >= 0 and (t - fx[i].time) < timedelta(hours=6) else None

    t1, t2 = [], []
    for us, ta in PAIRS.items():
        U, T = B.get(us), B.get(ta)
        if not U or not T or not fx:
            continue
        uday, tday = defaultdict(list), defaultdict(list)
        for b in U:
            uday[b.time.astimezone(IL).date()].append(b)
        for b in T:
            tday[b.time.astimezone(IL).date()].append(b)
        # ratio k = (TASE price in USD) / (US price), measured when both trade
        import bisect
        ut = [b.time for b in U]
        ks = []
        for b in T:
            j = bisect.bisect_right(ut, b.time) - 1
            if j >= 0 and (b.time - ut[j]) <= timedelta(minutes=5) and uday.get(b.time.astimezone(IL).date()) and fx_at(b.time):
                ks.append(b.close / fx_at(b.time) / U[j].close)
        print(us, 'overlap points', len(ks), flush=True)
        if len(ks) < 10:
            continue
        k = median(ks)
        udays = sorted(uday)
        for i, d in enumerate(udays):
            if i == 0:
                continue
            ub = uday[d]
            prev_close = uday[udays[i - 1]][-1].close
            uopen_t = ub[0].time
            # ---- TEST 1: Tel Aviv just before the NY open -> NY
            pre = [b for b in tday.get(d, []) if b.time < uopen_t]
            f = fx_at(uopen_t - timedelta(minutes=5))
            if pre and f and len(ub) > 70 and (uopen_t - pre[-1].time) <= timedelta(hours=2):
                implied = pre[-1].close / f / k
                o = ub[0].open
                t1.append(dict(diff=100 * (implied / o - 1), r30=100 * (ub[6].close / o - 1), rclose=100 * (ub[-1].close / o - 1),
                               gap=100 * (o / prev_close - 1)))
        tdays = sorted(tday)
        for d in tdays:
            tb = tday[d]
            prior_us = [dd for dd in udays if dd < d]
            if not prior_us or len(tb) < 4:
                continue
            last_us = uday[prior_us[-1]][-1]
            f = fx_at(tb[0].time)
            if not f:
                continue
            implied = last_us.close * k * f
            o = tb[0].open
            pre_ny = [b for b in tb if b.time.astimezone(IL).hour < 16 or (b.time.astimezone(IL).hour == 16 and b.time.astimezone(IL).minute <= 25)]
            if len(pre_ny) < 3:
                continue
            t2.append(dict(diff=100 * (implied / o - 1), r1h=100 * (pre_ny[min(1, len(pre_ny) - 1)].close / o - 1),
                           r1625=100 * (pre_ny[-1].close / o - 1)))
    show("TEST 1 (Tel Aviv -> New York)", t1, ["r30", "rclose"])
    show("TEST 2 (New York -> Tel Aviv)", t2, ["r1h", "r1625"])


if __name__ == "__main__":
    main()
