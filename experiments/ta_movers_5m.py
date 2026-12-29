"""Can the day's Tel Aviv +1-2% movers be picked at 10:30 from what is known then? (owner 29.12 "תמיד בכל יום יש מניות
שמבצעות עליות של לפחות אחוז או שתיים ואנחנו אף פעם לא תופסים את הגל שלהם"). PRE-REGISTERED 29.12 18:40Z, before running.
Data: Claude's private archive of real Yahoo 5-minute bars (Trading-lab-collab claude/tase-intraday), 552 TA symbols,
2026-10-01..2026-12-25, missing bars stay missing. Universe each day: stocks with a 10:00 bar and a 10:25 bar with
volume and median first-30-min turnover over the previous 10 days >= ILS 50k (tradeable at ILS 3,000).
Known at 10:30 (end of the 10:25 bar): gap = 10:00 open / previous day's last close - 1; r30 = 10:25 close / 10:00 open
- 1; relvol = first-30-min volume / its median over the previous 10 days.
Outcome: buy at the 10:30 bar's open, sell at the day's last bar close (17:20 bar), cost 0.2% round trip.
Rules (fixed): R1 the 5 highest r30; R2 the 5 highest relvol with r30 > 0; R3 the 5 lowest gap (biggest gap down);
R4 the 5 highest r30 among relvol >= 2. Chance: 5 random stocks of the same day's universe, 1,000 draws a day.
Also: share of universe stock-days that rise >= 1% / >= 2% from 10:30 to the close, and to the day's high."""
import csv
import glob
import gzip
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from statistics import median
from zoneinfo import ZoneInfo

IL = ZoneInfo("Asia/Jerusalem")
D = os.environ.get("TI_DIR", "/tmp/collab/research_data/tase_intraday")
bars = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(os.path.join(D, "tase_5m_*.csv.gz"))):
    with gzip.open(f, "rt") as fh:
        for r in csv.DictReader(fh):
            if not r["symbol"].endswith(".TA") or r["symbol"].startswith("^"):
                continue
            t = datetime.fromisoformat(r["ts_utc"]).astimezone(IL)
            v = float(r["volume"]) if r["volume"] else 0.0
            bars[r["symbol"]][t.date()].append((t.strftime("%H:%M"), float(r["open"]), float(r["high"]), float(r["low"]),
                                                float(r["close"]), v))
rows = []
for s, days in bars.items():
    ds = sorted(days)
    hist = []
    for i, d in enumerate(ds):
        b = sorted(days[d])
        bm = {x[0]: x for x in b}
        first = [x for x in b if "10:00" <= x[0] <= "10:25"]
        v30 = sum(x[5] for x in first)
        t30 = sum(x[4] * x[5] for x in first) / 100.0       # agorot -> ILS (most TA quotes)
        prev_close = sorted(days[ds[i - 1]])[-1][4] if i else None
        ok = ("10:00" in bm and "10:25" in bm and "10:30" in bm and bm["10:00"][5] > 0 and bm["10:25"][5] > 0
              and prev_close and len(hist) >= 10)
        if ok:
            med_t = median(h[1] for h in hist[-10:])
            med_v = median(h[0] for h in hist[-10:]) or 0
            if med_t >= 50000 and med_v > 0:
                o0, c25, o30 = bm["10:00"][1], bm["10:25"][4], bm["10:30"][1]
                after = [x for x in b if x[0] >= "10:30"]
                last = after[-1][4]
                hi = max(x[2] for x in after)
                rows.append(dict(d=d, s=s, gap=o0 / prev_close - 1, r30=c25 / o0 - 1, relvol=v30 / med_v,
                                 ret=100 * (last / o30 - 1), mfe=100 * (hi / o30 - 1)))
        hist.append((v30, t30))
byd = defaultdict(list)
for r in rows:
    byd[r["d"]].append(r)
print("STOCK_DAYS", len(rows), "DAYS", len(byd), "avg_universe", round(len(rows) / max(1, len(byd)), 1), flush=True)
base = dict(share_close_ge1=round(100 * sum(r["ret"] >= 1 for r in rows) / len(rows), 1),
            share_close_ge2=round(100 * sum(r["ret"] >= 2 for r in rows) / len(rows), 1),
            share_high_ge1=round(100 * sum(r["mfe"] >= 1 for r in rows) / len(rows), 1),
            share_high_ge2=round(100 * sum(r["mfe"] >= 2 for r in rows) / len(rows), 1),
            avg_ret=round(sum(r["ret"] for r in rows) / len(rows), 3))
print("BASE", json.dumps(base), flush=True)
rules = {
    "R1_top_r30": lambda xs: sorted(xs, key=lambda r: -r["r30"])[:5],
    "R2_relvol_up": lambda xs: sorted([r for r in xs if r["r30"] > 0], key=lambda r: -r["relvol"])[:5],
    "R3_gap_down": lambda xs: sorted(xs, key=lambda r: r["gap"])[:5],
    "R4_r30_in_highvol": lambda xs: sorted([r for r in xs if r["relvol"] >= 2], key=lambda r: -r["r30"])[:5],
}
rng = random.Random(0)
res = {}
for name, f in rules.items():
    per_day, picks = {}, []
    for d, xs in sorted(byd.items()):
        p = f(xs)
        if p:
            per_day[d] = sum(r["ret"] - 0.2 for r in p) / len(p)
            picks += p
    rnd = []
    for _ in range(1000):
        tot = []
        for d, xs in byd.items():
            if d in per_day:
                k = min(5, len(xs))
                tot.append(sum(r["ret"] - 0.2 for r in rng.sample(xs, k)) / k)
        rnd.append(sum(tot) / len(tot))
    real = sum(per_day.values()) / len(per_day)
    mon = defaultdict(float)
    eq, peak, dd = 0.0, 0.0, 0.0
    for d in sorted(per_day):
        mon[d.strftime("%Y-%m")] += per_day[d]
        eq += per_day[d]
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    res[name] = dict(days=len(per_day), avg_day_pct=round(real, 3), chance_avg=round(sum(rnd) / len(rnd), 3),
                     chance_p95=round(sorted(rnd)[949], 3), share_random_ge_real=round(sum(x >= real for x in rnd) / len(rnd), 3),
                     hit_close_ge1=round(100 * sum(r["ret"] >= 1 for r in picks) / len(picks), 1),
                     by_month_pct=dict((k, round(v, 2)) for k, v in sorted(mon.items())), max_dd_pct=round(dd, 2))
print("MOVERS_JSON", json.dumps(res), flush=True)
