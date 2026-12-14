"""Out-of-sample test of the live breakout radar, with and without its volume rule, on the Hugging Face 1-minute data.

Radar rules (tradinglab/radar.py), minute by minute: levels armed from CLOSED 5-minute bars of today (high of day,
VWAP, 5-minute ATR); a breakout is the first 1-minute close above the armed high by 0.1%, 15-120 minutes after the
open, with the stock up >= 2% on the day and above VWAP. Volume rule: cumulative volume >= 1.5x the 20-day median
daily volume times the expected share of the day by that minute. Entry at the NEXT minute's open + 0.05% slippage;
stop 1.5 ATR below the broken high (0.5%-6% from the entry), target 2R, else out at 15:55. One trade per stock per
day (its first breakout). Costs 0.25% per round trip (also 0.1 / 0.5). Universe: first N names of the live day
universe (survivorship + recency bias). Period 2024-01 .. 2026-08 (never used to tune the radar)."""
import io
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from statistics import mean, median
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=True)
import pandas as pd  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.data import hf_minute  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
SLIP, COSTS = 0.0005, (0.1, 0.25, 0.5)
syms = json.load(open("lab/day_universe.json"))["symbols"][:N]
t0 = time.time()
trades = []      # dict(sym, d, vol_ok, R25, gross, hour, minutes)


def frac(m):
    return min(1.0, 0.12 + 0.88 * max(0, min(390, m)) / 390)


for s in syms:
    try:
        raw = hf_minute.fetch(s)
    except Exception as e:
        print("RESULT skip", s, repr(e)[:60], flush=True)
        continue
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= pd.Timestamp("2023-11-01", tz="UTC")) & (df["ts"] < pd.Timestamp("2026-09-01", tz="UTC"))]
    if df.empty:
        continue
    et = df["ts"].dt.tz_convert("America/New_York")
    m = et.dt.hour * 60 + et.dt.minute - 570
    df = df.assign(m=m, d=et.dt.date)
    df = df[(df["m"] >= 0) & (df["m"] < 390)]
    days = sorted(df["d"].unique())
    g = {d: x for d, x in df.groupby("d")}
    dvol = {d: float(g[d]["volume"].sum()) for d in days}
    dclose = {d: float(g[d]["close"].iloc[-1]) for d in days}
    for n, d in enumerate(days):
        if n < 21 or str(d) < "2024-01-01":
            continue
        x = g[d]
        if len(x) < 300:
            continue
        pc = dclose[days[n - 1]]
        if pc <= 0 or not (0.7 < float(x["open"].iloc[0]) / pc < 1.43):     # split day / bad print: skip
            continue
        adv = median(dvol[k] for k in days[n - 20:n])
        mm, o, h, l, c, v = (x[k].to_numpy() for k in ("m", "open", "high", "low", "close", "volume"))
        hod = None; pv = vv = 0.0; trs = []; cum = 0.0; b5 = None; prev5c = None
        armed = None
        done = False
        for i in range(len(mm)):
            mi = int(mm[i])
            # close of a 5-minute bar -> re-arm (levels from closed bars only)
            if b5 is None or mi // 5 != b5[0]:
                if b5 is not None:
                    _, bo, bh, bl, bc, bv = b5
                    hod = bh if hod is None else max(hod, bh)
                    pv += (bh + bl + bc) / 3 * bv; vv += bv
                    if prev5c is not None:
                        trs.append(max(bh - bl, abs(bh - prev5c), abs(bl - prev5c)))
                    prev5c = bc
                    armed = (hod, pv / vv if vv else None, sum(trs[-14:]) / len(trs[-14:]) if trs else None)
                b5 = [mi // 5, o[i], h[i], l[i], c[i], v[i]]
            else:
                b5[2] = max(b5[2], h[i]); b5[3] = min(b5[3], l[i]); b5[4] = c[i]; b5[5] += v[i]
            cum += v[i]
            if done or armed is None or mi < 15 or mi > 120 or i + 1 >= len(mm):
                continue
            ah, vw, atr = armed
            price = c[i]
            if price < ah * 1.001 or 100 * (price / pc - 1) < 2 or (vw and price <= vw):
                continue
            rv = cum / (adv * frac(mi + 1)) if adv else 0
            done = True                                      # first breakout of the day, with or without volume
            e = o[i + 1] * (1 + SLIP)
            atr = atr or e * 0.004
            stop = min(ah - 1.5 * atr, e * 0.995)
            stop = max(stop, e * 0.94)
            risk = e - stop
            if risk <= 0:
                break
            tgt = e + 2 * risk
            px = None
            for j in range(i + 1, len(mm)):
                if l[j] <= stop:
                    px = min(stop, o[j]); break
                if h[j] >= tgt:
                    px = max(tgt, o[j]); break
                if mm[j] >= 385:
                    px = c[j]; break
            px = px if px is not None else c[-1]
            gross = px / e - 1
            dol = float((c[:i + 1] * v[:i + 1]).sum())
            r = dict(sym=s, d=str(d), vol_ok=rv >= 1.5, rv=rv, gross=gross, risk=risk / e, mi=mi, dol=dol)
            for cst in COSTS:
                r[f"R{cst}"] = (gross - cst / 100) / (risk / e + cst / 100)
            trades.append(r)
            break
print("RESULT symbols", len(syms), "trades", len(trades), "minutes", round((time.time() - t0) / 60, 1), flush=True)


def show(name, rows, key="R0.25"):
    if not rows:
        print("RESULT", name, "none", flush=True)
        return
    R = [r[key] for r in rows]
    random.seed(1)
    b = sorted(mean(random.choices(R, k=len(R))) for _ in range(1000))
    halves = sorted({r["d"] for r in rows}); mid = halves[len(halves) // 2]
    a1 = [r[key] for r in rows if r["d"] < mid]; a2 = [r[key] for r in rows if r["d"] >= mid]
    print("RESULT", f"{name:44s} n={len(R)} win={100 * sum(1 for x in R if x > 0) / len(R):.0f}% exp={mean(R):+.3f}R CI95=[{b[25]:+.3f}, {b[975]:+.3f}] "
          f"halves {mean(a1) if a1 else 0:+.3f}/{mean(a2) if a2 else 0:+.3f} avg gross {100 * mean(r['gross'] for r in rows):+.2f}%", flush=True)


for cst in COSTS:
    k = f"R{cst}"
    show(f"cost {cst}% volume rule passed (live radar)", [r for r in trades if r["vol_ok"]], k)
    show(f"cost {cst}% volume rule failed (new: no volume)", [r for r in trades if not r["vol_ok"]], k)
    show(f"cost {cst}% all breakouts", trades, k)
for y in ("2024", "2025", "2026"):
    show(f"{y} volume ok", [r for r in trades if r["vol_ok"] and r["d"][:4] == y])
    show(f"{y} no volume", [r for r in trades if not r["vol_ok"] and r["d"][:4] == y])
for lo, hi in ((15, 30), (30, 60), (60, 121)):
    show(f"minutes {lo}-{hi} all", [r for r in trades if lo <= r["mi"] < hi])
for lo, hi in ((0, 1), (1, 1.5), (1.5, 3), (3, 99)):
    show(f"rvol {lo}-{hi}", [r for r in trades if lo <= r["rv"] < hi])
for lo, hi in ((0, 5e6), (5e6, 20e6), (20e6, 100e6), (100e6, 1e13)):
    show(f"dollars so far {lo / 1e6:.0f}-{hi / 1e6:.0f}M all", [r for r in trades if lo <= r["dol"] < hi])
show("owner rule: >= $20M so far, any relative volume", [r for r in trades if r["dol"] >= 20e6])
show("owner rule, first 30 minutes", [r for r in trades if r["dol"] >= 20e6 and r["mi"] < 30])
