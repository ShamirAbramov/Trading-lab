"""The methods working day traders use, tested honestly (owner 21.12: "תקשה על המערכת, תבדוק כל נתיב אפשרי, יש סוחרים
שמתפרנסים מזה ביום יום"; "מערכת שמזהה עליות, קונה הרבה כמויות קטנות ומוכרת ברווח").

PRE-REGISTERED 2026-12-21 ~01:10 UTC, before any result of these families was seen.
Data, phase "gap" (5-minute bars, intraday_fetch.py --part min5): each day's up to 60 biggest gap-ups >= 4% among
liquid names (price >= $5, 20-day median dollar volume >= $20M) and 20 random liquid names. Phase "fixed" (1-minute
bars, intraday_fetch.py --part fixed): index ETFs, 3x leveraged ETFs and big liquid stocks, every day.
Costs: 0.10% per side for stocks (commission-free broker: spread + impact), a stop fills at the worse of the stop and
the bar's open, minus 0.10% more. Take-profit fills at the target (a limit). If a bar touches both, the stop counts.
Shorts pay the same costs (intraday only, no borrow fee assumed: an optimistic choice for hard-to-borrow gappers).
Every trade has a RANDOM TWIN: another symbol of the same group on the same day (phase gap), or the same symbol at the
same minute of a random one of its previous 10 days (phase fixed), same side, same stop/target distances, same holding
limit, same costs. The score of a variant = weekly mean of (strategy - twin) per trade.
Protocol: TRAIN 2016-2022, HOLD-OUT 2023-2026. In each family the variant with the best TRAIN score is chosen; only
that variant is tested on the hold-out: 3-week block bootstrap, one-sided, Bonferroni x number of families.
A family PASSES only if p_bonf < 0.05, its hold-out score > 0 AND its own hold-out net per trade > 0.
Money on a ₪20,000 account: each trade uses a third of the account (as the robot does); ₪/day = net per trade x
₪6,667 x trades per day (all trading days, including days with no signal).
Families (phase gap): F1 opening range 5/15/30 min + volume filter (long, gap and random groups), F2 gap fill
(short a gap-up that fails by 10:00), F3 failed breakout (short the 30-min high break that closes back under it),
F4 VWAP pullback (long gap names that hold VWAP and touch it after 10:30), F5 VWAP stretch reversion (both sides),
F6 momentum burst scalp (a 5-min bar up >= x% on >= 3x volume, small target/stop grid, short holds),
F7 flush reversion (a 5-min bar down >= x% on volume: buy, small target).
Families (phase fixed): F8 1-min momentum scalp (many small trades), F9 1-min extreme-move reversion, F10 opening
range on leveraged ETFs, F11 VWAP trend on index/leveraged ETFs, F12 1-min scalp on big stocks only.
Writes out/daytrade_search.json, prints DT_JSON lines.
Phase "crypto" (5-minute Binance bars, top 50 pairs by lifetime dollar volume, dead ones included; UTC days;
cost 0.10% per side = taker fee, stop slippage 0.05%; twin = same coin, same bar of the day, a random one of its previous 10 days):
C1 burst scalp, C2 flush reversion, C3 VWAP stretch reversion, C4 break of yesterday's high, C5 US-open range.
FOLLOW-UP PRE-REGISTERED 2026-12-21 ~01:30 UTC after the crypto run (C2 beat its twin, p_bonf < 0.001, but net
-0.08%/trade): --strong adds C6, only flushes of 2/3/5%+ on 5x/10x volume, wider targets/holds; --pick net chooses
each family's variant by TRAIN NET per trade (what pays), not by the gap to the twin. Same hold-out rule.
ROBUSTNESS PRE-REGISTERED 2026-12-21 ~01:35 UTC after C6 showed +0.48%/trade on the hold-out (p_bonf 0.66): rerun
with --cost 0.002 (0.20% per side) and --delay 0.002 (enter at the NEXT bar's open, 0.20% worse). Only C6 is judged.
SMALL-CAP ROBUSTNESS PRE-REGISTERED 2026-12-21 ~02:30 UTC after the small-cap run (F1 15-min range: train +0.36%,
hold-out +0.24% a trade at 0.25%/side, p_bonf 0.52): rerun at --cost 0.005 (0.50% per side, the spread of a thin
small cap in the first half hour) and report every family's net per year.
EQUITY FILTER PRE-REGISTERED 2026-12-21 ~02:40 UTC (owner: "לא נסחר כל יום, מנצל הזדמנויות"; the C6 and small-cap
F1 results worked for 2-3 years and then stopped): --equity-filter also reports each chosen variant traded only on
days when the same rule's trades of the previous 60 calendar days (>= 10, closed before that day) averaged > 0.
Bonferroni x2 more for this second look. PASS rule unchanged, applied to the filtered hold-out.
Usage: daytrade_search.py --phase gap --daily-run RUN --min5-runs R1,R2 | --phase fixed --fixed-run RUN
       | --phase crypto --crypto-run RUN
"""
import itertools
import json
import os
import subprocess
import sys
import zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COST, SLIP, BOOT = 0.001, 0.001, 3000
DELAY, ENTRY_SLIP = False, 0.0
TRAIN_END, HOLD_START = 2022, 2023
ACCOUNT, PER_TRADE = 20000.0, 20000.0 / 3
OUT = {}
ARGS = sys.argv[1:]


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


def emit(k, v):
    OUT[k] = v
    os.makedirs("out", exist_ok=True)
    json.dump(OUT, open(f"out/daytrade_search_{arg('--phase')}.json", "w"), indent=1)
    print("DT_JSON " + json.dumps({k: v}), flush=True)


def fetch(run_id, dest, name="data-sources-output"):
    repo, tok = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    lst = json.loads(subprocess.check_output(
        ["curl", "-sS", "-H", f"Authorization: Bearer {tok}", "-H", "Accept: application/vnd.github+json",
         f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"]))
    aid = [a for a in lst["artifacts"] if a["name"] == name][0]["id"]
    subprocess.check_call(["curl", "-sSL", "-o", f"/tmp/{run_id}.zip", "-H", f"Authorization: Bearer {tok}",
                           f"https://api.github.com/repos/{repo}/actions/artifacts/{aid}/zip"])
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(f"/tmp/{run_id}.zip") as z:
        z.extractall(dest)
    return dest


def boot(x, seed=7):
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return None
    rng = np.random.default_rng(seed)
    n, means = len(x), np.empty(BOOT)
    starts = np.arange(max(1, n - 2))
    for b in range(BOOT):
        s = rng.choice(starts, size=n // 3 + 1)
        means[b] = x[(s[:, None] + np.arange(3)).ravel()[:n] % n].mean()
    return float((means <= 0).mean())


def sim(p, k, side, stop_pct, tp_pct, hold):
    """Enter at the close of bar k; walk from bar k+1. Net return (fraction) after costs."""
    c, h, l, o = p["c"], p["h"], p["l"], p["o"]
    e = c[k]
    if DELAY and k + 1 < len(o):                                   # robustness: enter at the next bar's open, worse
        e = o[k + 1] * (1 + side * ENTRY_SLIP)                     # by ENTRY_SLIP (a market order into a fast move)
    if not e > 0:
        return None
    last = min(len(c) - 1, k + hold)
    if last <= k:
        return None
    sp = e * (1 - side * stop_pct) if stop_pct else None
    tp = e * (1 + side * tp_pct) if tp_pct else None
    for j in range(k + 1, last + 1):
        if sp is not None and ((side > 0 and l[j] <= sp) or (side < 0 and h[j] >= sp)):
            fill = (min(sp, o[j]) * (1 - SLIP)) if side > 0 else (max(sp, o[j]) * (1 + SLIP))
            return side * (fill / e - 1) - 2 * COST
        if tp is not None and ((side > 0 and h[j] >= tp) or (side < 0 and l[j] <= tp)):
            return side * (tp / e - 1) - 2 * COST
    return side * (c[last] / e - 1) - 2 * COST


def vwap(p):
    tp = (np.asarray(p["h"]) + np.asarray(p["l"]) + np.asarray(p["c"])) / 3
    v = np.maximum(np.asarray(p["v"]), 1)
    return np.cumsum(tp * v) / np.cumsum(v)


# ------------------------------------------------------------------ phase gap: signals on 5-minute bars
def gap_signals(p):
    """Yield (family, variant, k, side, stop_pct, tp_pct, hold) for one stock-day. All signals use bars <= k."""
    o, h, l, c, v, nv, n = p["o"], p["h"], p["l"], p["c"], p["v"], p["nv"], len(p["c"])
    vw = vwap(p)
    end = n - 1
    for nb in (1, 3, 6):                                           # F1 opening range 5/15/30 min
        if n <= nb + 2:
            continue
        hi, lo, vol = h[:nb].max(), l[:nb].min(), v[:nb].sum()
        for vm in (0, 2, 4):
            if vm and vol < vm * nv * nb:
                continue
            for k in range(nb, min(n - 1, nb + 18)):
                if c[k] > hi:
                    yield "F1", f"or{nb * 5}_v{vm}_{p['grp']}", k, 1, max(0.003, c[k] / lo - 1), None, end - k
                    break
    if p["grp"] == "gap" and n > 8:                                 # F2 gap fill
        if h[6:7].max() <= h[:6].max() and c[5] < o[0]:
            for tgt in (0.5, 1.0):
                gap_pts = o[0] - p["pc"]
                t = (c[5] - (o[0] - tgt * gap_pts)) / c[5]
                if t > 0.002:
                    yield "F2", f"fill{tgt}", 5, -1, max(0.003, h[:6].max() / c[5] - 1), t, end - 5
    if n > 10:                                                     # F3 failed breakout
        hi = h[:6].max()
        for k in range(6, min(n - 4, 30)):
            if h[k] > hi:
                for w in (1, 3):
                    for j in range(k, min(n - 1, k + w + 1)):
                        if c[j] < hi:
                            yield "F3", f"fail_w{w}_{p['grp']}", j, -1, max(0.003, h[k:j + 1].max() / c[j] - 1), None, end - j
                            break
                break
    if p["grp"] == "gap" and n > 14:                               # F4 VWAP pullback
        if (c[:12] > vw[:12]).all():
            for k in range(12, min(n - 1, 54)):
                if l[k] <= vw[k] and c[k] > vw[k]:
                    for tpm in (None, 0.02):
                        yield "F4", f"vwpb_tp{tpm}", k, 1, max(0.003, c[k] / l[k] - 1 + 0.002), tpm, end - k
                    break
    for k in range(12, n - 2):                                     # F5 VWAP stretch reversion
        dev = c[k] / vw[k] - 1
        for th in (0.03, 0.05):
            if abs(dev) >= th:
                side = -1 if dev > 0 else 1
                yield "F5", f"vwst{th}_{p['grp']}", k, side, th / 2, abs(dev) * 0.8, min(12, end - k)
        if abs(dev) >= 0.03:
            break
    fired6 = fired7 = 0
    for k in range(1, n - 1):                                      # F6 momentum burst scalp, F7 flush reversion
        r = c[k] / o[k] - 1
        if fired6 < 3 and r >= 0.01 and v[k] >= 3 * nv:
            fired6 += 1
            for th in (0.01, 0.02):
                if r < th:
                    continue
                for tpp, slp in ((0.005, 0.005), (0.01, 0.005), (0.01, 0.01), (0.02, 0.01)):
                    for hold in (3, 6, 12):
                        yield "F6", f"burst{th}_tp{tpp}_sl{slp}_h{hold}_{p['grp']}", k, 1, slp, tpp, min(hold, end - k)
        if fired7 < 3 and r <= -0.015 and v[k] >= 3 * nv:
            fired7 += 1
            for tpp, slp in ((0.005, 0.01), (0.01, 0.01), (0.02, 0.02)):
                for hold in (3, 12):
                    yield "F7", f"flush_tp{tpp}_sl{slp}_h{hold}_{p['grp']}", k, 1, slp, tpp, min(hold, end - k)


# ------------------------------------------------------------------ phase fixed: signals on 1-minute bars
LEV = {"TQQQ", "SQQQ", "SPXL", "SPXS", "UPRO", "SOXL", "SOXS", "TNA", "TZA", "LABU", "LABD", "TSLL", "NVDL"}
IDX = {"SPY", "QQQ", "IWM", "DIA"}


def fixed_signals(p):
    o, h, l, c, v, n, sym = p["o"], p["h"], p["l"], p["c"], p["v"], len(p["c"]), p["sym"]
    end = n - 1
    if n < 120:
        return
    nv = np.median(v[:30]) if p.get("nv") is None else p["nv"]
    kind = "lev" if sym in LEV else ("idx" if sym in IDX else "stk")
    fired8 = fired9 = 0
    for k in range(5, n - 2):
        r3 = c[k] / c[k - 3] - 1
        if fired8 < 5 and v[k] >= 3 * nv and r3 >= 0.004:        # F8/F12 1-min momentum scalp
            fired8 += 1
            fam = "F12" if kind == "stk" else "F8"
            for tpp, slp in ((0.002, 0.002), (0.003, 0.002), (0.005, 0.003), (0.01, 0.005)):
                for hold in (5, 15, 30):
                    yield fam, f"m1burst_tp{tpp}_sl{slp}_h{hold}_{kind}", k, 1, slp, tpp, min(hold, end - k)
        if fired9 < 5 and r3 <= -0.006 and v[k] >= 3 * nv:      # F9 extreme 1-3 min move reversion
            fired9 += 1
            for tpp, slp in ((0.003, 0.003), (0.005, 0.005)):
                for hold in (10, 30):
                    yield "F9", f"m1flush_tp{tpp}_sl{slp}_h{hold}_{kind}", k, 1, slp, tpp, min(hold, end - k)
    if kind == "lev":                                              # F10 opening range on leveraged ETFs
        for nb in (5, 15, 30):
            hi, lo = max(h[:nb]), min(l[:nb])
            for k in range(nb, min(n - 1, nb + 90)):
                if c[k] > hi:
                    yield "F10", f"lev_or{nb}", k, 1, max(0.003, c[k] / lo - 1), None, end - k
                    break
    if kind in ("lev", "idx"):                                     # F11 VWAP trend after 10:00
        vw = vwap(p)
        for k in range(30, min(n - 1, 240)):
            if c[k] > vw[k] and c[k - 1] <= vw[k - 1]:
                yield "F11", f"vwtrend_{kind}", k, 1, max(0.002, c[k] / vw[k] - 1 + 0.003), None, end - k
                break


# ------------------------------------------------------------------ phase crypto: 5-minute bars, 24/7, UTC days
def crypto_signals(p):
    """C1 burst scalp, C2 flush reversion, C3 VWAP stretch, C4 break of yesterday's high, C5 US-open range (13:30 UTC).
    p['nv'] = median 5-min volume of the coin's previous day; p['ph'] = previous day's high. Exits by 23:55 UTC."""
    o, h, l, c, v, nv, n = p["o"], p["h"], p["l"], p["c"], p["v"], p["nv"], len(p["c"])
    end = n - 1
    vw = vwap(p)
    f1 = f2 = 0
    for k in range(1, n - 1):
        r = c[k] / o[k] - 1
        if f1 < 6 and r >= 0.01 and v[k] >= 3 * nv:
            f1 += 1
            for th in (0.01, 0.02):
                if r < th:
                    continue
                for tpp, slp in ((0.005, 0.005), (0.01, 0.005), (0.01, 0.01), (0.02, 0.01), (0.03, 0.015)):
                    for hold in (3, 12, 48):
                        yield "C1", f"burst{th}_tp{tpp}_sl{slp}_h{hold}", k, 1, slp, tpp, min(hold, end - k)
        if f2 < 6 and r <= -0.015 and v[k] >= 3 * nv:
            f2 += 1
            for tpp, slp in ((0.005, 0.01), (0.01, 0.01), (0.02, 0.02)):
                for hold in (6, 24):
                    yield "C2", f"flush_tp{tpp}_sl{slp}_h{hold}", k, 1, slp, tpp, min(hold, end - k)
    for k in range(24, n - 2):
        dev = c[k] / vw[k] - 1
        if abs(dev) >= 0.04:
            side = -1 if dev > 0 else 1
            for hold in (12, 48):
                yield "C3", f"vwst0.04_h{hold}", k, side, 0.02, abs(dev) * 0.8, min(hold, end - k)
            break
    if p.get("ph"):
        for k in range(1, n - 1):
            if c[k] > p["ph"] and c[k - 1] <= p["ph"]:
                for vm in (0, 2):
                    if vm and v[k] < vm * nv:
                        continue
                    for slp in (0.02, 0.04):
                        yield "C4", f"brkph_v{vm}_sl{slp}", k, 1, slp, None, end - k
                break
    if arg("--strong"):                                            # C6 (follow-up 21.12 ~01:30 UTC): only the
        f6 = 0                                                     # strongest flushes, where the reversal might
        for k in range(1, n - 1):                                  # outrun the costs
            r = c[k] / o[k] - 1
            if f6 < 4 and r <= -0.02 and v[k] >= 5 * nv:
                f6 += 1
                for th in (0.02, 0.03, 0.05):
                    for vm in (5, 10):
                        if r > -th or v[k] < vm * nv:
                            continue
                        for tpp, slp in ((0.01, 0.02), (0.02, 0.02), (0.03, 0.03), (0.05, 0.04)):
                            for hold in (6, 24, 72):
                                yield "C6", f"bigflush{th}_v{vm}_tp{tpp}_sl{slp}_h{hold}", k, 1, slp, tpp, min(hold, end - k)
    k0 = 162                                                       # 13:30 UTC = bar 162 of the UTC day
    if n > k0 + 10:
        for nb in (3, 6):
            hi, lo = h[k0:k0 + nb].max(), l[k0:k0 + nb].min()
            for k in range(k0 + nb, min(n - 1, k0 + nb + 24)):
                if c[k] > hi:
                    yield "C5", f"usopen_or{nb * 5}", k, 1, max(0.003, c[k] / lo - 1), None, end - k
                    break


def phase_crypto():
    global COST, SLIP, DELAY, ENTRY_SLIP
    COST, SLIP = 0.001, 0.0005                                     # taker 0.10% per side; stop slippage 0.05%
    if arg("--cost"):
        COST = float(arg("--cost"))
    if arg("--delay"):
        DELAY, ENTRY_SLIP = True, float(arg("--delay"))
    d = fetch(arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    m5 = pd.read_parquet(os.path.join(d, "crypto_5m.parquet"))
    m5["date"] = m5["t"].dt.floor("D").dt.tz_localize(None)
    m5["k"] = ((m5["t"] - m5["t"].dt.floor("D")).dt.total_seconds() // 300).astype(int)
    m5 = m5.sort_values(["date", "symbol", "k"])
    alldays = sorted(m5["date"].unique())
    prev = {}

    def days():
        for t, day in m5.groupby("date", sort=True):
            pairs = {}
            for sym, g in day.groupby("symbol", sort=False):
                v = g["volume"].values.astype(float)
                h = g["high"].values.astype(float)
                pv = prev.get(sym)
                prev[sym] = (float(np.median(v)), float(h.max()), len(g))
                if len(g) < 280 or g["k"].iloc[0] != 0 or pv is None or pv[2] < 280 or not pv[0] > 0:
                    continue
                pairs[sym] = dict(grp="crypto", sym=sym, o=g["open"].values.astype(float), h=h,
                                  l=g["low"].values.astype(float), c=g["close"].values.astype(float), v=v,
                                  nv=pv[0], ph=pv[1])
            if pairs:
                yield pd.Timestamp(t), pairs

    res = run(days(), crypto_signals, "time")
    nd = dict(hold=sum(1 for t in alldays if pd.Timestamp(t).year >= HOLD_START))
    table, verdicts = judge(res, nd)
    emit("data", dict(days=len(alldays), symbols=int(m5["symbol"].nunique()), first=str(pd.Timestamp(alldays[0]).date()),
                      last=str(pd.Timestamp(alldays[-1]).date())))
    emit("variants", table)
    emit("verdicts", verdicts)


# ------------------------------------------------------------------ the test
def run(days, signal_fn, twin_mode):
    """days: iterable of (date, {sym: pair}). Returns per-variant arrays of (date, net, twin)."""
    res, rng, hist = {}, np.random.default_rng(42), {}
    for t, pairs in days:
        syms = list(pairs)
        for sym, p in pairs.items():
            for fam, var, k, side, sl, tp, hold in signal_fn(p):
                if hold < 1:
                    continue
                net = sim(p, k, side, sl, tp, hold)
                if net is None:
                    continue
                if twin_mode == "symbol":
                    others = [s for s in syms if s != sym and pairs[s]["grp"] == p["grp"] and len(pairs[s]["c"]) > k + 1]
                    if not others:
                        continue
                    q, kk = pairs[others[rng.integers(len(others))]], k
                else:
                    # same symbol, same bar of the day, a random one of its previous 10 days: a twin taken from the
                    # same day would share the path that produced the signal (a bias in the strategy's favour)
                    past = [q for q in hist.get(sym, []) if len(q["c"]) > k + 1]
                    if not past:
                        continue
                    q, kk = past[rng.integers(len(past))], k
                tw = sim(q, kk, side, sl, tp, min(hold, len(q["c"]) - 1 - kk))
                if tw is None:
                    continue
                res.setdefault((fam, var), []).append((t, net, tw))
        for sym, p in pairs.items():
            hist.setdefault(sym, []).append(p)
            del hist[sym][:-10]
    return res


def judge(res, ndays_by_period):
    fams = sorted({f for f, _ in res})
    nf = len(fams)
    table, verdicts = {}, {}
    for (fam, var), rows in res.items():
        df = pd.DataFrame(rows, columns=["t", "net", "tw"])
        df["y"] = df["t"].dt.year
        tr, ho = df[df["y"] <= TRAIN_END], df[df["y"] >= HOLD_START]
        table[f"{fam}:{var}"] = dict(
            train_n=int(len(tr)), train_net=round(float(tr["net"].mean()), 5) if len(tr) else None,
            train_diff=round(float((tr["net"] - tr["tw"]).mean()), 5) if len(tr) else None,
            hold_n=int(len(ho)), hold_net=round(float(ho["net"].mean()), 5) if len(ho) else None,
            hold_diff=round(float((ho["net"] - ho["tw"]).mean()), 5) if len(ho) else None)
    for fam in fams:
        cands = {k: v for k, v in table.items() if k.startswith(fam + ":") and v["train_n"] >= 100}
        if not cands:
            verdicts[fam] = dict(note="too few train trades")
            continue
        key = "train_net" if arg("--pick") == "net" else "train_diff"
        best = max(cands, key=lambda k: cands[k][key])
        rows = pd.DataFrame(res[(fam, best.split(":", 1)[1])], columns=["t", "net", "tw"])
        if arg("--dump"):                                          # per-trade record of the chosen variant, for
            os.makedirs("out", exist_ok=True)                      # the adaptive layer (adaptive_switch.py)
            rows.assign(family=fam, variant=best, phase=arg("--phase")).to_parquet(
                f"out/trades_{arg('--phase')}_{fam}.parquet", index=False)
        ho = rows[rows["t"].dt.year >= HOLD_START].copy()
        if len(ho) < 50:
            verdicts[fam] = dict(chosen=best, note="too few hold-out trades")
            continue
        ho["d"] = ho["net"] - ho["tw"]
        wk = ho.groupby(ho["t"].dt.to_period("W"))["d"].mean()
        p = boot(wk.values)
        pb = None if p is None else min(1.0, p * nf)
        tpd = len(ho) / max(1, ndays_by_period["hold"])
        net = float(ho["net"].mean())
        filt = {}
        if arg("--equity-filter"):
            # take a trade only if the same rule's trades of the previous 60 calendar days (at least 10, all closed
            # before this day) averaged above zero: a point-in-time switch, no fitting
            r2 = rows.sort_values("t").reset_index(drop=True)
            daily = r2.groupby("t")["net"].agg(["sum", "count"])
            cs, cc = daily["sum"].cumsum(), daily["count"].cumsum()
            keep_day = {}
            for t in daily.index:
                lo = t - pd.Timedelta(days=60)
                a = cs[(cs.index < t) & (cs.index >= lo)]
                b = cc[(cc.index < t) & (cc.index >= lo)]
                before = cs[cs.index < lo]
                n_ = (b.iloc[-1] - (cc[cc.index < lo].iloc[-1] if len(before) else 0)) if len(b) else 0
                s_ = (a.iloc[-1] - (before.iloc[-1] if len(before) else 0)) if len(a) else 0
                keep_day[t] = bool(n_ >= 10 and s_ / n_ > 0)
            fh = r2[r2["t"].map(keep_day) & (r2["t"].dt.year >= HOLD_START)].copy()
            if len(fh) >= 50:
                fh["d"] = fh["net"] - fh["tw"]
                pf = boot(fh.groupby(fh["t"].dt.to_period("W"))["d"].mean().values)
                filt = dict(filt_trades=int(len(fh)), filt_net=round(float(fh["net"].mean()), 5),
                            filt_vs_random=round(float(fh["d"].mean()), 5),
                            filt_p_bonf=None if pf is None else round(min(1.0, pf * nf * 2), 4),
                            filt_ils_per_day_20k=round(float(fh["net"].mean()) * PER_TRADE * len(fh) / max(1, ndays_by_period["hold"]), 1),
                            filt_by_year={int(y): [int(len(g)), round(float(g["net"].mean()), 5)] for y, g in fh.groupby(fh["t"].dt.year)})
        allr = rows.assign(y=rows["t"].dt.year)
        by_year = {int(y): [int(len(g)), round(float(g["net"].mean()), 5)] for y, g in allr.groupby("y")}
        verdicts[fam] = dict(chosen=best, by_year_n_net=by_year, hold_trades=int(len(ho)), trades_per_day=round(tpd, 2),
                             hold_net_per_trade=round(net, 5), hold_vs_random=round(float(ho["d"].mean()), 5),
                             p_bonf=None if pb is None else round(pb, 4),
                             ils_per_day_20k=round(net * PER_TRADE * tpd, 1),
                             passed=bool(pb is not None and pb < 0.05 and ho["d"].mean() > 0 and net > 0), **filt)
    return table, verdicts


def phase_gap():
    global COST, SLIP
    if arg("--cost"):                                              # small caps: wider spreads
        COST = SLIP = float(arg("--cost"))
    dd = fetch(arg("--daily-run"), "/tmp/dly")
    daily = pd.read_parquet(os.path.join(dd, "daily_ohlc.parquet")).sort_values(["symbol", "date"])
    daily["prev_close"] = daily.groupby("symbol")["close"].shift(1)
    daily["avgvol"] = daily.groupby("symbol")["volume"].transform(lambda v: v.rolling(20, min_periods=15).mean().shift(1))
    info = daily.set_index(["date", "symbol"])[["open", "prev_close", "avgvol"]]
    del daily
    frames, picks = [], []
    for r in arg("--min5-runs").split(","):
        d = fetch(r, f"/tmp/m{r}")
        for f in os.listdir(d):
            if f.startswith("min5_pick_"):
                picks.append(pd.read_parquet(os.path.join(d, f)))
            elif f.startswith("min5_") and f.endswith(".parquet"):
                frames.append(pd.read_parquet(os.path.join(d, f)))
    m5 = pd.concat(frames, ignore_index=True)
    m5 = m5.merge(pd.concat(picks)[["date", "symbol", "group"]], on=["date", "symbol"]).sort_values(["date", "symbol", "m"])
    alldays = sorted(m5["date"].unique())

    def days():
        for t, day in m5.groupby("date", sort=True):
            pairs = {}
            for sym, g in day.groupby("symbol", sort=False):
                key = (t, sym)
                if key not in info.index or g["m"].iloc[0] != 0 or len(g) < 60:
                    continue
                o_d, pc, av = info.loc[key]
                if not (pc > 0) or abs(g["open"].iloc[0] / o_d - 1) > 0.03 or not (av > 0):
                    continue
                pairs[sym] = dict(grp=g["group"].iloc[0], o=g["open"].values.astype(float), h=g["high"].values.astype(float),
                                  l=g["low"].values.astype(float), c=g["close"].values.astype(float),
                                  v=g["volume"].values.astype(float), pc=float(pc), nv=float(av) / 78.0)
            if pairs:
                yield pd.Timestamp(t), pairs

    res = run(days(), gap_signals, "symbol")
    nd = dict(hold=sum(1 for t in alldays if pd.Timestamp(t).year >= HOLD_START))
    table, verdicts = judge(res, nd)
    emit("data", dict(days=len(alldays), first=str(pd.Timestamp(alldays[0]).date()), last=str(pd.Timestamp(alldays[-1]).date())))
    emit("variants", table)
    emit("verdicts", verdicts)


def phase_fixed():
    d = fetch(arg("--fixed-run"), "/tmp/fx")
    m1 = pd.concat([pd.read_parquet(os.path.join(d, f)) for f in os.listdir(d) if f.startswith("min1_fixed_")])
    m1 = m1.sort_values(["date", "symbol", "m"])
    alldays = sorted(m1["date"].unique())
    nvol = {}

    def days():
        for t, day in m1.groupby("date", sort=True):
            pairs = {}
            for sym, g in day.groupby("symbol", sort=False):
                if g["m"].iloc[0] > 2 or len(g) < 300:
                    continue
                v = g["volume"].values.astype(float)
                prev = nvol.get(sym)
                nvol[sym] = float(np.median(v)) if prev is None else 0.95 * prev + 0.05 * float(np.median(v))
                pairs[sym] = dict(grp="fixed", sym=sym, o=g["open"].values.astype(float).tolist(),
                                  h=g["high"].values.astype(float).tolist(), l=g["low"].values.astype(float).tolist(),
                                  c=g["close"].values.astype(float).tolist(), v=v.tolist(), nv=prev)
            if pairs:
                yield pd.Timestamp(t), {s: p for s, p in pairs.items() if p["nv"]}

    res = run(days(), fixed_signals, "time")
    nd = dict(hold=sum(1 for t in alldays if pd.Timestamp(t).year >= HOLD_START))
    table, verdicts = judge(res, nd)
    emit("data", dict(days=len(alldays), symbols=int(m1["symbol"].nunique()), first=str(pd.Timestamp(alldays[0]).date()),
                      last=str(pd.Timestamp(alldays[-1]).date())))
    emit("variants", table)
    emit("verdicts", verdicts)


if __name__ == "__main__":
    {"gap": phase_gap, "small": phase_gap, "fixed": phase_fixed, "crypto": phase_crypto}[arg("--phase")]()
