"""NY version of ta_ml_movers.py (owner 29.12 "תמשיך לפתח את המערכת ולהגיע לרווחיות"). PRE-REGISTERED 29.12 19:00Z before
running: same features, model, walk-forward, books and random baseline as the Tel Aviv v2 run; both exits (+1% limit,
hold to close) are reported. Data: Yahoo 5-minute bars, last ~60 days, current S&P 500 members (fetched at run time from
Wikipedia; the daily universe is every member with median 10-day turnover >= $20M, picked by data, no fixed list).
Decisions 10:30 / 11:30 / 13:00 New York time; market feature = SPY. Costs 0.05% and 0.15% round trip.
Caveat: current members over the last 60 days (small survivorship bias). Aggregates only are printed."""
"""v2 (29.12 18:45Z, owner "הכל לפי הנרות, צריך ללמוד את הזויות והדפוסים"): adds the last 12 candles themselves
(close vs now, body, wicks, volume) and the slope of the move over 6/12/24 bars, a second model (a small neural net,
sklearn MLP, fixed settings), and the hold-to-close exit as a reported book with its own random baseline. Note: v1's
hold-to-close numbers were seen before v2 was written.
A learning model that picks Tel Aviv stocks that will run, from real 5-minute bars only (owner 29.12 "אני לא צריך כלל
שיזהה אותם, אני צריך שהמערכת תזהה פשוט"). PRE-REGISTERED 29.12 18:30Z, before running:
  data      Claude's private archive (Trading-lab-collab claude/tase-intraday): Yahoo 5m, 552 TA stocks + TA-125,
            2026-10-01..2026-12-25. Missing bars stay missing; nothing is filled.
  decisions 10:30, 11:30, 13:00. Known: only bars that ended before the decision. Entry: the open of the decision bar.
  universe  stock has the decision bar with volume, and median daily turnover over its previous 10 days >= ILS 200k
  features  gap (open / prev close), return open->decision, last 30 and 60 min, position in the day's range so far,
            distance from VWAP, volume so far vs its 10-day median at the same time, 5-min volatility so far, previous
            day's return and range, previous 5 days' return, TA-125 return since open and last 30 min, the stock's rank
            of open->decision return that day, decision slot
  label     the day's high after entry >= entry +1%
  model     sklearn HistGradientBoostingClassifier, fixed settings (max_iter 200, learning_rate 0.05, max_depth 3,
            min_samples_leaf 50), no tuning. Walk-forward: from the 16th day on, every test day is predicted by a
            model trained only on earlier days (refit every 3 days).
  book      the 5 highest predictions per decision, ILS 3,000 each, sell at +1% (resting limit) if reached, else the
            day's last bar close; 0.2% round trip (0.3% stress). Chance: 300 draws of 5 random stocks per decision,
            same exits. Report per trade, total, worst week, drawdown, hit rate (label), share of random >= model."""
import csv
import glob
import gzip
import json
import os
import random
from collections import defaultdict
from datetime import datetime
from statistics import median, pstdev
from zoneinfo import ZoneInfo

try:
    import numpy as np
    import sklearn  # noqa: F401
except ImportError:  # the experiment runner has bare Python
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numpy", "scikit-learn"])
    import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
MODEL = os.environ.get("MODEL", "hgb")

IL = ZoneInfo("America/New_York")
SLOTS = ["10:30", "11:30", "13:00"]
import re
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor


def sp500():
    req = urllib.request.Request("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                                 headers={"User-Agent": "Mozilla/5.0 research"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf8")
    tab = html[html.index('id="constituents"'):]
    tab = tab[:tab.index("</table>")]
    syms = []
    for row in tab.split("<tr")[1:]:
        m = re.search(r"<td[^>]*>(.*?)</td>", row, re.S)
        if m:
            t = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            if re.fullmatch(r"[A-Z][A-Z.]{0,6}", t):
                syms.append(t)
    if len(syms) < 400:
        raise SystemExit(f"S&P 500 list parse failed: {len(syms)}")
    return sorted({x.replace(".", "-") for x in syms})


def fetch(sym):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(sym)
           + "?interval=5m&range=60d&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
    for k in range(3):
        try:
            j = json.load(urllib.request.urlopen(req, timeout=30))
            r0 = j["chart"]["result"][0]
            ts = r0.get("timestamp") or []
            q = r0["indicators"]["quote"][0]
            out = []
            for i, t in enumerate(ts):
                v = [q[f][i] for f in ("open", "high", "low", "close", "volume")]
                if None in v[:4]:
                    continue
                out.append((t, *map(float, v[:4]), float(v[4] or 0)))
            return sym, out
        except Exception:
            time.sleep(2 + 3 * k)
    return sym, []


import time
SYMS = sp500()
print("SP500_SYMBOLS", len(SYMS), flush=True)
bars = defaultdict(lambda: defaultdict(list))
with ThreadPoolExecutor(8) as ex:
    for s, rows_ in ex.map(fetch, SYMS + ["SPY"]):
        for t, o, h, l, c, v in rows_:
            dt = datetime.fromtimestamp(t, IL)
            hm = dt.strftime("%H:%M")
            if hm < "09:30" or hm >= "16:00" or dt.minute % 5:
                continue
            bars[s][dt.date()].append((hm, o, h, l, c, v))
for s in bars:
    for d in bars[s]:
        bars[s][d].sort()
print("FETCHED", sum(1 for s in bars if bars[s]), flush=True)
idx = bars.pop("SPY", {})
days_all = sorted({d for s in bars for d in bars[s]})


def mkt(d, T):
    b = idx.get(d)
    if not b:
        return 0.0, 0.0
    known = [x for x in b if x[0] < T]
    if not known:
        return 0.0, 0.0
    o = b[0][1]
    last = known[-1][4]
    p30 = [x for x in known if x[0] < f"{int(T[:2]) - (1 if T[3:] == '00' else 0):02d}:{'30' if T[3:] == '00' else '00'}"]
    return last / o - 1, (last / p30[-1][4] - 1) if p30 else 0.0


rows = []
for s, days in bars.items():
    ds = sorted(days)
    for i, d in enumerate(ds):
        if i < 10:
            continue
        b = days[d]
        prevb = days[ds[i - 1]]
        prev_close = prevb[-1][4]
        turn10 = [sum(x[4] * x[5] for x in days[ds[j]]) for j in range(i - 10, i)]
        if median(turn10) < 20e6:
            continue
        p5 = days[ds[i - 5]][-1][4]
        prev_ret = prev_close / days[ds[i - 2]][-1][4] - 1 if i >= 2 else 0.0
        prev_rng = max(x[2] for x in prevb) / min(x[3] for x in prevb) - 1
        o = b[0][1]
        for si, T in enumerate(SLOTS):
            ent = next((x for x in b if x[0] == T), None)
            if ent is None or ent[5] <= 0:
                continue
            known = [x for x in b if x[0] < T]
            if len(known) < 4:
                continue
            e = ent[1]
            after = [x for x in b if x[0] >= T]
            hi_after = max(x[2] for x in after)
            last = after[-1][4]
            cum_v = sum(x[5] for x in known)
            hist_v = [sum(x[5] for x in days[ds[j]] if x[0] < T) for j in range(i - 10, i)]
            mv = median(hist_v) or 1.0
            pv = sum((x[2] + x[3] + x[4]) / 3 * x[5] for x in known)
            vw = pv / cum_v if cum_v else known[-1][4]
            lc = known[-1][4]
            hi, lo = max(x[2] for x in known), min(x[3] for x in known)
            rets = [known[k][4] / known[k - 1][4] - 1 for k in range(1, len(known))]
            m0, m30 = mkt(d, T)
            seq = {}
            last12 = known[-12:]
            base_c = last12[-1][4]
            vmed = median(x[5] for x in known) or 1.0
            for q in range(12):
                x = last12[q - 12] if len(last12) >= 12 - q else None
                if x is None or len(last12) < 12 - q:
                    x = last12[0]
                rngx = (x[2] - x[3]) or 1e-9
                seq[f"c{q}_ret"] = x[4] / base_c - 1                     # where each candle closed vs now
                seq[f"c{q}_body"] = (x[4] - x[1]) / base_c                # candle body (up/down) size
                seq[f"c{q}_up"] = (x[2] - max(x[1], x[4])) / rngx         # upper wick share
                seq[f"c{q}_lo"] = (min(x[1], x[4]) - x[3]) / rngx         # lower wick share
                seq[f"c{q}_v"] = x[5] / vmed                              # volume vs the day's median bar
            cl = [x[4] for x in known]
            for w in (6, 12, 24):
                y = np.array(cl[-w:]) / cl[-1]
                xx = np.arange(len(y))
                seq[f"slope{w}"] = float(np.polyfit(xx, y, 1)[0]) if len(y) > 2 else 0.0   # angle of the move
            f = dict(gap=o / prev_close - 1, r_open=lc / o - 1, r30=lc / known[max(0, len(known) - 7)][4] - 1,
                     r60=lc / known[max(0, len(known) - 13)][4] - 1, rng_pos=(lc - lo) / (hi - lo) if hi > lo else 0.5,
                     vwap_d=lc / vw - 1, vol_ratio=cum_v / mv, vol5=pstdev(rets) if len(rets) > 2 else 0.0,
                     prev_ret=prev_ret, prev_rng=prev_rng, prev5=prev_close / p5 - 1, m0=m0, m30=m30, slot=si)
            if os.environ.get("SEQ", "1") == "1":
                f.update(seq)
            # outcome: +1% resting limit if reached after entry (entry bar included), else last close
            ret = 1.0 if hi_after >= e * 1.01 else 100 * (last / e - 1)
            rows.append(dict(d=d, s=s, T=T, f=f, y=int(hi_after >= e * 1.01), ret=ret, hold=100 * (last / e - 1)))
# rank of r_open within each (day, slot)
grp = defaultdict(list)
for r in rows:
    grp[(r["d"], r["T"])].append(r)
for g in grp.values():
    order = sorted(g, key=lambda r: r["f"]["r_open"])
    for k, r in enumerate(order):
        r["f"]["rank_open"] = k / max(1, len(order) - 1)
NAMES = sorted(rows[0]["f"])
days = sorted({r["d"] for r in rows})
print("ROWS", len(rows), "DAYS", len(days), "BASE_HIT", round(100 * sum(r["y"] for r in rows) / len(rows), 1), flush=True)

X = lambda rs: np.array([[r["f"][n] for n in NAMES] for r in rs])
picks = defaultdict(list)                      # (d,T) -> rows picked by the model
model, last_fit = None, -99
for k, d in enumerate(days):
    if k < 15:
        continue
    if k - last_fit >= 3 or model is None:
        tr = [r for r in rows if r["d"] < d]
        if MODEL == "mlp":
            model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300,
                                                                  early_stopping=True, random_state=0))
        else:
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=50,
                                                   random_state=0)
        model.fit(np.nan_to_num(X(tr)), np.array([r["y"] for r in tr]))
        last_fit = k
    for T in SLOTS:
        g = grp.get((d, T), [])
        if len(g) < 10:
            continue
        p = model.predict_proba(np.nan_to_num(X(g)))[:, 1]
        for r, q in zip(g, p):
            r["p"] = float(q)
        picks[(d, T)] = sorted(g, key=lambda r: -r["p"])[:5]
test_keys = sorted(picks)
print("TEST_DAYS", len({d for d, _ in test_keys}), "first", str(test_keys[0][0]), "last", str(test_keys[-1][0]), flush=True)


def book(sel, cost, field="ret"):
    trades = [(d, T, r[field] - cost) for (d, T), rs in sel.items() for r in rs]
    if not trades:
        return {}
    day = defaultdict(float)
    week = defaultdict(float)
    for d, T, x in trades:
        day[d] += 30 * x
        week[d.isocalendar()[:2]] += 30 * x
    eq = peak = dd = 0.0
    for d in sorted(day):
        eq += day[d]
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    xs = [x for *_, x in trades]
    return dict(n=len(xs), per_trade=round(sum(xs) / len(xs), 3), total_ils=round(sum(xs) * 30),
                worst_week_ils=round(min(week.values())), max_dd_ils=round(dd), win=round(100 * sum(x > 0 for x in xs) / len(xs)))


res = {}
rng = random.Random(0)
for cost in (0.05, 0.15):
    for T in SLOTS + ["all"]:
        sel = {k: v for k, v in picks.items() if T == "all" or k[1] == T}
        m = book(sel, cost)
        hit = [r["y"] for rs in sel.values() for r in rs]
        m["hit_pct"] = round(100 * sum(hit) / len(hit), 1)
        m["hold_to_close"] = book(sel, cost, "hold").get("per_trade")
        rnd, rhit, rhold = [], [], []
        for _ in range(300):
            rs = {k: rng.sample(grp[k], 5) for k in sel}
            rnd.append(book(rs, cost)["per_trade"])
            rhold.append(book(rs, cost, "hold")["per_trade"])
            rhit.append(100 * sum(r["y"] for v in rs.values() for r in v) / (5 * len(rs)))
        m["random_per_trade_mean"] = round(float(np.mean(rnd)), 3)
        m["random_p95"] = round(float(np.percentile(rnd, 95)), 3)
        m["share_random_ge_model"] = round(float(np.mean(np.array(rnd) >= m["per_trade"])), 3)
        m["random_hit_pct"] = round(float(np.mean(rhit)), 1)
        m["random_hold_mean"] = round(float(np.mean(rhold)), 3)
        m["share_random_hold_ge_model"] = round(float(np.mean(np.array(rhold) >= m["hold_to_close"])), 3)
        hb = book(sel, cost, "hold")
        m["hold_total_ils"], m["hold_worst_week_ils"], m["hold_dd_ils"] = hb["total_ils"], hb["worst_week_ils"], hb["max_dd_ils"]
        res[f"{T}_cost{cost}"] = m
print("ML_JSON", MODEL, os.environ.get("SEQ", "1"), json.dumps(res), flush=True)
imp = model.feature_importances_ if hasattr(model, "feature_importances_") else None
print("FEATURES", NAMES, flush=True)

# ---- diagnostics (added 29.12 19:00Z after the first NY run; descriptive only) ----
import statistics as _st
from datetime import datetime as _dt
_today = _dt.now(IL).date()
for T in SLOTS:
    sel = {k: v for k, v in picks.items() if k[1] == T and k[0] < _today}
    ks = sorted(sel)
    h = len(ks) // 2
    def _m(keys, f):
        return round(_st.mean(f(k) for k in keys), 3)
    mod = lambda k: _st.mean(r["hold"] for r in sel[k]) - 0.05
    rnd = lambda k: _st.mean(r["hold"] for r in grp[k]) - 0.05
    vol = lambda k: _st.mean(r["hold"] for r in sorted(grp[k], key=lambda r: -r["f"]["vol5"])[:5]) - 0.05
    spy = []
    for k in ks:
        b = idx.get(k[0])
        e = next((x for x in b if x[0] == T), None) if b else None
        spy.append(100 * (b[-1][4] / e[1] - 1) if e else 0.0)
    exc = [mod(k) - rnd(k) for k in ks]
    corr = float(np.corrcoef(exc, spy)[0, 1]) if len(ks) > 2 else 0.0
    print("DIAG", T, "days", len(ks), "model_hold", _m(ks, mod), "first_half", _m(ks[:h], mod), "second_half", _m(ks[h:], mod),
          "random", _m(ks, rnd), "top5_vol5", _m(ks, vol), "spy_T_to_close_mean", round(_st.mean(spy), 3),
          "corr(model-minus-random, spy)", round(corr, 2), flush=True)

# ---- market-neutral check (29.12 21:30Z): subtract beta x SPY from entry to the close. Beta per stock from its 5-minute
# returns vs SPY over the 10 sessions before the day (known before the decision). Descriptive.
def _beta(s, d):
    ds = sorted(bars[s])
    i = ds.index(d)
    xs, ys = [], []
    for dd in ds[max(0, i - 10):i]:
        a = {x[0]: x[4] for x in bars[s][dd]}
        m = {x[0]: x[4] for x in idx.get(dd, [])}
        ks = sorted(set(a) & set(m))
        for k0, k1 in zip(ks, ks[1:]):
            xs.append(m[k1] / m[k0] - 1)
            ys.append(a[k1] / a[k0] - 1)
    if len(xs) < 100 or np.var(xs) == 0:
        return 1.0
    return float(np.cov(xs, ys)[0, 1] / np.var(xs))


for T in SLOTS:
    sel = {k: v for k, v in picks.items() if k[1] == T and k[0] < _today}
    ks = sorted(sel)
    out = dict(model_raw=[], model_b1=[], model_beta=[], rnd_beta=[], betas=[])
    for k in ks:
        b = idx.get(k[0])
        e = next((x for x in b if x[0] == T), None) if b else None
        spy = 100 * (b[-1][4] / e[1] - 1) if e else 0.0
        for r in sel[k]:
            be = _beta(r["s"], k[0])
            out["betas"].append(be)
            out["model_raw"].append(r["hold"] - 0.05)
            out["model_b1"].append(r["hold"] - spy - 0.05)
            out["model_beta"].append(r["hold"] - be * spy - 0.05)
        sample = random.Random(hash(k) & 0xffff).sample(grp[k], min(25, len(grp[k])))
        for r in sample:
            out["rnd_beta"].append(r["hold"] - _beta(r["s"], k[0]) * spy - 0.05)
    h = len(out["model_beta"]) // 2
    print("HEDGE", T, {kk: round(float(np.mean(v)), 3) for kk, v in out.items()},
          "model_beta_halves", round(float(np.mean(out["model_beta"][:h])), 3), round(float(np.mean(out["model_beta"][h:])), 3),
          "t", round(float(np.mean(out["model_beta"]) / (np.std(out["model_beta"]) / np.sqrt(len(out["model_beta"])))), 2),
          flush=True)
