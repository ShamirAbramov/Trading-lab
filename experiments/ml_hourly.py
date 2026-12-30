"""(30.12 09:30 IL, Dot's causal review in Trading-lab-collab #1: (1) the decision gate no longer uses the entry bar's
volume; a candidate with no entry bar stays in the ranking and, if picked, is counted as censored (no fill, 0, no
cost); (2) ranks are made from decision-time features only (unchanged) and censored picks are reported, not dropped;
(3) the 5-session exit (D) is the close of the 5th EXCHANGE session after the decision day (market-index calendar);
a pick with no bar that day is censored. Costs also stressed at 0.20% (NY). Prints the decision ledger as LEDGER rows.
Baseline settings, thresholds and model are unchanged.)
(30.12 02:30 IL fix after the first TA run found no rows: decision slots now match the first bar that starts in
[T, T+60) and 'known' means bars that ENDED by T; for NY, whose bars start on :30, this is identical.)
Two-year walk-forward of the candle learning model on real HOURLY bars (owner 29.12 "המערכת תזהה פשוט", "ללמוד את
הזויות והדפוסים", "תמשיך בפיתוח הבינה המלאכותית לזיהוי רווחיות"). PRE-REGISTERED 30.12 01:40 IL, before any run.

Data: Yahoo 60-minute bars, range 730d (the longest real intraday history Yahoo serves), fetched at run time.
  ny: current S&P 500 members (Wikipedia, read at run time), market = SPY, decisions at 10:30 / 11:30 / 13:30 NY time,
      universe that day = median 10-day dollar turnover >= $20M; costs 0.05% and 0.15% round trip.
  ta: current TA-125 members (Wikipedia, read at run time; ".TA" on Yahoo), market = ^TA125.TA, decisions at 11:00 /
      12:00 / 14:00 Israel time, universe = median 10-day turnover >= ILS 2M; costs 0.2% and 0.3%.
  Caveat (stated before the run): current members over two years = survivorship bias; the beta-hedged column and the
  random baseline are taken from the same members, so the bias is shared, not removed.
Known at a decision: only hourly bars that ended before it. Entry = the open of the decision-time bar.
Features (no fitting by hand): the day so far (gap, open->now, range position, distance from VWAP, volume vs its
  10-day norm at the same time, hourly volatility), the last 12 hourly candles across days (close vs now, body, upper
  and lower wick, volume), slopes (angles) over 3 / 6 / 12 bars, previous day and 5-day return, market move today,
  rank of the stock's move that day, slot.
Variants (all run, all reported):
  A  label = the day's high after entry >= +1% (as the 5-minute test), book = hold to the close
  B  label = return to the close > the round-trip cost, book = hold to the close
  C  as B, book = hold to the NEXT day's close (one overnight)
  D  (added 30.12 02:55 IL, before running it, after A-C were seen) label = return to the close 5 sessions later > cost,
     book = hold 5 sessions; only the 10:30/11:00-type first slot. Same pass rule. Run with args "<mkt> D".
Model: sklearn HistGradientBoostingClassifier, fixed settings (max_iter 200, lr 0.05, depth 3, leaf 100), no tuning.
Walk-forward: first test day = the 121st day; refit every 20 trading days on all earlier days only.
Book: the 5 highest scores per decision, equal ILS 3,000 each. Chance: 200 draws of 5 random universe stocks per
decision, same exits. Also: market-neutral (minus beta x market move, beta from the 10 prior days of hourly returns).
Pass (for a forward paper watch only, not for money): average after the higher cost > 0 in BOTH halves of the test,
beta-hedged average > random's, share of random draws >= model below 5%."""
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from statistics import median, pstdev
from zoneinfo import ZoneInfo

try:
    import numpy as np
    import sklearn  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "numpy", "scikit-learn"])
    import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

MKT = sys.argv[1] if len(sys.argv) > 1 else "ny"
CFG = dict(
    ny=dict(tz="America/New_York", index="SPY", slots=["10:30", "11:30", "13:30"], start="09:30", end="16:00",
            div=1.0, min_turn=20e6, costs=(0.05, 0.15, 0.20),
            wiki="https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", suffix=""),
    ta=dict(tz="Asia/Jerusalem", index="^TA125.TA", slots=["11:00", "12:00", "14:00"], start="10:00", end="17:30",
            div=100.0, min_turn=2e6, costs=(0.2, 0.3), wiki="https://en.wikipedia.org/wiki/TA-125_Index", suffix=".TA"),
)[MKT]
TZ = ZoneInfo(CFG["tz"])
UA = {"User-Agent": "Mozilla/5.0 research"}


def members():
    html = urllib.request.urlopen(urllib.request.Request(CFG["wiki"], headers=UA), timeout=30).read().decode("utf8")
    if MKT == "ny":
        tab = html[html.index('id="constituents"'):]
        tab = tab[:tab.index("</table>")]
        out = []
        for row in tab.split("<tr")[1:]:
            m = re.search(r"<td[^>]*>(.*?)</td>", row, re.S)
            if m:
                t = re.sub(r"<[^>]+>", "", m.group(1)).strip()
                if re.fullmatch(r"[A-Z][A-Z.]{0,6}", t):
                    added = re.search(r"(\d{4})-\d{2}-\d{2}", re.sub(r"<[^>]+>", " ", row))
                    # 30.12 03:20 IL survivorship check (arg "pre2024"): keep only members added before 2024
                    if "pre2024" in sys.argv[2:] and not (added and int(added.group(1)) < 2024):
                        continue
                    out.append(t.replace(".", "-"))
    else:
        out = []
        for tab in re.findall(r'<table class="wikitable[^"]*"[^>]*>(.*?)</table>', html, re.S):
            for row in tab.split("<tr")[1:]:
                cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
                for c in cells:
                    if re.fullmatch(r"[A-Z][A-Z0-9]{0,6}", c):
                        out.append(c + ".TA")
                        break
    out = sorted(set(out))
    print("MEMBERS", MKT, len(out), flush=True)
    if len(out) < (400 if MKT == "ny" else 80):
        raise SystemExit("member list parse failed")
    return out


def fetch(sym):
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(sym)
           + "?interval=60m&range=730d&includePrePost=false")
    for k in range(3):
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40))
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


PIT = None
if "pit" in sys.argv[2:]:      # 30.12: point-in-time S&P 500 membership (private file, path in PIT_FILE; never committed here)
    PIT = {}
    for m_ in json.load(open(os.environ["PIT_FILE"])):
        PIT.setdefault(m_["symbol"].replace(".", "-"), []).append((m_["start"], m_["end"]))
    SYMS = sorted(PIT)
    print("MEMBERS pit", len(SYMS), flush=True)
else:
    SYMS = members()
bars = defaultdict(lambda: defaultdict(list))
with ThreadPoolExecutor(8) as ex:
    for s, rows_ in ex.map(fetch, SYMS + [CFG["index"]]):
        for t, o, h, l, c, v in rows_:
            dt = datetime.fromtimestamp(t, TZ)
            hm = dt.strftime("%H:%M")
            if hm < CFG["start"] or hm >= CFG["end"]:
                continue
            bars[s][dt.date()].append((hm, o, h, l, c, v))
for s in bars:
    for d in bars[s]:
        bars[s][d].sort()
_s0 = next(iter(bars))
print("SAMPLE_TIMES", _s0, [x[0] for x in bars[_s0][sorted(bars[_s0])[-2]]], flush=True)
idx = bars.pop(CFG["index"], {})
print("FETCHED", len(bars), "index days", len(idx), flush=True)
SLOTS = CFG["slots"]


def _m(hm):
    return int(hm[:2]) * 60 + int(hm[3:])


def seq_known(days, ds, i, T):
    """Hourly bars that ended by T today (start + 60 <= T), preceded by earlier days' bars (12-candle sequence)."""
    today = [x for x in days[ds[i]] if _m(x[0]) + 60 <= _m(T)]
    prev = [x for j in range(max(0, i - 3), i) for x in days[ds[j]]]
    return today, prev + today


def mkt_move(d, T):
    b = idx.get(d)
    if not b:
        return 0.0
    k = [x for x in b if _m(x[0]) + 60 <= _m(T)]
    return (k[-1][4] / b[0][1] - 1) if k else 0.0


rows = []
for s, days in bars.items():
    ds = sorted(days)
    for i in range(10, len(ds) - (5 if "D" in sys.argv[2:] else 1)):
        d = ds[i]
        if PIT is not None and not any(a <= str(d) and (z is None or str(d) < z) for a, z in PIT.get(s, [])):
            continue
        b = days[d]
        turn = [sum(x[4] * x[5] for x in days[ds[j]]) / CFG["div"] for j in range(i - 10, i)]
        if median(turn) < CFG["min_turn"]:
            continue
        prev_close = days[ds[i - 1]][-1][4]
        nxt_close = days[ds[i + 1]][-1][4]
        cal = sorted(idx)
        ci = cal.index(d) if d in idx else -1
        d5 = cal[ci + 5] if 0 <= ci < len(cal) - 5 else None
        d1 = cal[ci + 1] if 0 <= ci < len(cal) - 1 else None
        c5 = days[d5][-1][4] if d5 in days else None
        nxt_close = days[d1][-1][4] if d1 in days else None
        for si, T in enumerate(SLOTS):
            ent = next((x for x in b if _m(T) <= _m(x[0]) < _m(T) + 60), None)
            today, seq = seq_known(days, ds, i, T)
            if not today or len(seq) < 12:
                continue
            censored = ent is None
            e = ent[1] if ent else today[-1][4]
            after = [x for x in b if _m(x[0]) >= _m(ent[0])] if ent else today[-1:]
            o = b[0][1]
            lc = today[-1][4]
            hi, lo = max(x[2] for x in today), min(x[3] for x in today)
            cv = sum(x[5] for x in today)
            vw = sum((x[2] + x[3] + x[4]) / 3 * x[5] for x in today) / cv if cv else lc
            hv = [sum(x[5] for x in days[ds[j]] if _m(x[0]) + 60 <= _m(T)) for j in range(i - 10, i)]
            rets = [seq[k][4] / seq[k - 1][4] - 1 for k in range(max(1, len(seq) - 12), len(seq))]
            f = dict(gap=o / prev_close - 1, r_open=lc / o - 1, rng_pos=(lc - lo) / (hi - lo) if hi > lo else 0.5,
                     vwap_d=lc / vw - 1, vol_ratio=cv / (median(hv) or 1.0), hvol=pstdev(rets) if len(rets) > 2 else 0.0,
                     prev_ret=prev_close / days[ds[i - 2]][-1][4] - 1, prev5=prev_close / days[ds[i - 5]][-1][4] - 1,
                     m0=mkt_move(d, T), slot=si)
            last12 = seq[-12:]
            vmed = median(x[5] for x in last12) or 1.0
            for q, x in enumerate(last12):
                rg = (x[2] - x[3]) or 1e-9
                f[f"c{q}_ret"] = x[4] / lc - 1
                f[f"c{q}_body"] = (x[4] - x[1]) / lc
                f[f"c{q}_up"] = (x[2] - max(x[1], x[4])) / rg
                f[f"c{q}_lo"] = (min(x[1], x[4]) - x[3]) / rg
                f[f"c{q}_v"] = x[5] / vmed
            cl = [x[4] for x in seq]
            for w in (3, 6, 12):
                y = np.array(cl[-w:]) / cl[-1]
                f[f"slope{w}"] = float(np.polyfit(np.arange(len(y)), y, 1)[0])
            last = after[-1][4]
            rows.append(dict(d=d, s=s, T=T, f=f, hiA=int(max(x[2] for x in after) >= e * 1.01),
                             hold=None if censored else 100 * (last / e - 1),
                             hold2=None if censored or nxt_close is None else 100 * (nxt_close / e - 1),
                             hold5=None if censored or c5 is None else 100 * (c5 / e - 1)))
grp = defaultdict(list)
for r in rows:
    grp[(r["d"], r["T"])].append(r)
for g in grp.values():
    o = sorted(g, key=lambda r: r["f"]["r_open"])
    for k, r in enumerate(o):
        r["f"]["rank_open"] = k / max(1, len(o) - 1)
if not rows:
    raise SystemExit("no rows")
NAMES = sorted(rows[0]["f"])
DAYS = sorted({r["d"] for r in rows})
print("ROWS", len(rows), "DAYS", len(DAYS), "first", str(DAYS[0]), "last", str(DAYS[-1]), flush=True)


def beta(s, d):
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
    return float(np.cov(xs, ys)[0, 1] / np.var(xs)) if len(xs) > 20 and np.var(xs) > 0 else 1.0


def mkt_ret(d, T, nxt=False):
    b = idx.get(d)
    e = next((x for x in b if _m(T) <= _m(x[0]) < _m(T) + 60), None) if b else None
    if not e:
        return 0.0
    if nxt:
        ds = sorted(idx)
        i = ds.index(d)
        return 100 * (idx[ds[i + 1]][-1][4] / e[1] - 1) if i + 1 < len(ds) else 0.0
    return 100 * (b[-1][4] / e[1] - 1)


def mkt_ret5(d, T):
    b = idx.get(d)
    e = next((x for x in b if _m(T) <= _m(x[0]) < _m(T) + 60), None) if b else None
    ds = sorted(idx)
    i = ds.index(d) if d in idx else -1
    return 100 * (idx[ds[i + 5]][-1][4] / e[1] - 1) if e and 0 <= i < len(ds) - 5 else 0.0


X = lambda rs: np.nan_to_num(np.array([[r["f"][n] for n in NAMES] for r in rs]))
res = {}
VARS = ["D"] if "D" in sys.argv[2:] else ["A", "B", "C"]
for var in VARS:
    field = {"C": "hold2", "D": "hold5"}.get(var, "hold")
    lab = (lambda r: r["hiA"]) if var == "A" else (lambda r, c=CFG["costs"][0]: int(r[field] > c))
    picks, model, last_fit = {}, None, -99
    for k, d in enumerate(DAYS):
        if k < 120:
            continue
        if model is None or k - last_fit >= 20:
            lag = {"C": 1, "D": 5}.get(var, 0)
            tr = [r for r in rows if r["d"] < d and (lag == 0 or r["d"] < DAYS[k - lag]) and r[field] is not None]
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=100,
                                                   random_state=0).fit(X(tr), np.array([lab(r) for r in tr]))
            last_fit = k
        for T in SLOTS:
            g = grp.get((d, T), [])
            if len(g) < 10:
                continue
            p = model.predict_proba(X(g))[:, 1]
            picks[(d, T)] = [g[j] for j in np.argsort(-p)[:5]]
    def net(r, cost):
        return 0.0 if r[field] is None else r[field] - cost
    cens = sum(1 for v in picks.values() for r in v if r[field] is None)
    print("CENSORED", MKT, var, cens, "of", sum(len(v) for v in picks.values()), flush=True)
    if "ledger" in sys.argv[2:]:
        for kk in sorted(picks):
            for rk, r in enumerate(picks[kk], 1):
                print("LEDGER", MKT, var, str(kk[0]), kk[1], rk, r["s"], "cens" if r[field] is None else round(r[field], 3), flush=True)
    rng = random.Random(0)
    for T in ([SLOTS[0] if MKT == "ny" else SLOTS[1]] if var == "D" else SLOTS + ["all"]):
        sel = {kk: v for kk, v in picks.items() if T == "all" or kk[1] == T}
        if not sel:
            continue
        ks = sorted(sel)
        h = len(ks) // 2
        for cost in CFG["costs"]:
            per = lambda keys: float(np.mean([net(r, cost) for kk in keys for r in sel[kk]]))
            rnd = []
            for _ in range(200):
                rnd.append(float(np.mean([net(r, cost) for kk in ks for r in rng.sample(grp[kk], 5)])))
            m_all = per(ks)
            wk = defaultdict(float)
            eq = peak = dd = 0.0
            day_pnl = defaultdict(float)
            for kk in ks:
                for r in sel[kk]:
                    day_pnl[kk[0]] += 30 * net(r, cost)
                    wk[kk[0].isocalendar()[:2]] += 30 * net(r, cost)
            for dday in sorted(day_pnl):
                eq += day_pnl[dday]
                peak = max(peak, eq)
                dd = min(dd, eq - peak)
            out = dict(n=sum(len(sel[kk]) for kk in ks), per_trade=round(m_all, 3), first_half=round(per(ks[:h]), 3),
                       second_half=round(per(ks[h:]), 3), random=round(float(np.mean(rnd)), 3),
                       share_random_ge=round(float(np.mean(np.array(rnd) >= m_all)), 3), total_ils=round(sum(day_pnl.values())),
                       worst_week_ils=round(min(wk.values())), max_dd_ils=round(dd))
            if cost == CFG["costs"][0]:
                hm, hr = [], []
                for kk in ks:
                    mr = mkt_ret5(kk[0], kk[1]) if var == "D" else mkt_ret(kk[0], kk[1], var == "C")
                    hm += [net(r, cost) - (0 if r[field] is None else beta(r["s"], kk[0]) * mr) for r in sel[kk]]
                    hr += [net(r, cost) - (0 if r[field] is None else beta(r["s"], kk[0]) * mr) for r in rng.sample(grp[kk], 5)]
                out.update(hedged=round(float(np.mean(hm)), 3), random_hedged=round(float(np.mean(hr)), 3))
                by_year = defaultdict(list)
                for kk in ks:
                    by_year[kk[0].year] += [net(r, cost) for r in sel[kk]]
                out["by_year"] = {str(y): round(float(np.mean(v)), 3) for y, v in sorted(by_year.items())}
            if cost == CFG["costs"][0]:
                contrib = defaultdict(float)
                cnt = defaultdict(int)
                for kk in ks:
                    for r in sel[kk]:
                        contrib[r["s"]] += 30 * net(r, cost)
                        cnt[r["s"]] += 1
                top = sorted(contrib.items(), key=lambda x: -x[1])[:10]
                out["top10_ils"] = [(s_, round(v_), cnt[s_]) for s_, v_ in top]
                out["share_of_total_top10"] = round(sum(v_ for _, v_ in top) / (sum(contrib.values()) or 1), 2)
                out["distinct_symbols"] = len(contrib)
            res[f"{var}_{T}_cost{cost}"] = out
            print("RES", MKT, var, T, cost, json.dumps(out), flush=True)
print("TEST_FROM", str(DAYS[120]), "TO", str(DAYS[-1]), flush=True)
