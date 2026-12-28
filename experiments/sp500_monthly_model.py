"""Monthly S&P 500 stock ranker trained on Dot's point-in-time REAL data only (owner 28.12 "תעזור בהגדלת המאגר החסר
ותתחיל לאמן את המערכת" + "האימון צריך להתבצע על נתונים אמיתיים בלבד"). Pre-registered, fixed before any result:
  universe  members on the signal day (Dot's strict crosswalk) with a valid, executable real bar, prior raw close > $5
  signal    first session d of each month, features from closes up to d only
  features  returns over 21/63/126 sessions, momentum 252->21, 63-session volatility, 252-session beta to SPY,
            distance from the 252-session high, log 20-session dollar turnover; each ranked across the day's members
  label     the stock's return from the close of d+1 to the close of the next signal day + 1 (both closes real,
            both bars valid; otherwise the row is left out of training, never filled)
  model     ridge regression, fixed penalty 10, on the cross-sectional rank of the label; refit every January on all
            earlier months whose label had fully matured; each year is scored once, out of sample
  book      the 20 highest predictions, equal weight, bought at the close of d+1, cost 0.10% a side on turnover
  compare   SPY, equal-weight members, LOWVOL20, MOM20 with the same timing and costs; plus 50 runs of the same model
            trained on labels shuffled within each month (chance)
A held name with no real price on a day earns 0 that day (counted and reported), it is never given a made-up price.
Aggregates only are printed; raw data stays private."""
import json
import os
import numpy as np, pandas as pd

D = os.environ.get("SP500_DIR", "/tmp/sp/x")
START = os.environ.get("SP_START", "2015-01-01")
p = pd.read_parquet(os.path.join(D, "daily_ohlc.parquet"),
                    columns=["symbol", "date", "adj_close", "raw_close", "raw_volume", "valid_ohlcv", "executable_candidate"])
p["symbol"] = p.symbol.astype(str)
p = p[p.date >= START]
px = p.pivot(index="date", columns="symbol", values="adj_close").sort_index()
raw = p.pivot(index="date", columns="symbol", values="raw_close").reindex_like(px)
okp = p.assign(ok=p.valid_ohlcv & p.executable_candidate).pivot(index="date", columns="symbol", values="ok").reindex_like(px)
okp = okp.fillna(False).astype(bool)
dvp = p.assign(dv=(p.raw_close * p.raw_volume).where(p.valid_ohlcv)).pivot(index="date", columns="symbol", values="dv").reindex_like(px)
cw = pd.read_parquet(os.path.join(D, "member_day_crosswalk.parquet"), columns=["source_symbol", "date", "strict_research_candidate"])
cw = cw[cw.strict_research_candidate]
cw["source_symbol"] = cw.source_symbol.astype(str)
cw["date"] = cw.date.astype("datetime64[us]")
mem = pd.crosstab(cw.date, cw.source_symbol).astype(bool).reindex(index=px.index, columns=px.columns, fill_value=False)
ret_raw = px.pct_change(fill_method=None)
spy = px["SPY"]
elig = mem & okp & (raw.shift(1) > 5)

idx = px.index
first_year = int(START[:4]) + 1
dates = idx[idx >= f"{first_year}-01-01"]
mfirst = list(pd.Series(dates, index=dates).groupby(dates.to_period("M")).first().values)
pos = {d: i for i, d in enumerate(idx)}

r = ret_raw
F = {
    "r21": px / px.shift(21) - 1, "r63": px / px.shift(63) - 1, "r126": px / px.shift(126) - 1,
    "mom": px.shift(21) / px.shift(252) - 1, "vol63": r.rolling(63, min_periods=50).std(),
    "dd252": px / px.rolling(252, min_periods=200).max() - 1,
    "adv": np.log(dvp.shift(1).rolling(20, min_periods=15).mean()),
}
cov = r.rolling(252, min_periods=200).cov(r["SPY"])
F["beta"] = cov.div(r["SPY"].rolling(252, min_periods=200).var(), axis=0)
NAMES = list(F)

rows = []
for k, d in enumerate(mfirst[:-1]):
    i = pos[d]
    if i + 1 >= len(idx):
        break
    nxt = mfirst[k + 1]
    j = pos[nxt]
    if j + 1 >= len(idx):
        lab_ok = False
    m = elig.loc[d]
    syms = m[m].index
    X = pd.DataFrame({n: F[n].loc[d, syms] for n in NAMES}).dropna()
    if len(X) < 50:
        continue
    Xr = X.rank(pct=True) - 0.5
    e0, e1 = idx[i + 1], (idx[j + 1] if j + 1 < len(idx) else None)
    if e1 is not None:
        a, b = px.loc[e0, Xr.index], px.loc[e1, Xr.index]
        valid = okp.loc[e0, Xr.index] & okp.loc[e1, Xr.index] & a.notna() & b.notna()
        lab = (b / a - 1).where(valid)
    else:
        lab = pd.Series(np.nan, index=Xr.index)
    rows.append((d, e0, e1, Xr, lab))
print("MONTHS", len(rows), "first", str(rows[0][0])[:10], "last", str(rows[-1][0])[:10], flush=True)


def ridge(X, y, lam=10.0):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def predictions(shuffle_seed=None):
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    preds, coef_log = {}, {}
    years = sorted({pd.Timestamp(d).year for d, *_ in rows})
    for y in years[2:]:                                     # at least two years of matured labels to learn from
        cut = pd.Timestamp(f"{y}-01-01")
        Xs, ys = [], []
        for d, e0, e1, Xr, lab in rows:
            if e1 is None or pd.Timestamp(e1) >= cut:
                continue                                    # label not matured before the refit
            ok = lab.notna()
            if ok.sum() < 50:
                continue
            yy = lab[ok].rank(pct=True).values - 0.5
            if rng is not None:
                yy = rng.permutation(yy)
            Xs.append(Xr[ok].values); ys.append(yy)
        if not Xs:
            continue
        w = ridge(np.vstack(Xs), np.concatenate(ys))
        coef_log[y] = dict(zip(NAMES, np.round(w, 4).tolist()))
        for d, e0, e1, Xr, lab in rows:
            if pd.Timestamp(d).year == y:
                preds[d] = pd.Series(Xr.values @ w, index=Xr.index)
    return preds, coef_log


def book(picks_by_d, cost=0.001):
    """picks_by_d: {signal day: list of symbols}. Bought at the close of d+1, held to the close of the next one."""
    held = pd.DataFrame(0.0, index=dates, columns=px.columns)
    sig = sorted(picks_by_d)
    for k, d in enumerate(sig):
        e0 = idx[pos[d] + 1]
        end = idx[pos[sig[k + 1]] + 1] if k + 1 < len(sig) else idx[-1]
        if picks_by_d[d]:
            sl = (held.index > e0) & (held.index <= end)
            held.loc[sl, picks_by_d[d]] = 1.0 / len(picks_by_d[d])
    rr = ret_raw.loc[dates]
    missing = int(((held > 0) & rr.isna()).sum().sum())
    gross = (held * rr.fillna(0.0)).sum(axis=1)
    turn = held.diff().abs().sum(axis=1).fillna(held.abs().sum(axis=1))
    return gross - cost * turn, missing


def stats(daily, lo, hi):
    s = daily[(daily.index >= lo) & (daily.index < hi)]
    if not len(s):
        return {}
    mo = (1 + s).groupby(s.index.to_period("M")).prod() - 1
    eq = (1 + s).cumprod()
    return dict(month_avg=round(100 * mo.mean(), 2), worst_month=round(100 * mo.min(), 1),
                dd=round(100 * (eq / eq.cummax() - 1).min(), 1), cagr=round(100 * (eq.iloc[-1] ** (252 / len(s)) - 1), 1))


def top(preds, k=20):
    return {d: list(s.nlargest(k).index) for d, s in preds.items()}


def top_lowvol(preds, k=20, pool=100):
    """Pre-registered 28.12 variant: the ranker only inside the day's 100 lowest-volatility members."""
    out = {}
    for d, s in preds.items():
        v = F["vol63"].loc[d, s.index].dropna()
        out[d] = list(s[v.nsmallest(pool).index].nlargest(k).index)
    return out


preds, coefs = predictions()
test_from = min(preds)
base = {}
for d, e0, e1, Xr, lab in rows:
    if d < test_from:
        continue
    syms = list(Xr.index)
    base.setdefault("EW", {})[d] = syms
    v = F["vol63"].loc[d, syms].dropna()
    base.setdefault("LOWVOL20", {})[d] = list(v.nsmallest(20).index)
    mm = F["mom"].loc[d, syms].dropna()
    base.setdefault("MOM20", {})[d] = list(mm.nlargest(20).index)
    base.setdefault("SPY", {})[d] = ["SPY"]
res = {}
model_daily, miss = book(top(preds))
periods = {"all": (str(test_from)[:10], "2100"), "test_2022_26": ("2022-01-01", "2100"),
           "pre_2022": (str(test_from)[:10], "2022-01-01")}
res["MODEL20"] = {k: stats(model_daily, *v) for k, v in periods.items()}
res["MODEL20"]["missing_price_days"] = miss
lv_daily, _ = book(top_lowvol(preds))
res["MODEL_IN_LOWVOL100"] = {k: stats(lv_daily, *v) for k, v in periods.items()}
res["MODEL20_cost0.25"] = {k: stats(book(top(preds), 0.0025)[0], *v) for k, v in periods.items()}
for name, pk in base.items():
    res[name] = {k: stats(book(pk, 0.0 if name == "SPY" else 0.001)[0], *v) for k, v in periods.items()}
years = sorted({d.year for d in model_daily.index if d >= test_from})
res["by_year"] = {y: {n: stats(book(pk, 0.0 if n == "SPY" else 0.001)[0] if n != "MODEL20" else model_daily,
                               f"{y}-01-01", f"{y + 1}-01-01")["month_avg"]
                      for n, pk in list(base.items()) + [("MODEL20", None)]} for y in years}
print("RESULT", json.dumps(res), flush=True)
print("COEF", json.dumps(coefs), flush=True)
sh = []
sh_lv = []
for s in range(int(os.environ.get("SHUFFLES", "50"))):
    pr, _ = predictions(shuffle_seed=s)
    sh.append(stats(book(top(pr))[0], "2022-01-01", "2100")["month_avg"])
    st = stats(book(top_lowvol(pr))[0], "2022-01-01", "2100")
    sh_lv.append((st["month_avg"], st["worst_month"], st["dd"]))
sh = np.array(sh) if sh else np.array([np.nan])
real = res["MODEL20"]["test_2022_26"]["month_avg"]
print("SHUFFLE", json.dumps(dict(n=len(sh), mean=round(float(sh.mean()), 2), p95=round(float(np.nanpercentile(sh, 95)), 2) if len(sh) > 1 else None,
                                 real=real, share_ge_real=round(float((sh >= real).mean()), 3))), flush=True)
if sh_lv:
    a = np.array(sh_lv)
    rl = res["MODEL_IN_LOWVOL100"]["test_2022_26"]
    print("SHUFFLE_LV", json.dumps(dict(n=len(a), month_avg_mean=round(float(a[:, 0].mean()), 2),
                                        worst_mean=round(float(a[:, 1].mean()), 1), dd_mean=round(float(a[:, 2].mean()), 1),
                                        real=rl, share_month_ge_real=round(float((a[:, 0] >= rl["month_avg"]).mean()), 3),
                                        share_worst_ge_real=round(float((a[:, 1] >= rl["worst_month"]).mean()), 3))), flush=True)
