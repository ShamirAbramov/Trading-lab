"""Historical Market Replay: the robot re-lives 2023-01 .. 2026-10 minute by minute on real 1-minute data.

Owner 14.12.2026: "Historical Market Replay ... הרובוט יוכל לצבור ניסיון מדומה מאלפי תרחישי מסחר היסטוריים".
- Data: Hugging Face syncster-data/historical-market-data (free, research/education, as-is; current index members only
  = survivorship bias, which flatters long trades). Earnings dates: SEC EDGAR 8-K Item 2.02 acceptance times.
- Every strategy of tradinglab/strategylab, evaluated at every replay moment on the point-in-time view only
  (tradinglab/replay/clock.py). Decision -> fill at the next minute's open + slippage -> trade managed minute by
  minute (strategy lab execution simulator), round-trip fees 0.15% on top of slippage.
- Look-ahead audit: replay signal minute vs the strategy lab's normal full-day run, per strategy.
- Experience: every decision with its features at decision time, scenario tags and outcome.
- Controlled learning test, fixed BEFORE the run: experience filter = take a decision only if its 50 most similar
  past decisions of the same strategy (outcomes known before that day, at least 30) averaged > 0 R after costs.
  DEVELOPMENT 2023-01..2025-06 and HOLD-OUT 2025-07..2026-10 reported separately; nothing is tuned on hold-out.
- Robot accounts (20,000, 0.5% risk, max 3 open, one per stock-day): A = all decisions, B = experience filter.
Output: lines "RP {json}" in the log; with REPLAY_PUBLISH=1 the robot journal (AI brain format) goes to out/publish/,
which the experiment workflow keeps as the run artifact (14 days)."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

for _a in sys.argv[1:]:                       # experiment.yml passes options as KEY=VALUE args
    if "=" in _a:
        os.environ[_a.split("=", 1)[0]] = _a.split("=", 1)[1]
if not os.environ.get("RP_NO_PIP"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "numpy"], check=True)
    if os.environ.get("REPLAY_FAISS", "1") == "1":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=False)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.replay import engine, experience, scenarios, sec_events  # noqa: E402
from tradinglab.strategylab import data as sdata  # noqa: E402
from tradinglab.strategylab import execution as ex  # noqa: E402
from tradinglab.strategylab import portfolio as pf  # noqa: E402
from tradinglab.strategylab import stats  # noqa: E402
from tradinglab.strategylab import strategies as st  # noqa: E402

BASE = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/"
START = pd.Timestamp("2022-09-01", tz="UTC")
END = pd.Timestamp("2026-10-24", tz="UTC")
FROM = np.datetime64("2023-01-01")
HOLD = np.datetime64("2025-07-01")
GROUPS = os.environ.get("REPLAY_GROUPS", "SP500,NAS100").split(",")
MAX_SYMS = int(os.environ.get("REPLAY_MAX_SYMS", "0") or 0)
BUDGET_MIN = float(os.environ.get("REPLAY_BUDGET_MIN", "95"))
WORKERS = int(os.environ.get("REPLAY_WORKERS", "4"))
SIDS = [s["id"] for s in st.SPECS]
T0 = time.time()
G = {}


def out(tag, obj):
    def conv(x):
        if isinstance(x, (np.floating,)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        return str(x)
    print("RP " + json.dumps({"tag": tag, "data": obj}, default=conv, ensure_ascii=False), flush=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def load(sym):
    raw = get(f"{BASE}data/stocks/1m/{sym[0] if sym[0].isalpha() else '0-9'}/{sym}.parquet")
    df = pd.read_parquet(io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df[(df["ts"] >= START) & (df["ts"] < END)]
    if len(df) < 5000:
        return None
    return sdata.from_dataframe(sym, df)


def universe():
    import csv
    rows = []
    for gname in GROUPS:
        r = list(csv.reader(io.StringIO(get(f"{BASE}groups/{gname.strip()}.csv").decode())))
        h = [c.lower() for c in r[0]]
        col = h.index("symbol") if "symbol" in h else 0
        rows += [x[col].strip().upper() for x in r[1:] if x and x[col].strip()]
    syms = sorted(set(rows) - {"SPY", "QQQ"})
    return syms[:MAX_SYMS] if MAX_SYMS else syms


def init(spy, qqq, earn, utc_clock):
    G.update(SPY=spy, QQQ=qqq, EARN=earn, UTC=utc_clock)


def worker(sym):
    t0 = time.time()
    try:
        sd = load(sym)
    except Exception as e:  # noqa: BLE001
        return dict(sym=sym, err=str(e)[:80])
    if sd is None:
        return dict(sym=sym, err="no data")
    pre = mins = None
    acc = G["EARN"].get(sym)
    if acc is not None:
        pre, mins = sec_events.flags([sec_events.parse_accept(a, G["UTC"]) for a in acc], sd.dates)
    res = engine.replay_stock(sd, G["SPY"], G["QQQ"], SIDS, earn_pre=pre, earn_min=mins, from_date=FROM)
    res["has_earn"] = acc is not None
    res["t_load_s"] = round(time.time() - t0 - res.get("t_total_s", 0), 1)
    return res


def earnings(syms):
    """Acceptance times of 8-K Item 2.02 per symbol, or {} if EDGAR cannot be reached (reported, not hidden)."""
    t0 = time.time()
    try:
        tmap = sec_events.ticker_map()
    except Exception as e:  # noqa: BLE001
        out("earnings", dict(ok=False, error=str(e)[:160]))
        return {}, False
    res, miss, err = {}, [], 0
    for s in syms:
        cik = tmap.get(s) or tmap.get(s.replace(".", "-"))
        if not cik:
            miss.append(s)
            continue
        try:
            res[s] = sec_events.releases(cik)
        except Exception:  # noqa: BLE001
            err += 1
        if time.time() - t0 > 900:
            break
    probe = [a for s in ("AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META") for a in res.get(s, [])]
    utc = sec_events.detect_clock(probe)
    out("earnings", dict(ok=True, companies=len(res), no_cik=len(miss), errors=err, releases=sum(map(len, res.values())),
                         clock_is_utc=utc, probe_hours=sorted(int(a[11:13]) for a in probe)[:40],
                         seconds=round(time.time() - t0)))
    return res, utc


def spy_context(spy):
    dC = spy.C[:, -1]
    pc = np.concatenate([[np.nan], dC[:-1]])
    day_ret = dC / pc - 1
    sma = pd.Series(dC).rolling(50, min_periods=40).mean().shift(1).to_numpy()
    above = np.where(np.isfinite(sma), np.sign(pc - sma), 0)
    chg = np.zeros(len(dC), bool)
    for i in range(4, len(dC)):
        w = above[i - 3:i + 1]
        chg[i] = (w[0] != 0) and (w != w[0]).any()
    di = spy.dates.astype("int64")
    return dict(crash={int(d): bool(r <= -0.03) for d, r in zip(di, day_ret)},
                trend_change={int(d): bool(c) for d, c in zip(di, chg)},
                day_ret={int(d): float(r) for d, r in zip(di, day_ret)})


def taken_mask(day, sym, fill, xm, ok, max_open=3):
    """Which decisions a robot account takes (same rules as strategylab.portfolio: in fill order per day, max 3 open,
    one per stock-day)."""
    order = np.lexsort((fill, day))
    take = np.zeros(len(day), bool)
    cur_day, open_, seen = None, [], set()
    for i in order:
        if not ok[i]:
            continue
        if day[i] != cur_day:
            cur_day, open_, seen = day[i], [], set()
        open_ = [x for x in open_ if x > fill[i]]
        if sym[i] in seen or len(open_) >= max_open:
            continue
        seen.add(sym[i])
        open_.append(xm[i])
        take[i] = True
    return take


def summ(df, mask, col="R"):
    x = df[mask & np.isfinite(df[col])]
    s = stats.summary(x[col].to_numpy(), x["day"].to_numpy(), iters=800)
    return s


def account(df, mask, exit_="fixed2r"):
    x = df[mask & np.isfinite(df["ret_" + exit_])]
    if not len(x):
        return dict(trades=0)
    a = pf.run(x["day"].to_numpy(), x["sym"].to_numpy(), x["fill"].to_numpy(), x["xm_" + exit_].to_numpy(),
               x["ret_" + exit_].to_numpy(), x["risk_" + exit_].to_numpy())
    return {k: v for k, v in a.items() if not k.startswith("_")}


def lgbm_test(df, X, y, case, K):
    """PRE-REGISTERED (14.12.2026, before the run): LightGBM regression of R (clipped to [-3, 3]) on the decision
    features + strategy + side. Walk-forward by calendar quarter with an expanding window: a quarter is predicted by a
    model trained only on decisions whose outcome was known before that quarter began (first test quarter 2024-Q3).
    Take a decision if predicted R > 0. Parameters fixed: 300 trees, learning rate 0.05, 31 leaves, min 200 rows per
    leaf, 80% row / feature sampling, seed 7. Reported for development quarters (2024-07..2025-06) and the hold-out
    (2025-07..2026-10), against 'take all' and the experience filter on the SAME decisions."""
    t0 = time.time()
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "scikit-learn"], check=True)
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score
    except Exception as e:  # noqa: BLE001
        out("lgbm", dict(available=False, error=str(e)[:160]))
        return
    day64 = df["day"].to_numpy().astype("datetime64[D]")
    qtr = pd.PeriodIndex(pd.to_datetime(day64), freq="Q")
    Xf = np.column_stack([X, df["sid"].to_numpy().astype(np.float32), df["side"].to_numpy().astype(np.float32)])
    yc = np.clip(y, -3, 3)
    pred = np.full(len(df), np.nan)
    params = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, seed=7, verbose=-1)
    qs = sorted(set(qtr[case & (day64 >= np.datetime64("2024-07-01"))]))
    imp = np.zeros(Xf.shape[1])
    for q in qs:
        start = q.start_time.to_datetime64().astype("datetime64[D]")
        tr = case & (day64 < start)
        te = case & (qtr == q)
        if tr.sum() < 5000 or not te.any():
            continue
        ds = lgb.Dataset(Xf[tr], yc[tr], categorical_feature=[Xf.shape[1] - 2])
        m = lgb.train(params, ds, num_boost_round=300)
        pred[te] = m.predict(Xf[te])
        imp += m.feature_importance("gain")
    L = case & np.isfinite(pred) & (pred > 0)
    res = {}
    for p_, lo, hi in (("dev", "2024-07-01", "2025-07-01"), ("hold", "2025-07-01", "2027-01-01")):
        pm = case & np.isfinite(pred) & (day64 >= np.datetime64(lo)) & (day64 < np.datetime64(hi))
        a, b, c = summ(df, pm), summ(df, pm & L), summ(df, pm & K)
        try:
            auc = float(roc_auc_score((y[pm] > 0).astype(int), pred[pm]))
        except Exception:  # noqa: BLE001
            auc = None
        res[p_] = dict(decisions=a.get("n"), all=dict(exp_r=a.get("exp_r"), ci=[a.get("ci_lo"), a.get("ci_hi")]),
                       lgbm_taken=dict(n=b.get("n"), exp_r=b.get("exp_r"), ci=[b.get("ci_lo"), b.get("ci_hi")], win=b.get("win")),
                       knn_taken=dict(n=c.get("n"), exp_r=c.get("exp_r"), ci=[c.get("ci_lo"), c.get("ci_hi")]),
                       auc_win=round(auc, 4) if auc else None, account_lgbm=account(df, pm & L), account_all=account(df, pm))
    names = [n for n, _ in experience.SCALE] + ["strategy", "side"]
    top = sorted(zip(names, imp), key=lambda z: -z[1])[:8]
    out("lgbm", dict(rule="walk-forward by quarter, take if predicted R > 0", quarters=len(qs), seconds=round(time.time() - t0),
                     top_features=[n for n, _ in top], **res))


def main():
    syms = universe()
    spy, qqq = load("SPY"), load("QQQ")
    out("start", dict(universe=len(syms), groups=GROUPS, strategies=SIDS, spy_days=spy.n, workers=WORKERS,
                      period=["2023-01-01", "2026-10-23"], hold_from=str(HOLD)))
    earn, utc = earnings(syms + ["AAPL", "MSFT", "NVDA"]) if os.environ.get("REPLAY_EARN", "1") == "1" else ({}, False)
    ctx = spy_context(spy)
    parts, audit, missed, errs, times = [], {}, [], [], []
    with ProcessPoolExecutor(WORKERS, initializer=init, initargs=(spy, qqq, earn, utc)) as pool:
        futs = {pool.submit(worker, s): s for s in syms}
        done = 0
        for fu in as_completed(futs):
            done += 1
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                errs.append((futs[fu], str(e)[:100]))
                continue
            if r.get("err"):
                errs.append((r["sym"], r["err"]))
                continue
            for s, a in (r.get("audit") or {}).items():
                t = audit.setdefault(s, dict(both=0, moved=0, full_only=0, replay_only=0))
                for k in t:
                    t[k] += a[k]
            if r.get("tripwire"):
                errs.append((r["sym"], f"tripwire {r['tripwire']}"))
            if "dec" in r:
                parts.append(pd.DataFrame(r["dec"]))
            missed += [(r["sym"],) + m for m in r.get("missed", [])]
            times.append((r.get("t_total_s", 0), r.get("t_load_s", 0), r.get("elig_days", 0)))
            if done % 50 == 0:
                out("progress", dict(done=done, of=len(syms), minutes=round((time.time() - T0) / 60, 1)))
            if (time.time() - T0) / 60 > BUDGET_MIN:
                out("budget", dict(stopped_after=done, minutes=round((time.time() - T0) / 60, 1)))
                for f2 in futs:
                    f2.cancel()
                break
    tt = np.array(times) if times else np.zeros((1, 3))
    out("run", dict(stocks=len(times), errors=len(errs), err_sample=errs[:10],
                    stock_days=int(tt[:, 2].sum()), replay_s_per_stock=round(float(tt[:, 0].mean()), 1),
                    load_s_per_stock=round(float(tt[:, 1].mean()), 1),
                    moments_per_day=len(__import__("tradinglab.replay.clock", fromlist=["x"]).moments())))
    out("audit", audit)
    if not parts:
        return
    df = pd.concat(parts, ignore_index=True)
    del parts
    df["strategy"] = np.array(SIDS)[df["sid"].to_numpy()]
    for xn in engine.EXITS:
        df["R_" + xn] = ex.r_multiple(df["ret_" + xn].to_numpy(), df["risk_" + xn].to_numpy())
    df["R"] = df["R_fixed2r"]
    day64 = df["day"].to_numpy().astype("datetime64[D]")
    df["period"] = np.where(day64 >= HOLD, "hold", "dev")
    F = {k: df["f_" + k].to_numpy() for k in engine.FEAT_NAMES}
    tc = np.array([ctx["trend_change"].get(int(d), False) for d in df["day"]])
    for k, v in scenarios.ctx_tags(F, tc).items():
        df[k] = v.astype(np.int8)
    df["post_crash_day"] = np.array([ctx["crash"].get(int(d), False) for d in df["day"]], dtype=np.int8)
    valid = np.isfinite(df["R"].to_numpy())
    out("experience", dict(decisions=len(df), with_outcome=int(valid.sum()),
                           stocks=int(df["sym"].nunique()), days=int(df["day"].nunique()),
                           by_strategy={s: int(n) for s, n in df[valid].groupby("strategy").size().items()},
                           earnings_decisions=int(df["ctx_earnings"].sum())))
    # ---- per strategy, per period (both exits)
    rows = []
    for s in SIDS:
        for p_ in ("dev", "hold"):
            m = (df["strategy"] == s) & (df["period"] == p_)
            for xn in engine.EXITS:
                sm = summ(df, m.to_numpy(), "R_" + xn)
                if sm.get("n", 0) >= 20:
                    rows.append(dict(strategy=s, period=p_, exit=xn, n=sm["n"], exp_r=sm["exp_r"], ci=[sm["ci_lo"], sm["ci_hi"]],
                                     win=sm["win"]))
    out("strategies", rows)
    # ---- scenarios (the owner's list), all strategies pooled, both periods
    tags = [c for c in df.columns if c.startswith("ctx_") or c.startswith("post_")]
    sc = []
    base = summ(df, valid)
    sc.append(dict(tag="all", he="כל ההחלטות", n=base["n"], exp_r=base["exp_r"], ci=[base["ci_lo"], base["ci_hi"]], win=base["win"]))
    for c in tags:
        m = (df[c].to_numpy() == 1) & valid
        if m.sum() < 30:
            sc.append(dict(tag=c, n=int(m.sum())))
            continue
        s1 = summ(df, m)
        s2 = summ(df, m, "R_step")
        sc.append(dict(tag=c, he={**scenarios.CTX_HE, **scenarios.POST_HE}.get(c, c), n=s1["n"], days=s1["days"],
                       exp_r=s1["exp_r"], ci=[s1["ci_lo"], s1["ci_hi"]], win=s1["win"], exp_r_step=s2.get("exp_r")))
    out("scenarios", sc)
    # ---- missed opportunities
    if missed:
        mm = pd.DataFrame(missed, columns=["sym", "day", "gain", "half_min", "first_min", "first_sid"])
        caught = (mm.first_min >= 0) & (mm.first_min < mm.half_min)
        out("missed", dict(big_moves=len(mm), seen_before_half=int(caught.sum()), share=round(float(caught.mean()), 3),
                           median_gain=round(float(mm.gain.median()), 3), median_half_min=int(mm.half_min.median()),
                           first_strategy=mm[caught].first_sid.value_counts().head(8).to_dict()))
    # ---- losing streaks (account A order): tag trades taken after >= 3 consecutive losses
    okA = valid & (df["fill"].to_numpy() > 0)
    takeA = taken_mask(df["day"].to_numpy(), df["sym"].to_numpy(), df["fill"].to_numpy(), df["xm_fixed2r"].to_numpy(), okA)
    iA = np.where(takeA)[0]
    iA = iA[np.lexsort((df["fill"].to_numpy()[iA], df["day"].to_numpy()[iA]))]
    streak, ls = 0, np.zeros(len(df), np.int8)
    for i in iA:
        ls[i] = 1 if streak >= 3 else 0
        streak = streak + 1 if df["R"].iat[i] <= 0 else 0
    m = (ls == 1)
    if m.sum() >= 30:
        s1 = summ(df, m)
        out("losing_streak", dict(n=s1["n"], exp_r=s1["exp_r"], ci=[s1["ci_lo"], s1["ci_hi"]],
                                  after_streak_vs_all=round(s1["exp_r"] - summ(df, takeA)["exp_r"], 4)))
    # ---- controlled learning test: experience filter (fixed before the run)
    X = experience.vectors(F)
    y = df["R"].to_numpy()
    grp = df["sid"].to_numpy()
    case = okA
    t1 = time.time()
    try:
        import faiss  # noqa: F401
        backend = "faiss"
    except Exception:  # noqa: BLE001
        backend = "numpy"
    keep, nbm, nbn = experience.experience_filter(X[case], y[case], df["day"].to_numpy()[case], grp[case], k=50, min_n=30,
                                                  thr=0.0, backend=backend)
    t_np = time.time() - t1
    K = np.zeros(len(df), bool)
    K[np.where(case)[0][keep]] = True
    res = {}
    for p_ in ("dev", "hold"):
        pm = (df["period"].to_numpy() == p_) & case
        enough = pm.copy()
        enough[np.where(case)[0][nbn < 30]] = False
        a_all, a_keep, a_skip = summ(df, enough), summ(df, enough & K), summ(df, enough & ~K)
        res[p_] = dict(decisions=int(pm.sum()), with_30_neighbours=a_all.get("n", 0),
                       all=dict(n=a_all.get("n"), exp_r=a_all.get("exp_r"), ci=[a_all.get("ci_lo"), a_all.get("ci_hi")]),
                       taken=dict(n=a_keep.get("n"), exp_r=a_keep.get("exp_r"), ci=[a_keep.get("ci_lo"), a_keep.get("ci_hi")], win=a_keep.get("win")),
                       skipped=dict(n=a_skip.get("n"), exp_r=a_skip.get("exp_r"), ci=[a_skip.get("ci_lo"), a_skip.get("ci_hi")]),
                       account_A=account(df, pm), account_B=account(df, pm & K))
    out("experience_filter", dict(rule="k=50 same strategy, >=30 neighbours known before the day, mean R > 0",
                                  backend=backend, seconds=round(t_np, 1), **res))
    if os.environ.get("REPLAY_LGBM") == "1":
        lgbm_test(df, X, y, case, K)
    # FAISS: same answers, timing (only if it installed)
    try:
        import faiss  # noqa: F401
        sub = case & (df["period"].to_numpy() == "dev")
        idx = np.where(sub)[0][:60000]
        t1 = time.time()
        k1, m1_, _ = experience.experience_filter(X[idx], y[idx], df["day"].to_numpy()[idx], grp[idx], backend="numpy")
        tn = time.time() - t1
        t1 = time.time()
        k2, m2_, _ = experience.experience_filter(X[idx], y[idx], df["day"].to_numpy()[idx], grp[idx], backend="faiss")
        tf = time.time() - t1
        same = float(np.mean(np.isclose(np.nan_to_num(m1_), np.nan_to_num(m2_), atol=1e-6)))
        out("faiss", dict(cases=len(idx), numpy_s=round(tn, 1), faiss_s=round(tf, 1), same_answer_share=round(same, 4)))
    except Exception as e:  # noqa: BLE001
        out("faiss", dict(available=False, error=str(e)[:120]))
    # ---- publish: robot B journal (brain format) + compact experience summary
    if os.environ.get("REPLAY_PUBLISH") == "1":
        takeB = taken_mask(df["day"].to_numpy(), df["sym"].to_numpy(), df["fill"].to_numpy(), df["xm_fixed2r"].to_numpy(), case & K)
        os.makedirs("out/publish/journal", exist_ok=True)
        idx = np.where(takeA | takeB)[0]
        rows = []
        tagcols = [c for c in df.columns if c.startswith("ctx_") or c.startswith("post_")]
        for i in idx:
            r = df.iloc[i]
            rows.append(dict(sym=r.sym, day=int(r.day), sid=r.strategy, side=int(r.side), t=int(r.t), xm=int(r.xm_fixed2r),
                             ret=float(r.ret_fixed2r), R=float(r.R), why=r.why_fixed2r, taken=bool(takeB[i]),
                             features={k: float(r["f_" + k]) for k in engine.FEAT_NAMES},
                             tags=[c for c in tagcols if r[c] == 1] + (["robot_A"] if takeA[i] else []),
                             reason_he="מסנן ניסיון: ממוצע 50 מקרים דומים קודמים %.2fR" % nbm[np.searchsorted(np.where(case)[0], i)]
                             if case[i] else ""))
        by_m = {}
        for rec in experience.journal_records(rows):
            by_m.setdefault(rec["t_event"][:7], []).append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
        for mth, lines in by_m.items():
            with open(f"out/publish/journal/replay-{mth}.jsonl", "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        with open("out/publish/README.md", "w", encoding="utf-8") as fh:
            fh.write("Historical Market Replay output (research only, simulated). Journal records in the AI brain's\n"
                     "format (tradinglab/brain/memory.py): trades of robot accounts A (all decisions) and B (experience\n"
                     f"filter), with outcomes known at the exit minute. Run at {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.\n")
        out("published", dict(records=sum(len(v) for v in by_m.values()), months=len(by_m)))
    out("done", dict(minutes=round((time.time() - T0) / 60, 1)))


if __name__ == "__main__":
    main()
