"""Learn from the losses (owner 22.12: "תלמד מההפסדים של כל היסטורית המאגר שלנו").

PRE-REGISTERED 2026-12-22 ~13:25 UTC, before any result.
Method studied: the closest path so far, the crypto resting-limit catcher T1 (strict fills: the low must go 0.3% through
the limit, the fill bar can stop it), variant x3% tp4% sl8% h6 (the variant train 2017-2022 chose), Binance 5-minute
bars of the top 50 coins incl. dead ones, 2017-2026. Every trade gets features known BEFORE its fill:
  hour (UTC), weekday, prev_bar (coin's last closed bar return), ret_1h, ret_24h, vol_24h (std of 5-min returns),
  vol_ratio (last bar volume / median of the previous 24h), btc_prev (BTC's last closed bar return), btc_24h.
Descriptive: losers vs winners, medians per feature, train and hold-out separately (what losing trades share).
Filter test: for each feature, a one-sided cut at a train quintile (keep >= 40% of train trades) chosen ONLY on
train 2017-2022 by average net per trade; the single best filter, and the best two-feature AND of the top 3 single
filters, are then judged on 2023-01..2026-11: average net per trade, average month (3 slots, a third each, as T1),
worst month, vs the unfiltered method, and vs random filters that keep the same share of trades (200 draws:
percentile). A filter "holds up" only if it beats the unfiltered hold-out average month AND sits above the 95th
percentile of random filters. Otherwise: it was fitting the past.
Usage: loss_autopsy.py --crypto-run RUN
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monthly_paths as MP  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = MP.D
X, TP, SL, HOLD, PEN, FEE = 0.03, 0.04, 0.08, 72, 0.003, 0.001
FEATS = ["hour", "weekday", "prev_bar", "ret_1h", "ret_24h", "vol_24h", "vol_ratio", "btc_prev", "btc_24h"]


def trades(cr):
    m5 = pd.read_parquet(os.path.join(cr, "crypto_5m.parquet"), columns=["symbol", "t", "open", "high", "low", "close", "volume"])
    m5 = m5.sort_values(["symbol", "t"])
    btc = m5[m5["symbol"] == "BTCUSDT"].set_index("t")["close"]
    btc.index = pd.to_datetime(btc.index)
    if btc.index.tz is not None:
        btc.index = btc.index.tz_localize(None)
    btc_prev = btc.pct_change()
    btc_24h = btc.pct_change(288)
    out = []
    for sym, g in m5.groupby("symbol", sort=False):
        o, h, l, c, v = (g[k].values.astype(float) for k in ("open", "high", "low", "close", "volume"))
        t = g["t"].values
        n, busy = len(c), -1
        r5 = np.r_[np.nan, c[1:] / c[:-1] - 1]
        vol24 = pd.Series(r5).rolling(288, min_periods=200).std().values
        vmed = pd.Series(v).rolling(288, min_periods=200).median().values
        cand = np.nonzero(l[1:] <= c[:-1] * (1 - X) * (1 - PEN))[0] + 1
        for k in cand:
            if k <= busy or k >= n - 1 or k < 290:
                continue
            e = min(c[k - 1] * (1 - X), o[k])
            r, j, last = None, k + 1, min(n - 1, k + HOLD)
            if l[k] <= e * (1 - SL):
                r, j = -SL - 0.001, k
            while r is None and j <= last:
                if l[j] <= e * (1 - SL):
                    r = min(e * (1 - SL), o[j]) / e - 1
                    break
                if h[j] >= e * (1 + TP):
                    r = TP
                    break
                j += 1
            if r is None:
                r, j = c[last] / e - 1, last
            busy = j
            ts = pd.Timestamp(t[k])
            ts = ts.tz_localize(None) if ts.tzinfo else ts
            out.append(dict(t=ts, sym=sym, net=r - 2 * FEE, hour=ts.hour, weekday=ts.weekday(),
                            prev_bar=c[k - 1] / o[k - 1] - 1, ret_1h=c[k - 1] / c[k - 13] - 1, ret_24h=c[k - 1] / c[k - 289] - 1,
                            vol_24h=vol24[k - 1], vol_ratio=v[k - 1] / vmed[k - 1] if vmed[k - 1] else np.nan,
                            t_prev=t[k - 1]))
    df = pd.DataFrame(out)
    tp = pd.to_datetime(df["t_prev"])
    tp = tp.dt.tz_localize(None) if tp.dt.tz is not None else tp
    df["btc_prev"] = btc_prev.reindex(tp.values).values
    df["btc_24h"] = btc_24h.reindex(tp.values).values
    df["t"] = pd.to_datetime(df["t"])
    df["d"] = df["t"].dt.normalize()
    return df


def month_stats(df, start, end):
    if df.empty:
        return dict(avg_month=0.0, worst_month=0.0, n=0)
    s = df.sample(frac=1, random_state=0).groupby("d").head(3).groupby("d")["net"].sum() / 3
    m = MP.months(s.clip(lower=-1), start, end)
    return dict(avg_month=round(float(m.mean()), 4), worst_month=round(float(m.min()), 4), n=int(len(df)),
                net_per_trade=round(float(df["net"].mean()), 5))


def main():
    cr = D.fetch(D.arg("--crypto-run"), "/tmp/cr", name="experiment-output")
    df = trades(cr)
    df["y"] = df["t"].dt.year
    tr, ho = df[df["y"] <= 2022], df[(df["y"] >= 2023)]
    desc = {}
    for name, part in (("train", tr), ("hold", ho)):
        lose, win = part[part["net"] < 0], part[part["net"] >= 0]
        desc[name] = dict(n=int(len(part)), losers=int(len(lose)), avg_loss=round(float(lose["net"].mean()), 4),
                          avg_win=round(float(win["net"].mean()), 4),
                          medians={f: [round(float(lose[f].median()), 5), round(float(win[f].median()), 5)] for f in FEATS},
                          loss_by_hour_share=lose.groupby("hour").size().div(part.groupby("hour").size()).round(3).to_dict())
    MP.emit("describe_losers_vs_winners", desc)
    singles = []
    for f in FEATS:
        qs = tr[f].quantile([.2, .4, .6, .8]).values
        for q in qs:
            for side in (">", "<"):
                keep = tr[f] > q if side == ">" else tr[f] < q
                if keep.mean() < 0.4:
                    continue
                singles.append((float(tr.loc[keep, "net"].mean()), f, side, float(q), float(keep.mean())))
    singles.sort(reverse=True)
    base_tr = float(tr["net"].mean())
    top = singles[:3]
    combos = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            if a[1] == b[1]:
                continue
            keep = (tr[a[1]] > a[3] if a[2] == ">" else tr[a[1]] < a[3]) & (tr[b[1]] > b[3] if b[2] == ">" else tr[b[1]] < b[3])
            if keep.mean() >= 0.3:
                combos.append((float(tr.loc[keep, "net"].mean()), [a[1:4], b[1:4]], float(keep.mean())))
    combos.sort(reverse=True, key=lambda z: z[0])
    rng = np.random.default_rng(0)
    unf = month_stats(ho, "2023-01", "2026-11")

    def judge(rules, label):
        k = pd.Series(True, index=ho.index)
        ktr = pd.Series(True, index=tr.index)
        for f, side, q in rules:
            k &= (ho[f] > q) if side == ">" else (ho[f] < q)
            ktr &= (tr[f] > q) if side == ">" else (tr[f] < q)
        res = month_stats(ho[k], "2023-01", "2026-11")
        share = float(k.mean())
        rnd = [month_stats(ho[rng.random(len(ho)) < share], "2023-01", "2026-11")["avg_month"] for _ in range(200)]
        pct = float((np.array(rnd) < res["avg_month"]).mean())
        by_year = {int(y): round(float(g["net"].mean()), 5) for y, g in ho[k].groupby("y")}
        out = dict(rules=rules, train_net_per_trade=round(float(tr.loc[ktr, "net"].mean()), 5), train_kept=round(float(ktr.mean()), 3),
                   hold=res, hold_kept=round(share, 3), hold_by_year_net=by_year, random_filter_percentile=round(pct, 3),
                   holds_up=bool(res["avg_month"] > unf["avg_month"] and pct >= 0.95))
        MP.emit(label, out)

    MP.emit("unfiltered", dict(train=dict(net_per_trade=round(base_tr, 5), n=int(len(tr))), hold=unf,
                               hold_by_year_net={int(y): round(float(g["net"].mean()), 5) for y, g in ho.groupby("y")}))
    MP.emit("top_single_filters_train", [dict(train_net=round(a, 5), rule=[f, s, round(q, 6)], kept=round(kp, 3)) for a, f, s, q, kp in singles[:8]])
    if singles:
        judge([singles[0][1:4]], "best_single_filter")
    if combos:
        judge(combos[0][1], "best_pair_filter")


if __name__ == "__main__":
    main()
