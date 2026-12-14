"""Minute-by-minute: Hugging Face dataset vs FirstRate free samples (21.9-2.10.2026, no sign-up) vs Yahoo 5m."""
import io
import os
import subprocess
import sys
import urllib.request
import zipfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow"], check=True)
import pandas as pd  # noqa: E402

HF = "https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/main/data/stocks/1m/"
FRD = "https://x01.frd-data.com/frd_sample_{kind}_{t}.zip"
SYMS = [("SPY", "etf"), ("QQQ", "etf"), ("AAPL", "stock"), ("MSFT", "stock"), ("NVDA", "stock"), ("TSLA", "stock"),
        ("AMZN", "stock"), ("META", "stock"), ("AMD", "stock"), ("NFLX", "stock"), ("JPM", "stock"), ("AAL", "stock"),
        ("DAL", "stock"), ("RIVN", "stock"), ("AFRM", "stock"), ("PLTR", "stock"), ("COIN", "stock"), ("GME", "stock"),
        ("SMCI", "stock"), ("UBER", "stock")]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def p(*a):
    print("RESULT", *a, flush=True)


agg = []
for s, kind in SYMS:
    try:
        z = zipfile.ZipFile(io.BytesIO(get(FRD.format(kind=kind, t=s))))
        names = z.namelist()
        m1 = [n for n in names if "1min" in n or "_1m" in n]
        if not m1:
            p(s, "frd files", names)
            continue
        f = pd.read_csv(z.open(m1[0]))
        f.columns = [c.strip().lower() for c in f.columns][:len(f.columns)]
        tcol = f.columns[0]
        f["ts"] = pd.to_datetime(f[tcol]).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        f = f.set_index("ts")
        if s == SYMS[0][0]:
            p("frd files", names, "cols", list(f.columns))
        raw = get(f"{HF}{s[0]}/{s}.parquet")
        h = pd.read_parquet(io.BytesIO(raw))
        h["ts"] = pd.to_datetime(h["ts"], utc=True)
        h = h.set_index("ts")
        h = h[(h.index >= f.index.min()) & (h.index <= f.index.max())]
        et_f = f.index.tz_convert("America/New_York")
        rth_f = (et_f.hour * 60 + et_f.minute >= 570) & (et_f.hour * 60 + et_f.minute < 960)
        et_h = h.index.tz_convert("America/New_York")
        rth_h = (et_h.hour * 60 + et_h.minute >= 570) & (et_h.hour * 60 + et_h.minute < 960)
        j = h.join(f[["open", "high", "low", "close", "volume"]], rsuffix="_f", how="outer")
        both = j.dropna(subset=["close", "close_f"])
        et = both.index.tz_convert("America/New_York")
        mins = et.hour * 60 + et.minute
        r = both[(mins >= 570) & (mins < 960)]
        pre = both[mins < 570]
        cd = (r["close"] / r["close_f"] - 1).abs()
        vr = (r["volume"].sum() / r["volume_f"].sum()) if r["volume_f"].sum() else float("nan")
        pvr = (pre["volume"].sum() / pre["volume_f"].sum()) if pre["volume_f"].sum() else float("nan")
        row = dict(sym=s, hf_rth=int(rth_h.sum()), frd_rth=int(rth_f.sum()), hf_pre=int((et_h.hour * 60 + et_h.minute < 570).sum()),
                   frd_pre=int((et_f.hour * 60 + et_f.minute < 570).sum()), match_rth=len(r), close_diff_mean_pct=round(cd.mean() * 100, 4),
                   close_diff_p99_pct=round(cd.quantile(.99) * 100, 3), exact_close_share=round(float((cd < 1e-6).mean()), 3),
                   rth_vol_ratio=round(vr, 3), pre_vol_ratio=round(pvr, 3), high_diff_mean_pct=round(((r["high"] / r["high_f"] - 1).abs().mean() * 100), 4))
        agg.append(row)
        p(row)
    except Exception as e:
        p(s, "error", repr(e)[:200])
if agg:
    d = pd.DataFrame(agg)
    p("SUMMARY median", d.drop(columns=["sym"]).median().to_dict())
