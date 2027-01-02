"""[DOT] Causal daily top-100 universe proxy from a pinned historical archive.

Only prior completed XNYS sessions determine eligibility. No current-day row,
gap, current asset list or future return participates in selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import pandas as pd

from tradinglab.core import calendar
from tradinglab.daily_swing_data import PRIMARY_ARCHIVE_SHA, _wilder_atr
from tradinglab.vwap_pullback_data import ETF_SYMBOLS, FIXED_UNIVERSE

OHLCV=("open","high","low","close","volume")
# Explicit known fund tickers, NOT a point-in-time classification table.
# Unknown symbols remain unverified (the archive stores no security type).
KNOWN_ETFS=ETF_SYMBOLS | frozenset("""
IVV VOO VTI VTV VUG VEA VWO VXUS VGT VIG VYM BND BNDX SCHD SCHG SCHX SCHB SCHF SCHE
VO VB VT IJR IJH ITOT IWB IWD IWF IWR IWS IWN IWO MDY VXF VV VONG VONV RSP IVW IVE
XLK XLF XLE XLY XLP XLI XLU XLB XLV XLC XLRE XBI SMH SOXX IGV KRE KBE IBB ARKK ARKG
ARKW ARKF ARKQ ARKX HYG JNK LQD TLT IEF SHY TIP AGG SGOV BIL GLD IAU SLV USO UNG
GDX GDXJ XOP KWEB FXI EEM EFA EWJ EWZ EWT EWH EWC EWG EWW EWA EWU INDA INDY VNM
DUST NUGT BOIL KOLD UVXY VXX SVXY UCO SCO TECL TECS FAS FAZ SPXU SH SDS QLD QID PSQ
ROM REW UWM TWM SDOW UDOW TMF TMV DRN DRV FNGU FNGD BULZ BERZ NAIL CURE WANT
BITO IBIT FBTC ARKB GBTC BITB ETHA ETHE ETHU ETHD BITX BITI CONL CONY MSTU MSTX
MSTY NVDY NVDX NVDQ TSLY TSLS AAPU AMZU MSFU GOOX GGLL GGLS AMDL AMDS AMZZ
""".split())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def _day(x):
    d=pd.Timestamp(x)
    if d.tzinfo is not None or d!=d.normalize():
        raise ValueError("exchange-local date required")
    return d.date()


def select_universe(frame: pd.DataFrame,start="2025-01-01",end="2026-12-18",
                    *,price_min=15.,adv_min=50e6,atr_min_pct=2.,cap=100,excluded=KNOWN_ETFS):
    """Return trade-session membership and transparent daily coverage.

    The price filter and ADV use the archive's matching adjusted price/volume
    basis, NOT reconstructed contemporaneous unadjusted price. ATR is Wilder
    seeded from contiguous prior closes with a full 14 true ranges. ADV20
    uses 20 contiguous valid daily bars. Unknown volumes cannot qualify.
    """
    if isinstance(cap,bool) or not isinstance(cap,int) or not 1<=cap<=100:
        raise ValueError("cap 1–100")
    if min(price_min,adv_min,atr_min_pct)<=0:
        raise ValueError("positive thresholds required")
    start,end=_day(start),_day(end)
    if start>end:
        raise ValueError("invalid date range")
    if frame.empty or not {"symbol","date",*OHLCV}<=set(frame.columns):
        raise ValueError("daily OHLCV required")
    # The input loader intentionally provides the full 2024 calendar for warmup.
    # Synthetic callers may supply a shorter history, but not synthetic padding.
    dates=pd.to_datetime(frame["date"],errors="raise")
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("daily date must be exchange-local midnight")
    if frame.symbol.isna().any() or frame.symbol.eq("").any():
        raise ValueError("missing ticker")
    first=min(dates.min().date(),calendar.prev_trading_day(start))
    sessions=tuple(calendar.trading_days(first,end))
    lookup=pd.Series(np.arange(len(sessions),dtype=np.int32),index=pd.to_datetime(sessions))
    work=frame[["symbol",*OHLCV]].copy()
    work["ix"]=dates.map(lookup)
    # Invalid or duplicate rows become absent evidence, not chosen values.
    excluded_rows=int(work.symbol.isin(excluded).sum())
    trade_rows=work.loc[work.ix.notna() & ~work.symbol.isin(excluded)].copy()
    duplicate=trade_rows.duplicated(["symbol","ix"],keep=False)
    duplicate_rows=int(duplicate.sum())
    trade_rows=trade_rows.loc[~duplicate]
    v=trade_rows[list(OHLCV)].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float)
    o,h,l,c,vol=v.T
    ok=np.isfinite(v).all(axis=1)&(l>0)&(vol>=0)&(l<=np.minimum(o,c))&(h>=np.maximum(o,c))
    invalid_rows=int((~ok).sum())
    trade_rows=trade_rows.loc[ok]
    del v,o,h,l,c,vol,ok
    by_session={i:[] for i,d in enumerate(sessions) if start<=d<=end}
    counts={i:Counter() for i in by_session}
    for symbol,rows in trade_rows.groupby("symbol",sort=False):
        dense=np.full((len(sessions),5),np.nan)
        dense[rows.ix.to_numpy(dtype=int)]=rows[list(OHLCV)].to_numpy(dtype=float)
        o,h,l,c,v=dense.T
        prev=np.roll(c,1);prev[0]=np.nan
        tr=np.maximum.reduce([h-l,np.abs(h-prev),np.abs(l-prev)])
        atr=_wilder_atr(tr)
        adv=pd.Series(c*v).rolling(20,min_periods=20).mean().to_numpy()
        atr_pct=np.divide(100*atr,c,np.full(len(c),np.nan),where=np.isfinite(c)&(c>0))
        # Evaluate previous full XNYS session only. Membership may include a
        # ticker with no observed bar at all on the actual trading session.
        for i in by_session:
            if i==0 or not np.isfinite(c[i-1]) or not np.isfinite(adv[i-1]) or not np.isfinite(atr_pct[i-1]):
                counts[i]["missing_prior_history"]+=1;continue
            counts[i]["complete_prior_metrics"]+=1
            j=i-1
            if c[j]<price_min:counts[i]["price_below_floor"]+=1;continue
            if adv[j]<adv_min:counts[i]["adv_below_floor"]+=1;continue
            if atr_pct[j]<atr_min_pct:counts[i]["atr_below_floor"]+=1;continue
            counts[i]["eligible"]=counts[i].get("eligible",0)+1
            by_session[i].append((str(symbol),float(adv[j]),float(c[j]),float(atr[j]),float(atr_pct[j])))
    records=[];day_meta={}
    for i,items in by_session.items():
        chosen=sorted(items,key=lambda r:(-r[1],r[0]))[:cap]
        for rank,(symbol,adv,close,atr,atr_pct) in enumerate(chosen,1):
            records.append((sessions[i].isoformat(),sessions[i-1].isoformat(),symbol,rank,close,adv,atr,atr_pct))
        day_meta[sessions[i].isoformat()]={**dict(counts[i]),"selected":len(chosen),"eligible":len(items),"top100_shortfall":cap-len(chosen)}
    selected=pd.DataFrame(records,columns=["session_date","evidence_date","symbol","rank","prior_close","adv20_usd","atr14","atr_pct"])
    meta={"source_input_rows":len(frame),"source_symbols":int(frame.symbol.nunique()),"excluded_known_fund_rows":excluded_rows,
          "invalid_daily_rows":invalid_rows,"duplicate_daily_rows":duplicate_rows,"dates":day_meta,
          "selected_symbol_days":len(selected),"unique_selected_symbols":int(selected.symbol.nunique()),
          "selected_symbol_days_in_original_39":int(selected.symbol.isin(FIXED_UNIVERSE).sum()),
          "selected_unique_symbols_in_original_39":int(selected.loc[selected.symbol.isin(FIXED_UNIVERSE),"symbol"].nunique()),
          "thresholds":{"prior_price_min":price_min,"adv20_min_usd":adv_min,"atr14_pct_min":atr_min_pct,"rank_cap":cap},
          "ranking_basis":"prior 20 completed contiguous XNYS daily closes × same-basis share volume, descending; lexical symbol ties",
          "asset_class_basis":"Retrospective archive ticker universe, known ETF exclusion list only; unknown common-stock classification, delisting/security-ID/date membership unverified.",
          "known_fund_exclusions":sorted(excluded),
          "price_basis":"split-adjusted archive OHLCV, historical raw ≥$15 eligibility NOT verified",
          "point_in_time_universe_proven":False,"trading_enabled":False,"is_simulated_fill":False}
    return selected, meta


def load_pinned(path):
    """Validate pinned ZIP, read 2024 warmup through 2026-12-18 only."""
    import pyarrow.parquet as pq
    path=Path(path)
    if sha(path)!=PRIMARY_ARCHIVE_SHA:
        raise ValueError("expected exact pinned daily archive SHA256")
    with tempfile.TemporaryDirectory(prefix="tl-top100-daily-") as tmp,zipfile.ZipFile(path) as z:
        members=[x for x in z.infolist() if Path(x.filename).name=="daily_ohlc.parquet"]
        if len(members)!=1 or members[0].file_size>1_000_000_000:
            raise ValueError("expected one bounded daily_ohlc.parquet member")
        f=Path(tmp)/"daily.parquet"
        with z.open(members[0]) as src, f.open("wb") as out:shutil.copyfileobj(src,out,1<<20)
        total=pq.ParquetFile(f).metadata.num_rows
        data=pd.read_parquet(f,columns=["date","symbol",*OHLCV],filters=[("date",">=",pd.Timestamp("2024-01-01")),("date","<=",pd.Timestamp("2026-12-18"))])
    return data,total


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    frame,total=load_pinned(args.archive)
    selected,meta=select_universe(frame)
    args.out.mkdir(parents=True,exist_ok=True)
    membership=args.out/"top100_membership.parquet"
    selected.to_parquet(membership,index=False,compression="zstd")
    eligibility={d:list(g.sort_values("rank").symbol) for d,g in selected.groupby("session_date")}
    eligibility_path=args.out/"eligibility.json"
    eligibility_path.write_text(json.dumps(eligibility,sort_keys=True,indent=2))
    meta.update({"eligibility_sha256":sha(eligibility_path),"source_run":50560750709,"source_artifact":17338908552,"source_sha256":PRIMARY_ARCHIVE_SHA,
       "source_archive_rows":total,"source_feed_attestation":"legacy source may switch SIP→IEX on HTTP403; actual per-row feed unknown",
       "membership_sha256":sha(membership),"start":"2025-01-01","end":"2026-12-18","warmup_start":"2024-01-01"})
    (args.out/"top100_universe_coverage.json").write_text(json.dumps(meta,indent=2,sort_keys=True,allow_nan=False))
    print("TOP100_COVERAGE",json.dumps({k:meta[k] for k in ("source_archive_rows","source_input_rows","source_symbols","selected_symbol_days","unique_selected_symbols","selected_symbol_days_in_original_39","selected_unique_symbols_in_original_39")}),flush=True)


if __name__=="__main__":
    main()
