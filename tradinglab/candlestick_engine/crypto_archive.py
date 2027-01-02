"""[DOT] Opt-in historical Alpaca US spot crypto archive. No trading operations."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .data_client import AlpacaBarDataClient, OHLCV, normalize_symbol, expected_buckets

SYMBOLS = ("BTC/USD", "ETH/USD", "SOL/USD")
DEFAULT_START = "2025-01-01"
DEFAULT_END_EXCLUSIVE = "2026-12-19"  # inclusive through 2026-12-18 UTC


def _day(value):
    d=pd.Timestamp(value)
    if pd.isna(d):
        raise ValueError("invalid UTC date")
    if d.tzinfo is None:
        d=d.tz_localize("UTC")
    else:
        d=d.tz_convert("UTC")
    if d != d.normalize():
        raise ValueError("UTC day boundary required")
    return d


def _utc_now():
    return pd.Timestamp(datetime.now(timezone.utc))


def _sha(path):
    hasher=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _json_atomic(path,payload):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False))
    tmp.replace(path)


def _file(symbol):
    return normalize_symbol(symbol,"CRYPTO").replace("/","_")+".parquet"


def _validated(frame,symbol,left,right,timeframe):
    idx=expected_buckets(left,right,"CRYPTO",timeframe)
    if not isinstance(frame,pd.DataFrame) or not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("expected timezone-aware per-symbol bar-start DataFrame")
    if frame.attrs.get("feed")!="us" or frame.attrs.get("symbol")!=symbol or frame.attrs.get("timeframe")!=timeframe:
        raise ValueError("unexpected or missing Alpaca US provenance")
    if not set(OHLCV)<=set(frame.columns) or frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError("invalid OHLCV columns or duplicate timestamp")
    f=frame.loc[:,list(OHLCV)].copy()
    f.index=f.index.tz_convert("UTC")
    if not f.index.isin(idx).all():
        raise ValueError("out of expected timestamp grid")
    f=f.sort_index()
    if not f.empty:
        import numpy as np
        values=f.to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (f[["open","high","low","close"]]<=0).any().any()
                or (f["volume"]<0).any() or (f["low"]>f[["open","close"]].min(axis=1)).any()
                or (f["high"]<f[["open","close"]].max(axis=1)).any()):
            raise ValueError("invalid OHLCV geometry")
        f=f.astype(float)
    f.index.name="timestamp"
    return f,idx


def acquire_archive(out: Path, *, start=DEFAULT_START, end=DEFAULT_END_EXCLUSIVE,
                    timeframe="1m", chunk_days=7, client=None, clock=_utc_now,
                    progress=lambda line: print(line,flush=True), aggregation_mode=None) -> dict:
    """Retrieve one explicit US feed; SDK follows all pagination (no row limit).

    Each successful chunk is verified and written atomically before next
    request. Missing minutes are absent, never fabricated. Failed requests
    remain distinguished from genuine missing vendor rows in the manifest.
    A repeated run resumes only checksummed chunks matching exact request
    window and schema; it never silently reuses another feed/interval.
    """
    left,right=_day(start),_day(end)
    if right<=left or timeframe not in ("1m","5m") or isinstance(chunk_days,bool) or not isinstance(chunk_days,int) or not 1<=chunk_days<=14:
        raise ValueError("invalid archive interval/timeframe/chunk size")
    now=pd.Timestamp(clock())
    if now.tzinfo is None or right>now:
        raise ValueError("only completed UTC days may be acquired")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    chunks=out/"chunks"
    chunks.mkdir(exist_ok=True)
    manifest_path=out/"coverage.json"
    config=dict(schema_version="1.0",source="ALPACA_CRYPTO_HISTORICAL_REST",feed="us",
                market_scope="ALPACA_US_CRYPTO",symbols=list(SYMBOLS),timeframe=timeframe,
                start_utc=left.isoformat(),end_exclusive_utc=right.isoformat(),chunk_days=chunk_days,
                point_in_time_receipt_history=False,trading_enabled=False,is_simulated_fill=False)
    if aggregation_mode is not None:
        if aggregation_mode != "ALPACA_NATIVE_5M" or timeframe != "5m":
            raise ValueError("unsupported aggregation mode")
        config["aggregation_mode"] = aggregation_mode
    if manifest_path.exists():
        report=json.loads(manifest_path.read_text())
        if report.get("config")!=config:
            raise ValueError("archive output directory belongs to a different request")
    else:
        report={"config":config,"chunks":{},"status":"IN_PROGRESS","final_files":{}}
    report["status"]="IN_PROGRESS"; report["final_files"]={}
    _json_atomic(manifest_path,report)
    client=client or AlpacaBarDataClient()
    files={s:[] for s in SYMBOLS}
    ranges=[]
    at=left
    while at<right:
        stop=min(at+pd.Timedelta(days=chunk_days),right)
        key=f"{at:%Y%m%d}_{stop:%Y%m%d}"
        ranges.append(key)
        existing=report["chunks"].get(key,{})
        paths={s:chunks/(key+"_"+_file(s)) for s in SYMBOLS}
        valid=(existing.get("status")=="FETCHED" and all(paths[s].exists() and
               _sha(paths[s])==existing.get("symbols",{}).get(s,{}).get("sha256") for s in SYMBOLS))
        if not valid:
            try:
                frames=client.historical(SYMBOLS,"CRYPTO",timeframe,at,stop,now)
                if set(frames)!=set(SYMBOLS):
                    raise ValueError("missing explicit per-symbol frame")
                checked={s:_validated(frames[s],s,at,stop,timeframe) for s in SYMBOLS}
                metrics={}
                for symbol,(f,idx) in checked.items():
                    path=paths[symbol]
                    temp=path.with_suffix(".tmp.parquet")
                    f.to_parquet(temp,index=True,compression="zstd")
                    temp.replace(path)
                    daily={}
                    for d in pd.date_range(at,stop-pd.Timedelta(days=1),freq="D"):
                        observed=int(((f.index>=d)&(f.index<d+pd.Timedelta(days=1))).sum())
                        expected=1440 if timeframe=="1m" else 288
                        daily[str(d.date())]={"observed":observed,"missing":expected-observed,
                           "status":"COMPLETE" if observed==expected else "PARTIAL" if observed else "MISSING"}
                    metrics[symbol]={"rows":len(f),"expected":len(idx),"missing":len(idx)-len(f),
                                    "zero_volume_bars":int((f.volume==0).sum()),"daily":daily,
                                    "file":str(path.relative_to(out)),"sha256":_sha(path)}
                report["chunks"][key]={"status":"FETCHED","observed_at_utc":pd.Timestamp(clock()).isoformat(),"symbols":metrics}
            except Exception as exc:
                # Do not print provider error text or secrets. Do not treat a
                # failed request as evidence of no market data.
                report["chunks"][key]={"status":"REQUEST_OR_VALIDATION_FAILED","error_type":type(exc).__name__}
        chunk=report["chunks"][key]
        if chunk["status"]=="FETCHED":
            for s in SYMBOLS:
                files[s].append(paths[s])
            progress(f"{key} FETCHED "+str({s:chunk['symbols'][s]['rows'] for s in SYMBOLS}))
        else:
            progress(f"{key} {chunk['status']} ({chunk['error_type']})")
        _json_atomic(manifest_path,report)
        at=stop
    expected_total=len(expected_buckets(left,right,"CRYPTO",timeframe))
    failures=[k for k in ranges if report["chunks"][k]["status"]!="FETCHED"]
    final={}
    for symbol in SYMBOLS:
        f=pd.concat([pd.read_parquet(p) for p in files[symbol]]) if files[symbol] else pd.DataFrame(columns=list(OHLCV),index=pd.DatetimeIndex([],tz="UTC",name="timestamp"))
        if f.index.has_duplicates or not f.index.is_monotonic_increasing:
            raise ValueError("archive has contradictory or out-of-order chunk boundaries")
        requested_fetched_expected=sum(report["chunks"][k]["symbols"][symbol]["expected"] for k in ranges if k not in failures)
        daily={}
        for k in ranges:
            if k not in failures:
                daily.update(report["chunks"][k]["symbols"][symbol]["daily"])
            else:
                a,b=k.split("_")
                for d in pd.date_range(pd.to_datetime(a,format="%Y%m%d"),pd.to_datetime(b,format="%Y%m%d")-pd.Timedelta(days=1),freq="D"):
                    daily[str(d.date())]={"observed":None,"missing":None,"status":"REQUEST_FAILED"}
        path=out/_file(symbol); temp=path.with_suffix(".tmp.parquet")
        f.to_parquet(temp,index=True,compression="zstd");temp.replace(path)
        final[symbol]={"file":path.name,"sha256":_sha(path),"rows":len(f),"expected":expected_total,
            "vendor_missing_observed":requested_fetched_expected-len(f),
            "unverified_due_request_failure":expected_total-requested_fetched_expected,
            "coverage_pct":100*len(f)/expected_total,"daily":daily,
            "zero_volume_bars":int((f.volume==0).sum())}
    report["final_files"]=final
    report["failed_chunks"]=failures
    report["status"]="PARTIAL_REQUEST_FAILURE" if failures else ("COMPLETE_GRID" if all(s["rows"]==expected_total for s in final.values()) else "FETCHED_WITH_GAPS")
    report["finished_at_utc"]=pd.Timestamp(clock()).isoformat()
    report["limitations"]=["Alpaca US crypto only, not Binance or composite exchanges.","Historical REST snapshots may include revisions; no receipt-time point-in-time reconstruction or actual order fills.","Zero-volume candles can be quote-midpoint prices; no executable bid/ask or guarantee of fills.","Rows missing from a completed request are not fabricated; request failures are separate."]
    _json_atomic(manifest_path,report)
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--start",default=DEFAULT_START)
    ap.add_argument("--end-exclusive",default=DEFAULT_END_EXCLUSIVE)
    ap.add_argument("--timeframe",choices=("1m","5m"),default="1m")
    ap.add_argument("--chunk-days",type=int,default=7)
    args=ap.parse_args()
    report=acquire_archive(args.out,start=args.start,end=args.end_exclusive,timeframe=args.timeframe,chunk_days=args.chunk_days)
    print("CRYPTO_ARCHIVE_STATUS",report["status"],{k:{n:v[n] for n in ("rows","expected","coverage_pct","vendor_missing_observed","unverified_due_request_failure")} for k,v in report["final_files"].items()})
    return 2 if report["failed_chunks"] else 0


if __name__=="__main__":
    raise SystemExit(main())
