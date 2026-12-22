"""[DOT] Archive acquisition tests (no network)."""
import json

import pandas as pd
import pytest

from tradinglab.candlestick_engine.crypto_archive import acquire_archive, SYMBOLS
from tradinglab.candlestick_engine.data_client import expected_buckets, OHLCV

NOW=pd.Timestamp("2026-12-22T00:00Z")


class Client:
    def __init__(self, fail=None, duplicate=False):
        self.calls=[]
        self.fail=fail
        self.duplicate=duplicate

    def historical(self,symbols,asset_class,timeframe,start,end,as_of):
        assert tuple(symbols)==SYMBOLS and asset_class=="CRYPTO"
        self.calls.append((start,end))
        if self.fail==start:
            raise RuntimeError("SECRET should not be printed")
        idx=expected_buckets(start,end,asset_class,timeframe)
        result={}
        for s in symbols:
            observed=idx[1:] if s=="BTC/USD" else idx
            if self.duplicate and s=="BTC/USD":
                observed=observed.append(observed[:1])
            f=pd.DataFrame([[100.,101.,99.,100.,0.]]*len(observed),columns=OHLCV,index=observed)
            f.attrs.update(feed="us",symbol=s,timeframe=timeframe)
            result[s]=f
        return result


def run(tmp_path,client):
    return acquire_archive(tmp_path,start="2025-01-01",end="2025-01-03",
        timeframe="5m",chunk_days=1,client=client,clock=lambda:NOW,progress=lambda _:None)


def test_archive_grid_dedupe_resume(tmp_path):
    client=Client()
    r=run(tmp_path,client)
    assert len(client.calls)==2
    assert r["status"]=="FETCHED_WITH_GAPS"
    b=r["final_files"]["BTC/USD"]
    assert b["rows"]==574 and b["expected"]==576 and b["vendor_missing_observed"]==2
    assert b["unverified_due_request_failure"]==0 and b["daily"]["2025-01-01"]["status"]=="PARTIAL"
    f=pd.read_parquet(tmp_path/"BTC_USD.parquet")
    assert f.index.name=="timestamp" and str(f.index.tz)=="UTC"
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert len(b["sha256"])==64 and r["config"]["feed"]=="us"
    newclient=Client()
    r2=run(tmp_path,newclient)
    assert not newclient.calls
    assert r2["final_files"]["BTC/USD"]["sha256"]==b["sha256"]


def test_request_failure_distinct_from_vendor_gap(tmp_path):
    r=run(tmp_path,Client(fail=pd.Timestamp("2025-01-02",tz="UTC")))
    assert r["status"]=="PARTIAL_REQUEST_FAILURE"
    b=r["final_files"]["BTC/USD"]
    assert b["vendor_missing_observed"]==1
    assert b["unverified_due_request_failure"]==288
    assert b["daily"]["2025-01-02"]["status"]=="REQUEST_FAILED"
    assert "SECRET" not in (tmp_path/"coverage.json").read_text()
    assert r["failed_chunks"]==["20250102_20250103"]


def test_conflicting_timestamp_is_validation_failure(tmp_path):
    r=run(tmp_path,Client(duplicate=True))
    assert r["status"]=="PARTIAL_REQUEST_FAILURE"
    assert r["final_files"]["BTC/USD"]["rows"]==0
    assert len(r["failed_chunks"])==2


def test_mismatched_directory_rejected(tmp_path):
    run(tmp_path,Client())
    with pytest.raises(ValueError,match="different request"):
        acquire_archive(tmp_path,start="2025-01-01",end="2025-01-03",timeframe="1m",chunk_days=1,client=Client(),clock=lambda:NOW)


def test_corrupted_chunk_refetched(tmp_path):
    r=run(tmp_path,Client())
    p=tmp_path/r["chunks"]["20250101_20250102"]["symbols"]["BTC/USD"]["file"]
    p.write_bytes(b"corrupt")
    client=Client()
    run(tmp_path,client)
    assert len(client.calls)==1
