"""[DOT] Causal prior-day proxy and raw SIP archive tests; no network."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from tradinglab.core import calendar
from tradinglab.daily_swing_data import PRIMARY_ARCHIVE_SHA
from tradinglab.candlestick_engine.backtest.top100_universe import select_universe,sha
from tradinglab.candlestick_engine.backtest.top100_minute_archive import plan,acquire,Top100MinuteArchive


def data():
    dates=list(calendar.trading_days(date(2024,10,1),date(2025,1,6)))
    records=[]
    for s,volume in (("AAA",2e6),("BBB",1e6),("SPY",5e6)):
        for d in dates:
            records.append((s,pd.Timestamp(d),100.,106.,94.,100.,volume))
    return pd.DataFrame(records,columns=["symbol","date","open","high","low","close","volume"])


def test_prior_day_rank_and_no_future_current_day():
    df=data()
    base,meta=select_universe(df,"2025-01-02","2025-01-06",cap=1)
    assert list(base.symbol)==["AAA"]*3
    assert base.iloc[0].evidence_date=="2024-12-31"
    assert meta["point_in_time_universe_proven"] is False
    df.loc[(df.symbol=="AAA")&(df.date==pd.Timestamp("2025-01-02")),"volume"]=0
    changed,_=select_universe(df,"2025-01-02","2025-01-06",cap=1)
    assert changed.iloc[0].equals(base.iloc[0])  # current session volume can't affect rank


def test_missing_prior_day_and_duplicate_rejected():
    df=data()
    df=df[~((df.symbol=="AAA")&(df.date==pd.Timestamp("2024-12-31")))]
    duplicate=df[(df.symbol=="BBB")&(df.date==pd.Timestamp("2024-12-30"))]
    df=pd.concat([df,duplicate],ignore_index=True)
    selected,meta=select_universe(df,"2025-01-02","2025-01-02")
    assert selected.empty
    assert meta["duplicate_daily_rows"]==2


def test_plan_keeps_warmup_outside_eligibility():
    m=pd.DataFrame([("2025-01-02","2024-12-31","AAA",1)],
                   columns=["session_date","evidence_date","symbol","rank"])
    days,e=plan(m)
    assert len(days)==21 and all(v==["AAA","SPY"] for v in days.values())
    assert e=={"2025-01-02":["AAA"]}
    m.loc[0,"evidence_date"]="2025-01-02"
    with pytest.raises(ValueError,match="future"):
        plan(m)


def membership_dir(tmp_path):
    u=tmp_path/"u";u.mkdir()
    m=pd.DataFrame([("2025-01-02","2024-12-31","AAA",1)],columns=["session_date","evidence_date","symbol","rank"])
    p=u/"top100_membership.parquet";m.to_parquet(p,index=False)
    e=u/"eligibility.json";e.write_text(json.dumps({"2025-01-02":["AAA"]}))
    (u/"top100_universe_coverage.json").write_text(json.dumps({"source_sha256":PRIMARY_ARCHIVE_SHA,
                  "membership_sha256":sha(p),"eligibility_sha256":sha(e)}))
    return u


class Mock:
    def __init__(self,fail=False):
        self.calls=[];self.fail=fail
    def historical(self,symbols,asset_class,timeframe,start,end,now):
        self.calls.append((symbols,start,end))
        assert asset_class=="EQUITY" and timeframe=="1m"
        if self.fail:raise RuntimeError("secret must not be logged")
        idx=pd.date_range(start,end-pd.Timedelta(minutes=1),freq="min",name="timestamp")
        result={}
        for s in symbols:
            f=pd.DataFrame({"open":100.,"high":101.,"low":99.,"close":100.,"volume":1.},index=idx)
            f.attrs.update(feed="sip",price_basis="raw",symbol=s)
            result[s]=f
        return result


def test_acquire_resume_and_session_adapter(tmp_path):
    u=membership_dir(tmp_path)
    out=tmp_path/"bars"
    c=Mock()
    r=acquire(u,out,client=c,now=pd.Timestamp("2026-12-22T00:00Z"))
    assert len(c.calls)==21 and r["status"]=="FETCHED_WITH_COVERAGE_ACCOUNTED"
    assert r["vendor_missing_minutes"]==0 and r["unverified_request_minutes"]==0
    archive=Top100MinuteArchive(out)
    rows=list(archive.sessions("2025-01-02","2025-01-03",symbols=["AAA"]))
    assert [s.status for s in rows]==["complete","not_requested"]
    assert len(rows[0].bars)==390 and rows[0].prior_close==100.
    c2=Mock()
    acquire(u,out,client=c2,now=pd.Timestamp("2026-12-22T00:00Z"))
    assert len(c2.calls)==0


def test_failure_cap_and_missing_data_distinction(tmp_path):
    u=membership_dir(tmp_path);c=Mock(fail=True)
    out=tmp_path/"bars"
    r=acquire(u,out,client=c,failure_limit=2,now=pd.Timestamp("2026-12-22T00:00Z"))
    assert len(c.calls)==2 and r["status"]=="PARTIAL_REQUEST_FAILURE"
    assert r["observed_minute_rows"]==0 and r["vendor_missing_minutes"]==0
    assert r["unverified_request_minutes"]==r["expected_minute_rows"]
    assert "secret" not in (out/"coverage.json").read_text()
