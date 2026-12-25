"""[DOT] Prospective universe and missing minute evidence gates."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as S
import json
from unittest.mock import patch

from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar
from tradinglab.core.io import write_json
from tradinglab.strategylab import forward_universe as fu, track, report

DAY=date(2026,12,23)
OPEN=cal.session(DAY)[0]


def roster(*symbols, at=None):
    return dict(symbols=list(symbols), updated=(at or OPEN-timedelta(hours=12)).isoformat(),
                market_as_of=cal.prev_trading_day(DAY).isoformat(), requested_count=len(symbols),
                fetched_count=len(symbols), eligible_history=len(symbols),
                missing_symbols=[], invalid_history_symbols=[], status="RANK_READY")


def test_freeze_dynamic_before_open_and_not_overwrite(tmp_path):
    d=fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=10),roster("AAPL","DOGZ","NVDA"))
    assert d["symbols"]==["AAPL","DOGZ","NVDA"]
    assert fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=5),roster("MTRN","MSFT"))==d
    assert fu.load(str(tmp_path),DAY)==d
    path=tmp_path/"strategy_track_universe"/f"{DAY}.json"
    x=json.loads(path.read_text()); x["symbols"].append("LATE")
    path.write_text(json.dumps(x))
    assert fu.load(str(tmp_path),DAY) is None
    assert fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=2),roster("AAPL")) is None


def test_after_open_future_old_or_duplicate_roster_rejected(tmp_path):
    assert fu.freeze(str(tmp_path),DAY,OPEN,roster("AAPL")) is None
    assert fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=10),roster("AAPL",at=OPEN+timedelta(minutes=1))) is None
    assert fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=10),roster("AAPL",at=OPEN-timedelta(days=7))) is None
    assert fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=10),roster("AAPL","AAPL")) is None


def bars(day,step):
    op,cl=cal.session(day)
    n=int((cl-op).total_seconds()/60)
    return [Bar(op+timedelta(minutes=m),100,101,99,100,1000) for m in range(0,n,step)]


def test_missing_current_minute_never_borrow_future_or_fake_fill():
    complete=bars(DAY,1)
    hist=bars(cal.prev_trading_day(DAY),5)
    for idx in (0,5,100,389):
        assert track.from_bars("AAPL",hist,complete[:idx]+complete[idx+1:],DAY) is None
    conflict=Bar(complete[0].time,100,102,99,101,1000)
    assert track.from_bars("AAPL",hist,complete+[conflict],DAY) is None
    s=track.from_bars("AAPL",hist,complete,DAY)
    assert s.observed[-1].all()
    assert s.quality[-1]==1


def test_missing_first_history_bar_not_imputed_from_future():
    hist=bars(cal.prev_trading_day(DAY),5)[1:]
    s=track.from_bars("AAPL",hist,bars(DAY,1),DAY)
    assert not s.observed[0,:5].any()
    assert all(v != v for v in s.O[0,:5])  # NaN, never a future print
    assert s.observed[-1].all()


def test_legacy_or_incomplete_forward_does_not_qualify(tmp_path):
    home=str(tmp_path)
    d=fu.freeze(home,DAY,OPEN-timedelta(minutes=1),roster("AAPL"))
    folder=tmp_path/"strategy_track"
    legacy=cal.prev_trading_day(DAY)
    write_json(str(folder/f"{legacy}.json"),dict(day=legacy.isoformat(),signals=[]))
    p=folder/f"{DAY}.json"
    doc=dict(day=DAY.isoformat(),symbols=1,done=1,missing=1,roster_digest=d["digest"],universe_status="FROZEN_PREOPEN",
             coverage_complete=False,signals=[],engine_digest=d["engine_digest"],strategy_versions=d["strategy_versions"])
    write_json(str(p),doc)
    r=report.add_forward(home)
    assert r["verified_days"]==0 and r["excluded_unverified_days"]==2
    doc.update(missing=0,coverage_complete=True)
    write_json(str(p),doc)
    r=report.add_forward(home)
    assert r["verified_days"]==1 and r["excluded_unverified_days"]==1


def test_track_refuses_mixed_partial_roster(tmp_path):
    p=tmp_path/"strategy_track"/f"{DAY}.partial.json"
    write_json(str(p),dict(roster_digest="old",done=[],rows=[],missing=0,attempts=1))
    result=track.run(str(tmp_path),S(),DAY,["AAPL"],OPEN.isoformat(),roster_digest="new")
    assert result["skipped"]=="partial roster mismatch"

def test_dynamic_day_rank_requires_20_actual_latest_sessions(tmp_path):
    from tradinglab.cloud import Cloud
    from tradinglab.core.bars import Series
    c=Cloud.__new__(Cloud)
    c.ws=S(home=str(tmp_path),config={})
    c.now=OPEN-timedelta(minutes=30)
    prev=cal.prev_trading_day(DAY)
    dates=list(cal.trading_days(prev-timedelta(days=45),prev))[-20:]
    def history(sym,days,vol):
        return Series(sym,"1d",[Bar(cal.session(d)[0],100,101,99,100,vol) for d in days],"real-fixture")
    data={f"X{i:02d}":history(f"X{i:02d}",dates,i+1) for i in range(60)}
    data["STALE"]=history("STALE",dates[:-1],10_000_000)
    data["HOLE"]=history("HOLE",dates[:9]+dates[10:],10_000_000)
    top=c._pick_day_universe(data,n=2)
    assert top==["X59","X58"]
    rank=json.loads((tmp_path/"day_universe.json").read_text())
    assert rank["market_as_of"]==prev.isoformat() and rank["eligible_history"]==60
    assert rank["universe_size"]==62
    assert fu.load(str(tmp_path),DAY)["symbols"]==top



def test_rank_coverage_gate_explicit_missing_names(tmp_path):
    from tradinglab.cloud import Cloud
    from tradinglab.core.bars import Series
    c=Cloud.__new__(Cloud)
    c.ws=S(home=str(tmp_path),config={})
    c.now=OPEN-timedelta(minutes=30)
    prev=cal.prev_trading_day(DAY)
    dates=list(cal.trading_days(prev-timedelta(days=45),prev))[-20:]
    def history(sym):
        return Series(sym,"1d",[Bar(cal.session(d)[0],100,101,99,100,1000) for d in dates],"real-fixture")
    requested=[f"X{i:03d}" for i in range(100)]
    data={s:history(s) for s in requested[:98]}
    assert c._pick_day_universe(data,n=2,requested_symbols=requested)==["X000","X001"]
    rank=tmp_path/"day_universe.json"
    before=rank.read_bytes()
    coverage=json.loads((tmp_path/"day_universe_coverage.json").read_text())
    assert coverage["fetch_coverage"]==.98 and coverage["missing_symbols"]==requested[98:]
    assert fu.load(str(tmp_path),DAY)["roster_coverage"]["missing_symbols"]==requested[98:]
    del data["X097"]
    assert c._pick_day_universe(data,n=2,requested_symbols=requested) is None
    assert rank.read_bytes()==before
    assert json.loads((tmp_path/"day_universe_coverage.json").read_text())["status"]=="RANK_BLOCKED"


def test_legacy_rank_without_coverage_cannot_freeze(tmp_path):
    data=roster("AAPL")
    del data["requested_count"]
    assert fu.freeze(str(tmp_path),DAY,OPEN-timedelta(minutes=1),data) is None
