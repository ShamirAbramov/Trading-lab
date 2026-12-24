"""[DOT] Market-wide roster integrity / real class-share symbols."""
from datetime import datetime,date,timedelta,timezone
from types import SimpleNamespace as S
import json
from unittest.mock import patch
import pytest

from tradinglab.data import market_universe as mu
from tradinglab.core import calendar as cal
from tradinglab.core.bars import Bar,Series
from tradinglab.core.io import write_json
from tradinglab.cloud import Cloud

NOW=datetime(2026,12,23,12,tzinfo=timezone.utc)
OTHER="ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol"

def test_share_classes_normalize_and_preferred_not_promoted():
    doc=OTHER+"\nBRK.B|Berkshire Hathaway Inc. Class B Common Stock|N|BRK.B|N|100|N|BRK.B\nBAC$K|Bank of America Preferred|N|BAC$K|N|100|N|BAC-K\n"
    out=mu.parse_directory(doc,False)
    assert list(out)==["BRK-B"]

def directory(footer):
    # Representative complete-size fixture with supported schema.
    return OTHER+"\n"+ "\n".join("AAA|AAA Common Stock|N|AAA|N|100|N|AAA" for _ in range(1000))+"\n"+footer

@pytest.mark.parametrize("footer",["", "File Creation Time: 1219202621:31|||||||","File Creation Time: 1223202621:31|||||||"])
def test_directory_truncated_stale_or_future_never_valid(footer):
    with pytest.raises(ValueError):
        mu._directory_footer(directory(footer),NOW,False)

def test_valid_directory_footer():
    stamp=mu._directory_footer(directory("File Creation Time: 1222202621:31|||||||"),NOW,False)
    assert cal.to_et(stamp).date()==date(2026,12,22)

def test_liquidity_screen_separates_stale_short_missing_and_threshold():
    d=date(2026,12,22)
    days=list(cal.trading_days(d-timedelta(days=45),d))[-20:]
    def series(sym,dd,v=1e6):
        return Series(sym,"1d",[Bar(cal.session(x)[0],100,100,100,100,v) for x in dd],"fixture")
    def fetch(sym,*_):
        if sym=="MISSING":raise RuntimeError("outage")
        return {"GOOD":series("GOOD",days),"THIN":series("THIN",days,1),
                "STALE":series("STALE",days[:-1]),"GAP":series("GAP",days[:9]+days[10:]),
                "SHORT":series("SHORT",days[-5:])}[sym]
    names=["GOOD","THIN","STALE","MISSING","SHORT","GAP"]
    result,meta=mu.liquidity_screen(S(daily=fetch),names,d,expected_session=d,return_stats=True,log=lambda *_:None)
    assert list(result)==["GOOD"]
    assert meta["evaluated"]==2 and meta["requested"]==6
    assert meta["counts"]=={"eligible":1,"threshold_rejected":1,"stale":1,"missing":1,"short_history":1,"gapped_history":1}

def test_partial_screen_retains_prior_dynamic_roster(tmp_path):
    p=tmp_path/"universe_all.json"; old={"updated":"2026-12-19","symbols":{"OLD":{"dv":100}}}
    write_json(str(p),old)
    c=Cloud.__new__(Cloud); c.ws=S(home=str(tmp_path)); c.now=NOW; c.http=S();c.provider=S()
    with patch.object(mu,"fetch_directory",return_value={"AAA":"AAA","BBB":"BBB"}),patch.object(mu,"liquidity_screen",return_value=({"AAA":{"dv":10}},{"coverage_pct":50,"evaluated":1,"requested":2})):
        with pytest.raises(RuntimeError,match="incomplete"):
            c.build_universe()
    assert json.loads(p.read_text())==old
    assert json.loads((tmp_path/"universe_attempt.json").read_text())["coverage_pct"]==50
