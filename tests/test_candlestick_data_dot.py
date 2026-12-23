"""[DOT] Fixture-driven market data contract; no network access."""
from enum import Enum
from types import SimpleNamespace
import asyncio

import pandas as pd
import pytest

from tradinglab.candlestick_engine.data_client import (
    AlpacaBarDataClient, ClosedBarBuffer, DataIntegrityError,
    MarketDataUnavailable, bind_stream, expected_buckets, normalize_symbol,
)


def stamp(s):
    return pd.Timestamp(s)


def minute(t, symbol="BTC/USD", price=100., volume=1.):
    return dict(S=symbol, t=stamp(t), o=price, h=price+2, l=price-1,
                c=price+1, v=volume)


class Feed(Enum):
    IEX = "iex"
    SIP = "sip"
    DELAYED_SIP = "delayed_sip"
    US = "us"


class MockClient:
    def __init__(self, data):
        self.data = data
        self.requests = []

    def get_stock_bars(self, req):
        self.requests.append(req)
        return SimpleNamespace(data=self.data)

    def get_crypto_bars(self, req, feed):
        assert feed == Feed.US
        self.requests.append(req)
        return SimpleNamespace(data=self.data)


@pytest.fixture(autouse=True)
def sdk(monkeypatch):
    mock = SimpleNamespace(
        DataFeed=Feed, CryptoFeed=Feed,
        Adjustment=SimpleNamespace(RAW="raw"),
        TimeFrame=SimpleNamespace(Minute="1Min"),
        StockBarsRequest=SimpleNamespace, CryptoBarsRequest=SimpleNamespace,
    )
    monkeypatch.setattr(AlpacaBarDataClient, "_sdk", staticmethod(lambda: mock))
    return mock


def test_normalization():
    assert normalize_symbol(" aapl ", "EQUITY") == "AAPL"
    assert normalize_symbol("btc/usd", "CRYPTO") == "BTC/USD"
    with pytest.raises(ValueError):
        normalize_symbol("BTCUSD", "CRYPTO")
    with pytest.raises(ValueError):
        normalize_symbol("BTC/USD", "EQUITY")


def test_crypto_history_complete_ordered_no_future():
    times = pd.date_range("2026-12-22T10:00Z", periods=11, freq="min")
    rows = [minute(t, price=100+i, volume=0 if i == 0 else i) for i,t in enumerate(times)]
    mock = MockClient({"BTC/USD": rows[::-1]+[rows[0]]})
    c = AlpacaBarDataClient(crypto_client=mock)
    f = c.historical("BTC/USD", "CRYPTO", "5m", times[0], times[-1]+pd.Timedelta(minutes=1),
                     "2026-12-22T10:10Z")["BTC/USD"]
    assert list(f.index) == [times[0]]
    assert f.iloc[0].tolist() == [100., 106., 99., 105., 10.]
    assert f.index.name == "timestamp"
    assert str(f.index.tz) == "UTC"
    assert mock.requests[0].end == times[4]
    assert f.attrs["point_in_time_receipt_history"] is False
    assert f.attrs["is_simulated_fill"] is False


def test_missing_and_duplicate_conflict():
    times = pd.date_range("2026-12-22T10:00Z", periods=10, freq="min")
    rows = [minute(t) for i,t in enumerate(times) if i!=3]
    mock = MockClient({"BTC/USD": rows})
    c = AlpacaBarDataClient(crypto_client=mock, revision_grace_seconds=0)
    f = c.historical("BTC/USD", "CRYPTO", "5m", times[0], "2026-12-22T10:10Z", "2026-12-22T10:10Z")["BTC/USD"]
    assert list(f.index)==[times[5]]
    assert f.attrs["missing_buckets"] == 1
    mock.data["BTC/USD"].append(minute(times[0], price=200))
    with pytest.raises(DataIntegrityError, match="conflicting duplicate"):
        c.historical("BTC/USD", "CRYPTO", "5m", times[0], "2026-12-22T10:10Z", "2026-12-22T10:10Z")


def test_equity_session_grid_dst_and_half_day():
    grid = expected_buckets("2026-03-06T00:00Z", "2026-03-10T00:00Z", "EQUITY", "1h")
    assert len(grid) == 12
    assert grid[0] == stamp("2026-03-06T14:30Z")
    assert grid[6] == stamp("2026-03-09T13:30Z")
    grid = expected_buckets("2026-11-27T00:00Z", "2026-11-28T00:00Z", "EQUITY", "1h")
    assert len(grid) == 3
    assert grid[-1] == stamp("2026-11-27T16:30Z")
    assert len(expected_buckets("2026-12-25T00:00Z","2026-12-26T00:00Z","EQUITY","1m"))==0


def test_explicit_feed_delayed_capped_and_raw():
    rows = [minute(t,"AAPL") for t in pd.date_range("2026-12-22T14:30Z", periods=30,freq="min")]
    mock = MockClient({"AAPL":rows})
    c = AlpacaBarDataClient(stock_client=mock, stock_feed="delayed_sip")
    f = c.historical("AAPL","EQUITY","5m","2026-12-22T14:30Z","2026-12-22T15:00Z","2026-12-22T15:00Z")["AAPL"]
    assert len(f)==2
    req=mock.requests[0]
    assert req.feed==Feed.SIP and req.adjustment=="raw" and req.asof=="-"
    assert req.end == stamp("2026-12-22T14:39Z")
    assert f.attrs["feed"]=="delayed_sip" and f.attrs["delayed"]
    with pytest.raises(ValueError,match="explicit"):
        AlpacaBarDataClient(stock_client=mock).historical("AAPL","EQUITY","1m","2026-12-22T14:30Z","2026-12-22T15:00Z","2026-12-22T15:00Z")


def test_entitlement_failure_not_fallback():
    class Reject(MockClient):
        def get_stock_bars(self, req):
            self.requests.append(req)
            raise RuntimeError("SECRET: 403 feed unauthorized")
    mock=Reject({})
    c=AlpacaBarDataClient(stock_feed="sip",stock_client=mock)
    with pytest.raises(MarketDataUnavailable) as err:
        c.historical("AAPL","EQUITY","1m","2026-12-22T14:30Z","2026-12-22T15:00Z","2026-12-22T15:00Z")
    assert "SECRET" not in str(err.value)
    assert len(mock.requests)==1
    assert mock.requests[0].feed==Feed.SIP


def test_history_reject_invalid_timestamp_and_geometry():
    for patch in [{"t":"2026-12-22T10:00"}, {"h":1}, {"v":-1}]:
        row=minute("2026-12-22T10:00Z")
        row.update(patch)
        c=AlpacaBarDataClient(crypto_client=MockClient({"BTC/USD":[row]}))
        with pytest.raises(DataIntegrityError):
            c.historical("BTC/USD","CRYPTO","1m","2026-12-22T10:00Z","2026-12-22T10:02Z","2026-12-22T10:02Z")


def test_equity_warmup_fails_even_100_rows():
    rows=[minute(t,"AAPL") for t in pd.date_range("2026-12-21T14:30Z", periods=100,freq="min")]
    c = AlpacaBarDataClient(stock_client=MockClient({"AAPL":rows}),stock_feed="sip")
    result=c.warmup("AAPL","EQUITY","1m","2026-12-22T14:30Z")
    assert len(result.bars["AAPL"])==100 and not result.ready
    assert "MISSING_EXPECTED_BUCKETS" in result.reasons["AAPL"]


def test_warmup_full_prior_sessions():
    class Fill(MockClient):
        def get_stock_bars(self, req):
            self.requests.append(req)
            times=expected_buckets(req.start,pd.Timestamp(req.end)+pd.Timedelta(minutes=1),"EQUITY","1m")
            return SimpleNamespace(data={"AAPL":[minute(t,"AAPL") for t in times]})
    mock=Fill({})
    c=AlpacaBarDataClient(stock_client=mock,stock_feed="iex")
    result=c.warmup("AAPL","EQUITY","15m","2026-12-22T14:30Z")
    assert result.ready
    assert len(result.bars["AAPL"])>=20*14
    assert result.bars["AAPL"].attrs["warmup_prior_equity_sessions"]==20
    assert result.bars["AAPL"].attrs["market_scope"]=="IEX_ONLY"


def test_stream_revisions_and_incomplete_buckets():
    times=pd.date_range("2026-12-22T10:00Z", periods=10,freq="min")
    b=ClosedBarBuffer(["BTC/USD","ETH/USD"],"CRYPTO","5m")
    for t in times[:5]:
        r=minute(t)
        assert b.ingest(r,t+pd.Timedelta(minutes=1))
    assert not b.ingest(r,t+pd.Timedelta(minutes=1))
    assert b.ingest(minute(times[4],price=102),"2026-12-22T10:05:30Z",updated=True)
    assert b.advance("2026-12-22T10:05:59Z")["BTC/USD"].empty
    f=b.advance("2026-12-22T10:06Z")["BTC/USD"]
    assert f.iloc[0]["close"]==103
    assert b.advance("2026-12-22T10:06Z")["BTC/USD"].empty
    assert not b.ingest(minute(times[4],price=300),"2026-12-22T10:06:01Z",updated=True)
    for t in times[6:]:
        assert b.ingest(minute(t), t+pd.Timedelta(minutes=1))
    f=b.advance("2026-12-22T10:11Z")
    assert f["BTC/USD"].empty and f["ETH/USD"].empty
    assert b.diagnostics["incomplete_bucket"]==1


def test_stream_conflict_quarantines():
    b=ClosedBarBuffer("BTC/USD","CRYPTO","1m")
    t="2026-12-22T10:00Z"
    b.ingest(minute(t),"2026-12-22T10:01Z")
    with pytest.raises(DataIntegrityError,match="conflicting"):
        b.ingest(minute(t,price=101),"2026-12-22T10:01Z")
    with pytest.raises(DataIntegrityError,match="quarantined"):
        b.advance("2026-12-22T10:02Z")


def test_stream_no_future_and_delayed():
    b=ClosedBarBuffer("AAPL","EQUITY","1m",stock_feed="delayed_sip")
    row=minute("2026-12-22T14:30Z","AAPL")
    with pytest.raises(DataIntegrityError,match="closed"):
        b.ingest(row,"2026-12-22T14:31Z")
    assert b.ingest(row,"2026-12-22T14:46Z")
    assert b.advance("2026-12-22T14:46:59Z")["AAPL"].empty
    assert len(b.advance("2026-12-22T14:47Z")["AAPL"])==1


def test_stream_registration_async_not_run():
    b=ClosedBarBuffer("BTC/USD","CRYPTO","1m")
    callbacks={}
    class Stream:
        def subscribe_bars(self,handler,*syms):
            assert syms==("BTC/USD",)
            callbacks["bar"]=handler
        def subscribe_updated_bars(self,handler,*syms):
            callbacks["update"]=handler
        def run(self):
            pytest.fail("must not run network stream")
    bind_stream(Stream(), b, clock=lambda: stamp("2026-12-22T10:01:30Z"))
    asyncio.run(callbacks["bar"](minute("2026-12-22T10:00Z")))
    asyncio.run(callbacks["update"](minute("2026-12-22T10:00Z", price=102)))
    assert b.advance("2026-12-22T10:02Z")["BTC/USD"].iloc[0]["close"]==103
