"""[DOT] Native 5m coverage sensitivity uses actual SDK request model, mocked transport."""
import pandas as pd
import pytest

pytest.importorskip("alpaca.data.timeframe")
from tradinglab.candlestick_engine.crypto_native_archive import NativeFiveMinuteClient


def test_explicit_native_5m_sdk_request_and_duplicate():
    class Client:
        def get_crypto_bars(self,req,feed):
            from types import SimpleNamespace
            assert str(req.timeframe)=="5Min" and feed.value=="us"
            assert req.end.strftime("%H:%M")=="00:05"
            row={"S":"BTC/USD","t":"2025-01-01T00:00Z","o":100,"h":102,"l":99,"c":101,"v":0}
            return SimpleNamespace(data={"BTC/USD":[row,row]})
    c=NativeFiveMinuteClient(Client())
    f=c.historical(("BTC/USD",),"CRYPTO","5m",pd.Timestamp("2025-01-01T00:00Z"),
       pd.Timestamp("2025-01-01T00:10Z"),pd.Timestamp("2026-12-22T00:00Z"))["BTC/USD"]
    assert len(f)==1 and f.attrs["aggregation_mode"]=="ALPACA_NATIVE_5M"
    assert f.index.name=="timestamp" and str(f.index.tz)=="UTC"


def test_native_5m_no_1m_or_equity_fallback():
    with pytest.raises(ValueError,match="native crypto"):
        NativeFiveMinuteClient(None).historical(("BTC/USD",),"CRYPTO","1m",0,0,0)
