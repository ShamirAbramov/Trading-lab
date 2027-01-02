"""[DOT] Native Alpaca US 5m sensitivity; never substitute for missing 1m rows."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from .data_client import AlpacaBarDataClient, OHLCV, _parse_minute, MarketDataUnavailable
from .crypto_archive import acquire_archive, DEFAULT_START, DEFAULT_END_EXCLUSIVE


class NativeFiveMinuteClient:
    """Direct official SDK native 5m request, explicitly separate data contract.

    Unlike the primary adapter, the provider chooses native aggregate OHLCV.
    A present 5m candle doesn't prove five 1m candles or any executable fill.
    """
    def __init__(self, sdk_client: Any = None):
        self._sdk_client=sdk_client

    def historical(self,symbols,asset_class,timeframe,start,end,as_of):
        if asset_class!="CRYPTO" or timeframe!="5m":
            raise ValueError("only explicit native crypto 5m sensitivity")
        left,right=pd.Timestamp(start),pd.Timestamp(end)
        if any(t.tzinfo is None or t!=t.floor("5min") for t in (left,right)) or left>=right or pd.Timestamp(as_of)<right:
            raise ValueError("closed UTC 5m-aligned interval required")
        sdk=AlpacaBarDataClient._sdk()
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        if self._sdk_client is None:
            # Reuse adapter's complete credential-pair validation. Only
            # CryptoHistoricalDataClient is instantiated, never trading.
            keys=AlpacaBarDataClient()._credentials(False)
            self._sdk_client=sdk.CryptoHistoricalDataClient(*keys)
        try:
            req=sdk.CryptoBarsRequest(symbol_or_symbols=list(symbols),
                timeframe=TimeFrame(5,TimeFrameUnit.Minute),
                start=left.to_pydatetime(),
                end=(right-pd.Timedelta(minutes=5)).to_pydatetime())
            raw=self._sdk_client.get_crypto_bars(req,feed=sdk.CryptoFeed.US).data
        except Exception as exc:
            raise MarketDataUnavailable(f"native Alpaca US 5m request failed ({type(exc).__name__})") from None
        if not isinstance(raw,dict) or set(raw)-set(symbols):
            raise ValueError("unexpected symbol mapping")
        output={}
        for symbol in symbols:
            seen={}
            for row in raw.get(symbol,()):
                bar=_parse_minute(row,"CRYPTO",symbol)
                t=bar.timestamp
                if t<left or t+pd.Timedelta(minutes=5)>right:
                    continue
                if t!=t.floor("5min"):
                    raise ValueError("native 5m unaligned timestamp")
                if t in seen and seen[t]!=bar.values():
                    raise ValueError("native 5m conflicting duplicate")
                seen[t]=bar.values()
            df=pd.DataFrame(list(seen.values()),columns=OHLCV,index=pd.DatetimeIndex(list(seen),tz="UTC",name="timestamp")).sort_index()
            df.attrs.update(feed="us",symbol=symbol,timeframe="5m",aggregation_mode="ALPACA_NATIVE_5M")
            output[symbol]=df
        return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--start",default=DEFAULT_START)
    ap.add_argument("--end-exclusive",default=DEFAULT_END_EXCLUSIVE)
    args=ap.parse_args()
    result=acquire_archive(args.out,start=args.start,end=args.end_exclusive,timeframe="5m",
        chunk_days=14,client=NativeFiveMinuteClient(),aggregation_mode="ALPACA_NATIVE_5M")
    print("ALPACA_NATIVE_5M_STATUS",result["status"],{s:{k:v[k] for k in ("rows","expected","coverage_pct","zero_volume_bars")} for s,v in result["final_files"].items()})
    return 2 if result["failed_chunks"] else 0


if __name__=="__main__":
    raise SystemExit(main())
