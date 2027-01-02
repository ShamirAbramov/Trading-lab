"""[DOT] Audit-only helper validation, no network."""
import pandas as pd
import pytest
from tradinglab.candlestick_engine.backtest.crypto_signal_audit import aggregate


def test_complete_native_bucket_omits_missing_without_imputation():
    idx=pd.date_range("2025-01-01T00:00Z",periods=6,freq="5min").delete(4)
    f=pd.DataFrame({"open":[10.,11.,12.,13.,15.],"high":[12.,13.,14.,15.,17.],
      "low":[9.,10.,11.,12.,14.],"close":[11.,12.,13.,14.,16.],"volume":[1.,2.,3.,4.,5.]},index=idx)
    o=aggregate(f,15)
    assert len(o)==1
    assert list(o.iloc[0])==[10.,14.,9.,13.,6.]


def test_duplicate_or_offgrid_source_rejected():
    idx=pd.DatetimeIndex(["2025-01-01T00:01Z"])
    f=pd.DataFrame({"open":[1],"high":[1],"low":[1],"close":[1],"volume":[0]},index=idx)
    with pytest.raises(ValueError,match="misaligned"):
        aggregate(f,15)
    f.index=pd.DatetimeIndex(["2025-01-01T00:00Z"])
    with pytest.raises(ValueError,match="unique"):
        aggregate(pd.concat([f,f]),15)
