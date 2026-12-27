"""27.12 (collab #1 P0): complex prices are refused on both entry points; from_dataframe used to cast them to real
before from_minutes could see them, silently dropping the imaginary part."""
import numpy as np
import pandas as pd
import pytest

from tradinglab.strategylab import data as sd

TS = pd.date_range("2025-03-10 13:30", periods=5, freq="1min", tz="UTC")


def _df(**mod):
    base = dict(ts=TS, open=[100.0] * 5, high=[100.0] * 5, low=[100.0] * 5, close=[100.0] * 5, volume=[50.0] * 5)
    return pd.DataFrame({**base, **mod})


@pytest.mark.parametrize("close", [np.full(5, 100.0) + 0j, pd.Series([100, 100 + 3j, 100, 100, 100], dtype=object)])
def test_from_dataframe_refuses_complex(close):
    with pytest.raises(ValueError):
        sd.from_dataframe("X", _df(close=close))


def test_from_minutes_refuses_complex():
    m = np.arange(570, 575)
    d = np.repeat(np.datetime64("2025-03-10"), 5)
    p = np.full(5, 100.0)
    with pytest.raises(ValueError):
        sd.from_minutes("X", m, d, p, p, p, p + 0j, p * 0 + 50, adjust=False)


def test_real_and_nullable_still_accepted():
    assert sd.from_dataframe("X", _df()) is not None
    assert sd.from_dataframe("X", _df(close=pd.Series([100, None, 100, 100, 100], dtype="Float64"))) is not None
