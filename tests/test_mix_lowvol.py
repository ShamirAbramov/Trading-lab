"""Owner 27.12 "אנחנו רוצים כמה שפחות הפסדים": 30% S&P 500 low-volatility sleeve in the combined paper book."""
from datetime import date

from tradinglab import lowvol as LV
from tradinglab import mix_paper as MX


def _closes(n=70, vol=0.01, start=100.0, seed=1):
    c = [start]                                          # alternating +vol/-vol: the volatility is exactly vol
    for i in range(n - 1):
        c.append(c[-1] * (1 + (vol if i % 2 else -vol)))
    return c


def test_pick_lowest_vol_and_filters():
    closes = {f"S{i}": _closes(vol=0.001 * (i + 1), seed=i) for i in range(30)}
    closes["CHEAP"] = [4.0] * 70                       # $5 floor
    closes["SHORT"] = _closes(n=30, vol=0.0001)        # too few returns
    p = LV.pick(closes)
    assert p == [f"S{i}" for i in range(20)]


def test_start_moves_30pct_and_keeps_equity():
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    assert not MX.start_lowvol(b, "2026-12-28")        # already created with the BTC start
    assert round(MX.equity(b), 2) == 20000.0 and round(b["lowvol"]["cash"], 2) == 6000.0
    assert round(b["btc_ils"], 2) == 4200.0


def test_signal_then_entry_next_session_with_cost():
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    closes = {f"S{i}": _closes(vol=0.001 * (i + 1), seed=i) for i in range(25)}
    last = {s: c[-1] for s, c in closes.items()}
    out = MX.update_lowvol(b, "2026-12-28", closes, last)
    assert out["signal"] == "2026-12-28" and len(out["picks"]) == 20
    assert MX.update_lowvol(b, "2026-12-28", closes, last) is None    # same session: nothing new
    out = MX.update_lowvol(b, "2026-12-29", {}, last)
    assert out["day"] == "2026-12-29" and len(b["lowvol"]["units"]) == 20
    assert abs(LV.value(b["lowvol"]) - 6000 * (1 - 0.001)) < 0.01      # cash -> picks costs 0.1% of 6000
    up = {s: p * 1.01 for s, p in last.items()}
    MX.update_lowvol(b, "2026-12-30", {}, up)
    assert abs(LV.value(b["lowvol"]) - 5994 * 1.01) < 0.01
    assert MX.update_lowvol(b, "2026-12-31", {}, up) is None            # no new signal inside the month
    out = MX.update_lowvol(b, "2027-01-04", closes, up)                 # first session of January: new signal
    assert out["signal"] == "2027-01-04"


def test_deposit_keeps_four_weights():
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    MX.deposit_due(b, date(2027, 1, 1))
    assert round(MX.equity(b), 2) == 22000.0
    assert round(LV.value(b["lowvol"]) / MX.equity(b), 4) == 0.3
    assert round(b["btc_ils"] / MX.equity(b), 4) == 0.21
