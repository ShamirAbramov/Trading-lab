"""Lesson of 30.12 (experiments/method_selector.py): moving money to the sleeve that did well lately made the book
lose more (6-month momentum: worst month -43%). The combined book's weights must never depend on recent sleeve
results: a deposit after the inverse-volatility switch sets the same fixed weights whatever the sleeves did."""
from datetime import date

from tradinglab import lowvol as LV
from tradinglab import mix_paper as MX


def _book(crypto_gain):
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    b["lowvol"]["units"], b["lowvol"]["last"], b["lowvol"]["cash"] = {"A": 60.0}, {"A": 100.0}, 0.0
    MX.rebalance_invvol(b, "2026-12-30")
    b["crypto_ils"] *= 1 + crypto_gain          # one sleeve does much better or worse before the deposit
    MX.deposit_due(b, date(2027, 1, 1))
    tot = MX.equity(b)
    return dict(crypto=b["crypto_ils"] / tot, ny=b["ny_ils"] / tot, btc=b["btc_ils"] / tot,
                lowvol=LV.value(b["lowvol"]) / tot)


def test_weights_ignore_recent_results():
    up, down = _book(0.5), _book(-0.5)
    for k in ("crypto", "ny", "btc", "lowvol"):
        assert abs(up[k] - MX.W_INVVOL[k]) < 1e-6 and abs(down[k] - MX.W_INVVOL[k]) < 1e-6
