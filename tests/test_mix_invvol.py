"""Owner 29.12 "חלוקה שמפסידה פחות": inverse-volatility weights from the close of 2026-12-30."""
from datetime import date

from tradinglab import lowvol as LV
from tradinglab import mix_paper as MX


def _book_with_lowvol():
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    b["lowvol"]["units"] = {"A": 60.0}                # 6000 in one name at 100
    b["lowvol"]["last"] = {"A": 100.0}
    b["lowvol"]["cash"] = 0.0
    return b


def test_not_before_the_session_and_once():
    b = _book_with_lowvol()
    assert MX.rebalance_invvol(b, "2026-12-29") is None
    row = MX.rebalance_invvol(b, "2026-12-30")
    assert row and row["day"] == "2026-12-30"
    assert MX.rebalance_invvol(b, "2026-12-31") is None


def test_weights_and_cost():
    b = _book_with_lowvol()
    MX.rebalance_invvol(b, "2026-12-30")
    fee = LV.COST * (20000 * 0.584 - 6000)
    tot = MX.equity(b)
    assert abs(tot - (20000 - fee)) < 0.01
    assert abs(LV.value(b["lowvol"]) / tot - 0.584) < 1e-6
    assert abs(b["btc_ils"] / tot - 0.139) < 1e-6 and abs(b["crypto_ils"] / tot - 0.158) < 1e-6
    assert abs(b["lowvol"]["units"]["A"] * 100 - tot * 0.584) < 0.01


def test_weights_on_and_deposit_after_switch():
    b = _book_with_lowvol()
    MX.rebalance_invvol(b, "2026-12-30")
    MX.deposit_due(b, date(2027, 1, 1))
    assert abs(LV.value(b["lowvol"]) / MX.equity(b) - 0.584) < 1e-6
    assert abs(sum(MX.W_INVVOL.values()) - 1) < 1e-9
