"""Owner 27.12 "1, להוסיף ביטקוין": 30% BTC trend sleeve in the combined paper book from 28.12."""
from datetime import date, timedelta

from tradinglab import mix_paper as MX


def _bars(closes, start=date(2026, 9, 1)):
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        out.append(dict(day=(start + timedelta(days=i)).isoformat(), open=prev, close=c))
        prev = c
    return out


def test_nothing_changes_before_the_start_day():
    b = MX.empty_book()
    assert not MX.start_btc(b, "2026-12-27") and MX.add_btc(b, _bars([100.0] * 130)) == []
    assert MX.equity(b) == MX.ACCOUNT_ILS


def test_start_moves_the_book_to_three_weights_once():
    b = MX.empty_book()
    assert MX.start_btc(b, "2026-12-28") and not MX.start_btc(b, "2026-12-29")
    assert round(b["btc_ils"], 2) == 4200.0 and round(MX.equity(b), 2) == 20000.0   # 27.12: 30% of the 70% left after low-vol
    assert round(b["crypto_ils"] / MX.equity(b), 4) == round(0.629 * 0.7 * 0.7, 4)


def test_sleeve_follows_the_100_day_rule_with_switch_costs():
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    b["btc_started"] = "2026-12-01"
    rising = [100.0 + i for i in range(130)]                    # above its average: on
    rows = MX.add_btc(b, _bars(rising))
    assert rows and all(r["on"] for r in rows)
    first = rows[0]
    assert first["ret_pct"] < 100 * (1 / (100 + 91) )           # the switch-on cost is taken on the first day
    n = len(b["btc_days"])
    assert MX.add_btc(b, _bars(rising)) == [] and len(b["btc_days"]) == n   # each day once
    falling = [230.0 - i for i in range(130)]
    b2 = MX.empty_book(); MX.start_btc(b2, "2026-12-28"); b2["btc_started"] = "2026-12-01"
    rows2 = MX.add_btc(b2, _bars(falling))
    assert rows2 and not any(r["on"] for r in rows2) and round(b2["btc_ils"], 2) == 4200.0   # cash: no move, no cost


def test_deposit_keeps_the_three_weights():
    b = MX.empty_book()
    MX.start_btc(b, "2026-12-28")
    MX.deposit_due(b, date(2027, 1, 1))
    assert round(b["btc_ils"] / MX.equity(b), 4) == 0.21 and round(MX.equity(b), 2) == 22000.0
