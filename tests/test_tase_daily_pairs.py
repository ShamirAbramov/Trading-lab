"""Owner 25.12 "כן, להחליף": Tel Aviv pairs are re-picked daily from the roster, no fixed list."""
import math
import tempfile
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as S

from tradinglab import tase
from tradinglab.core.bars import Bar

END = date(2026, 12, 28)
DAYS = [datetime(2025, 5, 1, 12, tzinfo=timezone.utc) + timedelta(days=i) for i in range(420)]


def _b(d, c):
    return Bar(d, c, c, c, c, 1000)


class P:
    """REAL: a true dual listing (TA price = US x fx x 100, in agorot). CLASH: same ticker, unrelated prices.
    NOUS: no New York listing."""
    def daily(self, sym, start, end):
        if sym == "ILS=X":
            return S(bars=[Bar(d, 3.5, 3.5, 3.5, 3.5, 0) for d in DAYS])
        if sym == "NOUS":
            raise RuntimeError("404")
        if sym in ("REAL", "CLASH"):
            return S(bars=[_b(d, 10 + i * 0.01) for i, d in enumerate(DAYS)])
        if sym == "REAL.TA":
            return S(bars=[_b(d, (10 + i * 0.01) * 3.5 * 100 * (1 + 0.01 * math.sin(i))) for i, d in enumerate(DAYS)])
        if sym == "CLASH.TA":
            return S(bars=[_b(d, 3500 * (1.5 if (i // 30) % 2 else 1.0)) for i, d in enumerate(DAYS)])
        if sym == "NOUS.TA":
            return S(bars=[_b(d, 100) for d in DAYS])
        raise RuntimeError(sym)


def test_only_stable_dual_listings_are_picked():
    assert tase.dual_pairs(P(), ["REAL.TA", "CLASH.TA", "NOUS.TA"], END) == {"REAL": "REAL.TA"}


def test_pick_is_cached_for_the_day_and_kept_up_to_3_days_on_failure():
    with tempfile.TemporaryDirectory() as h:
        assert tase.pairs_for_day(h, "2026-12-28", P(), ["REAL.TA"], END) == {"REAL": "REAL.TA"}

        class Down:
            def daily(self, *a):
                raise RuntimeError("down")
        assert tase.pairs_for_day(h, "2026-12-28", Down(), ["REAL.TA"], END) == {"REAL": "REAL.TA"}   # cached
        assert tase.pairs_for_day(h, "2026-12-31", Down(), ["REAL.TA"], END) == {"REAL": "REAL.TA"}   # 3 days old
        assert tase.pairs_for_day(h, "2027-01-01", Down(), ["REAL.TA"], END) == {}                    # too old: none


def test_plan_uses_the_pairs_it_is_given():
    seen = []

    class Q(P):
        def daily(self, sym, start, end):
            seen.append(sym)
            return super().daily(sym, start, end)
    tase.plan(Q(), datetime(2026, 12, 28, 7, 30, tzinfo=timezone.utc), 3.5, pairs={"REAL": "REAL.TA"})
    assert "REAL.TA" in seen and "TEVA.TA" not in seen
