"""[DOT] Regression tests: no silent source changes, duplicate bars, or poisoned repair batches."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from time import sleep
from urllib.parse import parse_qs, urlparse

import pytest

from tradinglab.data.alpaca import AlpacaData, AlpacaError
from tradinglab.data.providers import FallbackProvider, AlpacaProvider, ProviderError
from tests.test_yahoo_missing_close import _Yahoo, _bar

START = datetime(2026, 12, 20, tzinfo=timezone.utc)
END = datetime(2026, 12, 23, tzinfo=timezone.utc)
BAR = dict(t="2026-12-21T05:00:00Z", o=100, h=101, l=99, c=100, v=1000)


def client(fn):
    return AlpacaData("dummy", "dummy", transport=lambda url, _: fn(parse_qs(urlparse(url).query)),
                      sleep=lambda _: None)


def test_sip_denied_does_not_silently_switch_provider_or_price_basis():
    calls = []
    def request(p):
        calls.append(p["feed"][0])
        if calls[-1] == "sip":
            raise AlpacaError("HTTP 403")
        return {"bars": {"SPY": [BAR]}}
    with pytest.raises(AlpacaError, match="403"):
        client(request).bars(["SPY"], "1Day", START, END)
    assert calls == ["sip"]
    with pytest.raises(ProviderError, match="403"):
        AlpacaProvider(client(request)).daily("SPY", START.date(), END.date())
    assert calls == ["sip", "sip"]


def test_explicit_fallback_discards_partial_sip_pages_and_keeps_metadata():
    def request(p):
        if p["feed"] == ["sip"]:
            if "page_token" in p:
                raise AlpacaError("HTTP 403")
            return {"bars": {"SPY": [BAR]}, "next_page_token": "page"}
        return {"bars": {"SPY": [dict(BAR, c=100.5)]}}
    result = client(request).bars(["SPY"], "1Day", START, END, allow_iex_fallback=True, adjustment="raw")
    assert (result.feed, result.adjustment) == ("iex", "raw")
    assert [b.close for b in result["SPY"]] == [100.5]


def test_identical_overlap_dedup_and_missing_volume_not_fabricated():
    missing = dict(BAR, t="2026-12-22T05:00:00Z"); missing.pop("v")
    def request(p):
        if "page_token" in p:
            return {"bars": {"SPY": [BAR, missing]}}
        return {"bars": {"SPY": [BAR]}, "next_page_token": "page"}
    result = client(request).bars(["SPY"], "1Day", START, END)
    assert len(result["SPY"]) == 1
    assert result.adjustment == "split"


@pytest.mark.parametrize("conflict", [True, False])
def test_reject_conflicting_duplicates_and_pagination_cycles(conflict):
    def request(p):
        bar = dict(BAR, c=100.5) if conflict and "page_token" in p else BAR
        return {"bars": {"SPY": [bar]}, "next_page_token": "same"}
    with pytest.raises(AlpacaError, match="conflicting duplicate|repeated pagination"):
        client(request).bars(["SPY"], "1Day", START, END)


class RepairData:
    def __init__(self):
        self.calls = []
        self.error = None
        self.delay = False
    def bars(self, syms, *args):
        self.calls.append(tuple(syms))
        if self.delay:
            sleep(.02)
        if self.error:
            raise AlpacaError(self.error)
        if "BAD" in syms:
            raise AlpacaError("HTTP 400 invalid symbol")
        return {s: [_bar(21, 731.6), _bar(22, 725.1)] for s in syms}


def repair(data, roster):
    chain = FallbackProvider([_Yahoo()])
    chain._repair_src = type("Source", (), {"data": data})()
    chain.hint(roster)
    return chain


def query(chain, sym):
    return chain.daily(sym, date(2026, 11, 1), date(2026, 12, 23))


def repaired(s):
    return 22 in [b.time.date().day for b in s.bars]


def test_one_invalid_symbol_does_not_poison_good_neighbours():
    d = RepairData()
    chain = repair(d, ["SPY", "BAD", "QQQ"])
    assert repaired(query(chain, "SPY"))
    assert repaired(query(chain, "QQQ"))
    assert not repaired(query(chain, "BAD"))
    assert len(d.calls) <= 5


def test_concurrent_workers_share_single_repair_batch():
    d = RepairData(); d.delay = True
    names = ["SPY", "QQQ", "AAA", "BBB", "CCC", "DDD"]
    chain = repair(d, names)
    with ThreadPoolExecutor(max_workers=6) as ex:
        assert all(repaired(s) for s in ex.map(lambda sym: query(chain, sym), names))
    assert len(d.calls) == 1


@pytest.mark.parametrize("code", ["HTTP 403", "HTTP 429", "URLError"])
def test_provider_outage_not_split_or_permanently_cached(code):
    d = RepairData(); d.error = code
    chain = repair(d, ["SPY", "QQQ"])
    assert not repaired(query(chain, "SPY"))
    assert not repaired(query(chain, "QQQ"))
    assert len(d.calls) == 1
    d.error = None
    chain.hint(["SPY", "QQQ"])
    assert repaired(query(chain, "SPY"))
    assert repaired(query(chain, "QQQ"))
    assert len(d.calls) == 2
