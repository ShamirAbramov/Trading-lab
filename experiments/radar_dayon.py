"""Which 'breakout day' rule works best? Same 5-minute data and live entry/stop/2R exit as radar_exits.py.

Live rule (LAST): enter a first-2h breakout only if the most recent breakout of the day that already CLOSED won.
Alternatives, all causal (only trades closed before the entry count):
  ANY     at least one closed winner so far today
  MAJ     more closed winners than losers so far today
  TWO     the last two closed breakouts both won
  NOLOSS  no closed breakout lost yet today (first trades are taken)
  ALL     every first-2h breakout (no day filter)
Also: LAST with price >= $2 only (penny stocks have wide spreads).
"""
import os
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radar_exits as rx  # noqa: E402


def collect(variants=None):
    rx.VARIANTS.clear()
    rx.VARIANTS["T2"] = dict(target=2.0)
    rx.VARIANTS.update(variants or {})
    import builtins
    trades = []
    orig_print = builtins.print
    def collect():
        # reuse radar_exits.main's loading by monkeypatching its final loop: simplest is to call its pieces
        pass
    from datetime import date, timedelta
    from tradinglab.core import calendar as cal
    from tradinglab.core.parallel import pmap
    from tradinglab.data.http import HttpClient
    from tradinglab.data.providers import YahooProvider
    from tradinglab.data.universe import full_universe
    http = HttpClient()
    prov = YahooProvider(http)
    syms = list(full_universe())
    try:
        from tradinglab.data.market_universe import fetch_directory
        syms += sorted(fetch_directory(http))[:2500]
    except Exception as e:
        print("directory failed", e)
    syms = list(dict.fromkeys(syms))
    end = date.today()
    rd = pmap(lambda s: prov.daily(s, end - timedelta(days=130), end), syms, workers=8)
    dv = {s: sum(b.close * b.volume for b in r.bars[-20:]) / 20 for s, (ok, r) in rd.items()
          if ok and getattr(r, "bars", None) and len(r.bars) > 40}
    pick = [s for s, v in sorted(dv.items(), key=lambda kv: -kv[1]) if v >= 5e6][:600]
    ri = pmap(lambda s: prov.intraday(s, "5m", 59), pick + ["SPY"], workers=8)
    spy_weak_at = {}
    okS, sS = ri.get("SPY", (False, None))
    if okS and getattr(sS, "bars", None):
        byd = defaultdict(list)
        for b in sS.bars:
            byd[cal.to_et(b.time).date()].append(b)
        for d, bars in byd.items():
            pv = v = 0.0
            for b in bars:
                pv += (b.high + b.low + b.close) / 3 * b.volume
                v += b.volume
                spy_weak_at[b.time] = b.close <= (pv / v if v else b.close)
    for s in pick:
        ok, si = ri.get(s, (False, None))
        if not ok or not getattr(si, "bars", None) or s in ("SPY", "QQQ", "IWM", "DIA"):
            continue
        daily = rd[s][1].bars
        by = defaultdict(list)
        for b in si.bars:
            by[cal.to_et(b.time).date()].append(b)
        for d, bars in sorted(by.items()):
            prior = [b for b in daily if cal.to_et(b.time).date() < d]
            if len(prior) < 21 or len(bars) < 30:
                continue
            for t in rx.day_trades(bars, prior[-1].close, sum(b.volume for b in prior[-20:]) / 20, spy_weak_at):
                t.update(symbol=s, day=d.isoformat(), price=bars[0].open)
                trades.append(t)
    return trades


def any_rule_flags(trades):
    byday = defaultdict(list)
    for t in trades:
        byday[t["day"]].append(t)
    out = {}
    for d, v in byday.items():
        for t in v:
            out[id(t)] = any(u["res"]["T2"][0] > 0 for u in v if u["res"]["T2"][1] <= t["t"])
    return out


def main():
    trades = collect()
    days = sorted({t["day"] for t in trades})
    mid = days[len(days) // 2]
    print(f"sessions {len(days)} first-2h breakouts {len(trades)}", flush=True)
    byday = defaultdict(list)
    for t in trades:
        byday[t["day"]].append(t)
    rules = {
        "LAST (live)": lambda done: done and max(done, key=lambda u: u["res"]["T2"][1])["res"]["T2"][0] > 0,
        "ANY": lambda done: any(u["res"]["T2"][0] > 0 for u in done),
        "MAJ": lambda done: done and sum(u["res"]["T2"][0] > 0 for u in done) > len(done) / 2,
        "TWO": lambda done: len(done) >= 2 and all(u["res"]["T2"][0] > 0 for u in sorted(done, key=lambda u: u["res"]["T2"][1])[-2:]),
        "NOLOSS": lambda done: not any(u["res"]["T2"][0] <= 0 for u in done),
        "ALL": lambda done: True,
    }
    for name, rule in list(rules.items()) + [("LAST + price>=$2", None)]:
        sel = []
        for d, v in byday.items():
            for t in v:
                done = [u for u in v if u["res"]["T2"][1] <= t["t"]]
                ok = rules["LAST (live)"](done) and t["price"] >= 2 if rule is None else rule(done)
                if ok:
                    sel.append((d, t["res"]["T2"][0]))
        if not sel:
            print(f"RESULT {name:18s} n=0")
            continue
        r = [x for _, x in sel]
        h1 = [x for d, x in sel if d < mid]
        h2 = [x for d, x in sel if d >= mid]
        print(f"RESULT {name:18s} n={len(r):4d} meanR={mean(r):+.3f} win={100 * sum(x > 0 for x in r) / len(r):4.1f}% "
              f"ILS@500={500 * sum(r):+8.0f} total | 1st {mean(h1) if h1 else 0:+.3f} ({len(h1)}) 2nd {mean(h2) if h2 else 0:+.3f} ({len(h2)})", flush=True)


if __name__ == "__main__":
    main()
