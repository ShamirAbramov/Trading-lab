"""Does New York's first 15 minutes (16:30-16:45 Israel time) predict Tel Aviv's last half hour (16:45 -> close)?
~58 days of real 5-minute bars, the biggest Tel Aviv stocks. Trade in New York's direction when SPY moved >= X%
in its first 15 minutes; 0.2% round-trip cost. Read-only research."""
import os
import sys
from collections import defaultdict
from datetime import timedelta
from statistics import mean
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.tase_intraday import raw_5m  # noqa: E402
from tradinglab.core.parallel import pmap  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

IL = ZoneInfo("Asia/Jerusalem")
TA = ["LUMI.TA", "POLI.TA", "DSCT.TA", "MZTF.TA", "FIBI.TA", "ICL.TA", "NICE.TA", "ESLT.TA", "TEVA.TA", "BEZQ.TA",
      "AZRG.TA", "DLEKG.TA", "TSEM.TA", "NVMI.TA", "ENLT.TA", "ORA.TA", "PHOE.TA", "HARL.TA", "CLIS.TA", "MGDL.TA",
      "AMOT.TA", "BIG.TA", "MLSR.TA", "SPEN.TA", "ALHE.TA", "STRS.TA", "SAE.TA", "ELCO.TA", "CAMT.TA", "OPCE.TA"]


def main():
    prov = YahooProvider(HttpClient())
    spy = raw_5m(prov, "SPY", False)
    by_spy = defaultdict(list)
    for x in spy:
        by_spy[x[0].astimezone(IL).date()].append(x)
    ta = {s: r for s, (ok, r) in pmap(lambda s: raw_5m(prov, s, False), TA, workers=6).items() if ok and r}
    print("RESULT stocks with data", len(ta), flush=True)
    res = defaultdict(list)
    for s, bars in ta.items():
        by = defaultdict(list)
        for x in bars:
            by[x[0].astimezone(IL).date()].append(x)
        for d, bs in by.items():
            sp = by_spy.get(d) or []
            if len(sp) < 3:
                continue
            r_us = 100 * (sp[2][4] / sp[0][1] - 1)          # 16:30 open -> 16:45 (third bar close)
            t45 = sp[2][0] + timedelta(minutes=5)
            after = [x for x in bs if x[0] >= t45]
            if len(after) < 2:
                continue
            r_ta = 100 * (after[-1][4] / after[0][1] - 1)
            for X in (0.0, 0.3, 0.5):
                if abs(r_us) >= X and r_us != 0:
                    res[X].append((d, (1 if r_us > 0 else -1) * r_ta - 0.2, (1 if r_us > 0 else -1) * r_ta))
    for X, v in sorted(res.items()):
        days = sorted({x[0] for x in v})
        mid = days[len(days) // 2]
        a = [x[1] for x in v if x[0] < mid]
        b = [x[1] for x in v if x[0] >= mid]
        print("RESULT SPY first 15m >=", X, f"n={len(v)} days={len(days)} net={mean(x[1] for x in v):+.3f}% gross={mean(x[2] for x in v):+.3f}%",
              f"win={100 * mean(x[1] > 0 for x in v):.0f}% halves {mean(a):+.3f} {mean(b):+.3f}", flush=True)


if __name__ == "__main__":
    main()
