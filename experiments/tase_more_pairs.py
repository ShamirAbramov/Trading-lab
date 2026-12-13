"""More dual-listed stocks for the Tel Aviv gap trade? Tries extra New York / Tel Aviv pairs on ~5 years of daily bars
with the same signal and the improved rule (gap < 6%, sell at the New York price, else the close; 0.2% cost).
A stock counts only if its own FIRST half and SECOND half are both positive. Read-only research."""
import os
import sys
from datetime import datetime, timezone
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab import ml_tase  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402
from experiments.tase_improve import signals  # noqa: E402

CANDIDATES = {"MGIC": "MGIC.TA", "SPNS": "SPNS.TA", "FORTY": "FORTY.TA", "CGEN": "CGEN.TA", "KMDA": "KMDA.TA",
              "PTNR": "PTNR.TA", "CEL": "CEL.TA", "TARO": "TARO.TA", "ELLO": "ELLO.TA", "PLTK": "PLTK.TA",
              "INMD": "INMD.TA", "CRNT": "CRNT.TA", "RDWR": "RDWR.TA", "SILC": "SILC.TA", "MDWD": "MDWD.TA",
              "BWAY": "BWAY.TA", "ITRN": "ITRN.TA", "DSGX": "DSGX.TA", "ICCM": "ICCM.TA", "NNDM": "NNDM.TA",
              "PHAR": "PHAR.TA", "EVGN": "EVGN.TA", "GMDA": "GMDA.TA", "ARBE": "ARBE.TA", "IMCR": "IMCR.TA",
              "SMWB": "SMWB.TA", "PERI": "PERI.TA", "NICE": "NICE.TA"}


def main():
    now = datetime.now(timezone.utc)
    prov = YahooProvider(HttpClient())
    ml_tase.PAIRS.clear()
    ml_tase.PAIRS.update(CANDIDATES)
    D = ml_tase.fetch(prov, now.date(), log=lambda *a: None)
    print("RESULT data", {k: len(v) for k, v in D.items()}, flush=True)
    rows = signals(D)
    good = []
    for us in CANDIDATES:
        rs = [r for r in rows if r["sym"] == us and r["gap"] < 6.0]
        if len(rs) < 20:
            print("RESULT pair", us, "signals", len(rs), "(too few)", flush=True)
            continue
        h = len(rs) // 2
        a, b = mean(r["tp100"] for r in rs[:h]), mean(r["tp100"] for r in rs[h:])
        c = mean(r["close"] for r in rs)
        print("RESULT pair", us, "n", len(rs), "tp100", round(mean(r["tp100"] for r in rs), 3), "halves", round(a, 3), round(b, 3),
              "close", round(c, 3), "win", round(100 * mean(r["tp100"] > 0 for r in rs), 1), flush=True)
        if a > 0 and b > 0:
            good.append(us)
    print("RESULT both halves positive", good, flush=True)


if __name__ == "__main__":
    main()
