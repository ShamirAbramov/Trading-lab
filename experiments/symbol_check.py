"""Print the last N daily bars of one symbol (close, % change, volume, $ volume). Usage: symbol_check.py SYM [N]"""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tradinglab.core import calendar as cal  # noqa: E402
from tradinglab.data.http import HttpClient  # noqa: E402
from tradinglab.data.providers import YahooProvider  # noqa: E402

sym, n = sys.argv[1].upper(), int(sys.argv[2]) if len(sys.argv) > 2 else 15
s = YahooProvider(HttpClient()).daily(sym, date.today() - timedelta(days=120), date.today())
b = s.bars
med = sorted(x.close * x.volume for x in b[-60:-n])[len(b[-60:-n]) // 2] if len(b) > n + 5 else None
print(f"{sym}: median $vol before window = {med:,.0f}" if med else sym)
for i in range(max(1, len(b) - n), len(b)):
    x, p = b[i], b[i - 1]
    print(f"BAR {cal.to_et(x.time).date()} close={x.close:.4f} chg={100 * (x.close / p.close - 1):+.1f}% "
          f"high={x.high:.4f} low={x.low:.4f} vol={x.volume:,.0f} $vol={x.close * x.volume:,.0f}")
print(f"WINDOW change {100 * (b[-1].close / b[-n - 1].close - 1):+.1f}% over {n} bars; 5-bar change {100 * (b[-1].close / b[-6].close - 1):+.1f}%")
