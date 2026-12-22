# Offline VWAP Pullback A/B

This command uses local disk only. It does not call a broker, fetch market data,
publish to Pages, or change alerts or production flags.

```sh
python -m pip install pyarrow exchange-calendars
python -m tradinglab research-vwap-pullback --archive /path/to/verified-minute-archive.zip \
  --out-dir /path/to/local-report
python -m pytest -q tests/test_research_vwap_pullback.py
```

The report resets USD equity to $10,000 (override with `--initial-equity`) for
each of the three date splits, three exit arms and two cost models. Decisions
are made on closed bars; minute bars are indexed by interval start, so a close
and the next minute's open have the same boundary clock. Worst-case stop
priority on an ambiguous bar, adverse gap-through stop, adverse slippage on
both fills, and per-order commissions are included. At most two cash-only
positions can be opened per day across the shared 39-symbol universe. Ties
are resolved by symbol, specified before looking at outcomes. Stocks/ETFs in
the report are breakdowns of that shared book, not separate portfolios.

The first qualifying retest is from above; failure through the lower
tolerance invalidates the setup. Confirmation is on a subsequent closed
minute to avoid inferring intrabar order. VWAP uses typical price and volume
from completed minute bars, not quote or tick data. ATR uses completed 5m
bars and previously closed daily sessions. Data quality and no-signal
sessions are reported separately. Partial universe days can change which two
signals get filled. Drawdown uses minute-close marked equity and cannot see
unobserved intraminute equity. No results should be presented as actual executions.
