# Strict RSI-2 Open vs limit-dip study [DOT]

```sh
python -m pip install numpy pandas pyarrow
python -m tradinglab research-rsi2-limit --archive /private/path/daily_ohlc.zip --out-dir /private/path/reports
python -m pytest -q tests/test_rsi2_limit.py tests/test_daily_mean_data.py tests/test_daily_mean_reversion_engine.py
```

This is explicitly offline; imports only the daily research adapters and
portfolio engine and never calls a broker, market-data service, live scanner,
GitHub Pages publishing, or production configuration. The original PR28
defaults are unchanged.

The fixed source is the retained archive 17338908552 of run 50560750709
(SHA256 846f650c4f6c3299493a639bfd6c508ee7de45f60ad7244a603db4618c2ae83f).
The adapter validates this digest and rejects the close-only archive. A local
fixture is supported but marked unverified. Never publish raw licensed data.

Both arms: $10 nominal close floor ($10 split-adjusted proxy if raw missing),
$20M rolling 20-session same-basis average dollar volume, strict daily return
greater than −10%, RSI(2) < 5 and close < SMA5, close > SMA200, SPY > SMA200.
Signals must use closed t; rank lower RSI then symbol. Three independent
periods (2016–22, 2023–24, 2025–26), four independent portfolios per period:
Open and Limit, each without and with $550 monthly deposit.

Limit order expires after t+1. Budget and slot are reserved at
close[t] × .985 plus commissions using the pre-fill equity;
the fixed stop is Entry − 1.5 × ATR(14). Size is computed conservatively at
the limit; realized price improvement does not resize or fund other orders.
If open <= limit, model open plus adverse 8 bps capped by the limit; otherwise
a positive-volume daily bar touching the limit (low <= limit) fills at limit.
Daily-bar touch cannot demonstrate queue priority or actual execution.
Missing/invalid data is separate from unfilled limits. Same-day stop is
assumed if the entry day crosses the new stop; later gap below stop models
sale at open less 8 bps. Extreme opening gaps causing a nonpositive
computed stop lead to immediate modeled opening liquidation, not silently
discarded trades. SMA5 exit is next open, or known fourth-session close
(inclusive of entry); stops take priority. Four concurrent positions,
trade-date cash only, 1.5% risk incl modeled commissions and stop-sale slip,
no leverage. Fixed fee $0.005/share/side, minimum $1.

The report gives period-by-variant time-weighted return, monthly average,
profit factor, drawdown, deposits, ending equity, net equity change less
contributions, win rate, average trade, worst five trades by net percent,
and rejected/missed/unavailable order counts. PF >1.4 is a nominal gate, not
statistical significance. Missing tape/identity and corporate-action flags
remain sensitivity; price filters and commissions are approximate on
split-adjusted data. No promotion from historical tests.
