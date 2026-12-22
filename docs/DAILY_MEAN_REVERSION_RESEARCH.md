# Daily mean-reversion A/B — local archive replay

```sh
python -m pip install numpy pandas pyarrow
python -m tradinglab research-daily-mean-reversion --archive /path/to/50560750709.zip --out-dir /path/to/reports
python -m pytest -q tests/test_daily_mean_data.py tests/test_daily_mean_reversion_engine.py
```

Uses the same retained 13,305,617-row Alpaca archive as PR #27, not the
earlier coverage count and not a different data sample. The command does not fetch
or publish anything and never calls production scanners, notifications or a broker.

## Frozen comparison

- A and B are funded and replayed independently (starting from USD 6,000 each
  period). Each has a cash-only book with at most four positions, and two
  contribution modes: none or $550 at the first exchange open of subsequent
  months. Returns are time-weighted; deposits are excluded from investment returns.
- At the signal close, both SPY and the candidate must be strictly above their
  respective SMA200. The price floor is $5 and the 20-day mean daily notional
  is at least $10 million, including the completed signal day.
- A requires causal Wilder RSI(2) <10 and close below SMA5. B requires three
  lower daily closes in succession and a close at least 5% below the highest
  high of the five sessions ending on the signal day. A ranks lower RSI first,
  B larger drawdown first, then by symbol. Indicators use contiguous history;
  they do not bridge unknown exchange sessions.
- Execution is next exchange open, 8 bps adverse each side, $0.005 per share per
  execution with $1 minimum. Entry stop is 2.5× ATR(14) below slipped entry,
  active immediately (an opening gap uses the open, not the stop). Risk budget
  uses 1.5% of marked equity including modeled costs; never allocates a fixed
  25% or uses leverage. After a closed close above SMA5, sell at the next open.
  Count the entry session as day one; cap at the day-seven close, previously known.
- Open positions at the split cutoff are marked, not booked as exits. Missing
  held data invoke the same disclosed sensitivity conventions as the swing engine.
  Confirmed merger outcomes are not guessed. Complete months only enter the
  monthly mean; the 2025–2026 slice was already examined in earlier research.

The archived OHLCV is split-adjusted and has no fully verified raw price,
point-in-time security master, corporate-action ledger, spread or trade
quotes. The nominal $5 floor and per-share commissions are approximations.
The report includes coverage counters, after-cost metrics, and a source tape
audit of the trade extremes. These are simulated results, not records of fills.
