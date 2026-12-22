# Daily Swing Momentum offline replay

```sh
python -m pip install numpy pandas pyarrow
python -m tradinglab research-daily-swing --archive /path/to/daily-ohlcv.zip --out-dir /path/to/research-output
python -m pytest -q tests/test_daily_swing_engine.py tests/test_daily_swing_data.py tests/test_daily_swing_report.py
```

The intended input is the authorized, locally downloaded artifact from run
50560750709 (artifact ID 17338908552). It is a retained OHLCV archive, not
the separately reported 6,873 ticker coverage count and not the close-only
artifact from run 49658805646. No data retrieval, brokerage, alerting,
publishing or production flag changes occur in this command.

The signal uses the completed daily close only. The price floor is $5.
Dollar volume uses the 20 sessions through the signal close; relative volume
and breakout compare against the preceding 20 completed sessions. The SPY
gate, when enabled, is the signal date's close above its SMA50, not the next
open or close. Signals are ranked on the signal-day % move, then by ticker.
The benchmark is excluded from the candidate set. Positions are modeled in
whole shares, capped at three concurrently and funded without leverage.
Prices are subject to 8 bps adverse slippage each side; fees are $0.005/share
per execution, at least $1.00 including each partial sell.

The initial protective stop can execute on day one. Profit targets are
active on the second trading session, and both exit arms cap at ten
sessions, counting the entry session as one. The trailing exit observes
the closed SMA10 signal then sells at the next available modeled session
open, unless an already active stop is breached first at that open.
Same-bar stops take precedence. If a partial take-profit and breakeven
are both possible on the same daily bar, the remainder exits at breakeven.
Positions still open at the cutoff are valued but not booked as closed.
A missing bar while held quarantines the position at zero and continuing
results are sensitivity-only. Recovery at the next recorded same-ticker
open is a fallback scenario, not a verified execution or identity.

Each period starts at $6,000. The contribution scenario adds $550 at the
first trading open of months after the starting month. Monthly return and
CAGR are time-weighted, not growth of the account balance including deposits.
Only complete exchange months enter the average. Profit factor and win rate
use closed positions and net costs. The three-month block bootstrap is a
descriptive diagnostic, not a claim of out-of-sample significance or an
adjustment for testing multiple variants.

The verified archive has split-adjusted OHLC and share volume; it does not
include raw OHLC, instrument type/history, point-in-time security IDs, a
verified split ledger, dividends, quotes or borrow. The $5 floor and
per-share commissions are proxies on this archive; close × volume uses a
consistent adjustment basis. Neither a static ticker catalog nor applying
a point-in-time liquidity screen proves survivorship-free coverage. These
limitations also apply to the interpretation of extreme trades.

The verified archive also enables a **separate** HES sensitivity for 2025–2026:
[Chevron's acquisition notice](https://www.chevron.com/newsroom/2025/q3/chevron-completes-acquisition-of-hess-corporation)
confirms the July 18, 2025 conversion and the 1.025 CVX:HES ratio. The
what-if marks the old stock at its last recorded close through conversion and
models sale of the equivalent shares at the next NYSE session's CVX opening
price, with costs. This is not the actual broker settlement and does not alter
the base run; fractional cash and settlement timing are simplified.

Trade-extreme QA matches the source opening quote and next-session date, and
flags adjusted close-to-close jumps ≥35% for manual action verification.
