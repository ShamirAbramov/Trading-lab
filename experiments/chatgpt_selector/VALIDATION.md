# Selector validation contract — development only

V2 (873bcf0d857dca38af5f88428f737926b9dbc17b) is exploratory, not approved for trading. Do not reinterpret its outputs as realized returns.

## Required evidence before promotion
- Pin code SHA, input SHA256, calendar and dependency versions, instrument identity, corporate actions, currency and source license. Use development 2016–2023 only; untouched OOS stays sealed.
- Distinguish exchange event time, provider availability, decision, order submission, fill and outcome availability. Reject unknown availability for claims of executable historical signals.
- Maintain separate target and filled positions, cash, shares, fees, dividends, splits, FX, financing and realized/unrealized P&L. Reconcile ledger to equity each interval. Missing execution prices never imply a fill; retain pending orders or explicitly cancel under preregistered rules. Missing marks prevent complete equity/drawdown claims.
- Historical minute close is a proxy, not a guaranteed fill. Quote-based spread and size/volume-aware slippage require contemporaneous quotes and liquidity. Without them label scenario estimates; report sensitivity (0, 5, 10, 25 bp one-way), not exact execution. Paper and real broker fills are separate evidence.
- Compare frozen training-selected strategy, buy-and-hold with dividends where available, cash with documented rate, equal allocation and exposure-matched baseline. Same capital, calendar and cost conventions. Include idle dates and terminal liquidation if specified.
- Record all candidate scores, abstentions, missingness and matured outcomes. No hindsight filtering of decision dates. Preserve failed experiments.
- Nested chronological development splits, purging by label horizon, preregistered candidate family and stopping rules. Paired calendar-date block inference, sensitivity to 10/20/40-session blocks and multiplicity across all variants. No promotion from reused development results.
- Tests: future perturbation, missing entry/exit/mark, split/dividend, duplicate timestamp, stale data, no-trade cost, turnover, terminal liquidation, accounting identity, frozen baseline, reproducibility. Independent reproduction required.
- Report net daily return, turnover, exposure, drawdown, uncertainty, coverage and sample counts; mark unsupported metrics unavailable. Do not optimize on missing or unverified fills.
- V2 known gaps: target changes across missing marks are not actual fills; historical standalone costs differ from selector transition costs; block heuristic is not formal confidence inference; price-only returns omit dividends; no terminal liquidation; no exposure-matched baseline. Resolve before promotion.

No changes to production, risk rules, or real trading. Owner approval required for any promotion.
