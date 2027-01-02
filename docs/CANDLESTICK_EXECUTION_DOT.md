# Candlestick execution prototype [DOT]

This module generates inert `PAPER_DRY_RUN` intents and validates Alpaca SDK request models. No dispatcher, network call, credential retrieval, production wiring, trade submission, or change to `US_TRADING` is included. An installed SDK and injected client are sufficient for a local request-model preview, not an API acceptance test. No actual paper-account smoke order was attempted.

## Routing choices

- Whole-share equity: confirmed closed signal, subsequent fresh observed price confirmation, then capped **limit bracket** (DAY, no extended hours). Do not assume a stop-limit bracket parent is supported. Stop and current/entry-limit separation must be at least $0.01. Bracket legs are tracked, not recreated. Partial parent fills are explicitly marked unprotected until full parent fill; partial canceled parents cause a reconciliation lock.
- Fractional equity: opt-in, verified fractionability, long-only, SIMPLE DAY LIMIT after local confirmation, virtual OCO. Fractional limit DAY is in the dedicated documentation; SDK schema validation is tested, but endpoint acceptance is not verified.
- Crypto: verified USD spot pair and increment metadata, SIMPLE GTC stop-limit entry, long only. Virtual take-profit SIMPLE GTC limit and stop SIMPLE IOC market intents. No native bracket or synthetic short.
- Short equities need fresh verified easy-to-borrow and account eligibility, account equity >=$2,000; no HTB workflow.
- Decimal price ticks and quantity increments; round quantity down, cap buying power and modeled risk against worst allowed entry and modeled stop-limit price. 2R is a conservative modeled target, not guaranteed realized R. Gaps, fees, no-fill stop limits and synthetic stop latency can exceed estimated risk.
- SQLite persists deterministic client IDs, one active trade per asset, intents, cumulative fills, unique event IDs, two-bar TTL and stop state. Stop intents wait for final reconciled terminal quantity on both entry and competing TP, not merely an HTTP success or stream cancellation acknowledgement. No implicit submit/retry; contradictions, residual position after exit cancellation/rejection, and unrepresentable remainder lock the position for reconciliation. Offline state cannot guarantee protection during a process/data outage or actual exchange race.

## Primary references

- [Alpaca orders/bracket constraints](https://docs.alpaca.markets/us/docs/orders-at-alpaca)
- [Alpaca fractional trading](https://docs.alpaca.markets/us/docs/fractional-trading)
- [Alpaca crypto orders](https://docs.alpaca.markets/us/docs/crypto-orders)
- [Alpaca short selling](https://docs.alpaca.markets/us/docs/margin-and-short-selling)
- [alpaca-py request models](https://alpaca.markets/sdks/python/api_reference/trading/requests.html)

Run: `python -m pytest -q tests/test_candlestick_execution_dot.py`. The actual SDK model test is skipped when optional `alpaca-py` is not installed. The remaining tests never need it.
