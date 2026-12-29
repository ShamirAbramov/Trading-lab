# Intraday publication-time tracking (research review only)

The legacy tracker used the first bar after the signal bar even if the observation arrived later. Radar also used an alert reference price rather than the modeled entry open. Closed legacy records must be preserved, but they are not evidence of executable trades.

This proposed patch applies only to day/radar tracking: require timezone-aware signal/observation clocks, model entry on the first completed regular-session 5-minute bar strictly after both clocks, refuse missing/duplicate/invalid bars and pre-entry crossed levels. Stop takes precedence on ambiguous same-bar touches. No continuity inference over a gap. Existing closed rows remain unchanged, with a separate publication audit; no cash, real order, risk or production changes. The audit is a modeled result and NOT actual fills or a guarantee of positive expectancy.

Focused tests: 12 new cases and 4 existing tracking cases passed in a minimal local checkout against exact calendar and bar modules. Full suite/production integration and replay of actual newly recorded paper decisions still require reviewer validation. No automatic promotion or deployment. Do not treat historical tracker averages as proof.
