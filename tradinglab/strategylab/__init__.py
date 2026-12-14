"""Strategy lab (owner's spec 14.12.2026, docs/ENGINE_UPGRADE.md).

Research engine for intraday and swing strategies on minute bars: features, a written formula per strategy, a
10-state move-phase classifier, entry and exit methods, a cost-aware execution simulator with no look-ahead,
statistics with multiple-testing control, walk-forward selection, and a strategy lifecycle registry.

numpy is required here (research jobs and, once merged, the live strategy accounts install it). Nothing in this
package places orders or touches real money."""
