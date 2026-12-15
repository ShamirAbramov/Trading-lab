# Offline paper evaluation prototype

Run `python3 -m unittest experiments.codex_paper.test_paper` from the repository root. Python 3.11+, standard library for the isolated tests.
Use a new local SQLite file for each experiment. Supply the actual code revision,
model and dataset SHA-256 values, freeze time, development-only calibration
threshold and assumed round-trip percentage cost. Times are UTC epoch seconds.
Observe one already scored candidate at a time, using a stable unique event key
and the latest feature availability time. The caller supplies the maximum delay.
The example uses synthetic scores and a ten-second delay limit for testing only.
Threshold ties pass, so the selected fraction can vary. Record outcomes separately
for both groups. Costs in percentage points divided by risk in percentage points
yield costs in R. Unresolved results remain pending. Compare like-for-like cohorts.

This does not train a model, detect raw market signals, verify supplied timestamps
or hashes, enforce an exchange calendar, or authenticate the caller. It trusts
input provenance and clocks. SQLite is not tamper-proof. Assumed cost is a
simplification. Paper integration requires validated data, an approved event
source, durable receipt timestamps and an independent comparison with realized
costs. Never tune on frozen evaluation results.

## Opt-in ML adapter

Use a fresh database outside Git (schema includes signal time). The adapter
uses tradinglab.ml_us.score_event by default. No production caller is changed.
Provide a frozen document and an offline point-in-time provider. Ensure every
returned bar was available at available_at, including the opening bar. The
provider is trusted and its contents are not checked by the adapter. Use
timezone-aware ISO times at whole-second precision and one signal per symbol
per second. A missing score raises ValueError. Count these separately in the
caller. Do not silently drop unavailable predictions. Selection is a simulated
threshold comparison even for inactive models and never sends an order.

```python
from experiments.codex_paper.paper import Ledger, model_digest, record_event

ledger = Ledger(path, sha=revision, model_hash=model_digest(doc),
                data_hash=snapshot_sha256, freeze=frozen_at,
                threshold=development_threshold, cost_pct=cost_estimate)
prediction = record_event(ledger, doc, offline_snapshot, symbol, setup,
                          signal_time, available_at=latest_input_epoch,
                          max_age=latency_budget_seconds)
# Later, for both selected and skipped candidates
ledger.settle(prediction["key"], outcome_available_epoch, gross_r)
print(ledger.report())
ledger.db.close()
```

For deterministic replay inject a clock returning the recorded scoring start
and completion epochs. Keep thresholds and source provenance immutable.
