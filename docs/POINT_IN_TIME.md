# Point-in-time availability (item 32 of the 41-item list)

Every value handed to a decision must have existed at that moment. One table, one rule per source, and the test that
enforces it.

| Source | Known at | Enforced by | Test |
|---|---|---|---|
| Minute bars (1m), 5-minute bars | the close of that bar; a decision at minute t sees bars up to t | `replay.clock.view` masks later values with NaN | `test_replay.View`, `test_future_noise_changes_nothing` |
| Day features (ATR, ADV, highs, SMAs, gap, premarket) | before the open of the day (`clock.PRE_OPEN`); `open`/`gap` at 09:30 | whitelist; any other day value raises `LookAheadError` | `test_point_in_time` (later data changed, features unchanged), `test_unknown_day_value_refused` |
| Day quality (share of minutes present) | only the previous day's value (`prev_quality`) | `clock.FUTURE_DAY` dropped | `test_whole_day_quality_is_not_visible` |
| Earnings (8-K 2.02) | EDGAR acceptance time: pre-open -> that day; in session -> that minute; after close -> next day | `sec_events.flags`, `clock.EVENT_MIN` | `test_event_minute_only_after_it_happened` |
| Other SEC filings, dilution, Form 4 | EDGAR acceptance time; acted on at the first open after it | `sec_filings.entry_index` | `test_sec_filings.test_entry_is_never_before_the_filing` |
| XBRL share counts | acceptance time of the filing that reports them | `sec_filings.share_growth_events` (dropped if acceptance unknown) | `test_sec_filings.test_share_growth` |
| Trade outcomes (experience) | the exit time; usable from the next day | `experience.AsOfKnn`, journal `t_known >= t_event` | `test_future_outcomes_never_used`, `test_journal_outcome_known_after_event` |
| Knowledge Center items | published AND fetched by that date | `store.known_at`, `as_of` in search / for_trade / MCP | `test_knowledge_identity.test_claim_basis_and_point_in_time` |

Known limits: EDGAR acceptance can lag a company's press release by minutes, so SEC times are late, never early.
Constituent lists are today's (survivorship, item 30). Fresh out-of-sample data after 2026-10-23 is not in the set.
