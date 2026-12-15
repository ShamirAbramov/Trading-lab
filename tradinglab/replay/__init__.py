"""Historical Market Replay (owner 14.12.2026: "הרכיב שהכי חשוב לי").

The robot re-lives past sessions minute by minute. At every replay moment it is handed a VIEW of the market in which
everything after that moment does not exist (NaN), decides from that view only, and the decision is then executed by
the strategy lab's execution simulator (next-minute fill, slippage, stop first, 15:55 exit). Every decision, its
features at decision time, scenario tags and its outcome (with the time the outcome became known) are kept as
"experience" in the AI brain's journal format, so similar-case lookups can only ever see outcomes that were known
before the moment being decided.

  clock.py       replay moments and the point-in-time view (masking + a whitelist of pre-open day values)
  engine.py      replay of one stock over all its days; decisions, execution, look-ahead audit
  scenarios.py   scenario tags (known at decision time vs known only afterwards)
  experience.py  experience store, as-of nearest-neighbour lookup, journal records, the experience filter test
  sec_events.py  earnings dates from SEC EDGAR 8-K item 2.02 (free, no key), point in time

Research only: nothing here places, changes or blocks a trade, and the live robot does not import it.
numpy is required (as for tradinglab.strategylab)."""
