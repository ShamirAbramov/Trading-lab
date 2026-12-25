# Research protocol (owner 22.12 "תוסיף את כולם")

Every new method, by any worker (Claude, Codex, Dot, Gemini), follows these steps before its result is reported.
Paper money only; nothing here changes the robot.

1. **Literature check first.** Search the scientific literature (Consensus, the owner's connector, or Google
   Scholar) for the idea. Write in the method's docstring, under `LITERATURE:`, the query, the 1-3 most relevant
   papers (authors, year, journal) and one line on what they found. If published work shows the edge is gone after
   costs, say so and stop unless there is a specific reason it differs here.
2. **Pre-register** in the docstring, with the UTC time, before any result: data, rules, parameter grid, the
   out-of-sample period and the pass rule. A result that changes the rule after seeing data is a new test.
3. **Frozen data.** Read the datasets from the release `data-2026-12-22` (workflow `data-store`), not from
   re-downloads; record the dataset label. Completeness per dataset: experiments/data_completeness.py.
4. **No look-ahead.** A feature or decision may use only bars that closed before the entry (the Engine fills at the
   entry bar's open). A fill read from a bar must come from an order placed before that bar.
5. **Real costs.** New York: the measured opening spreads in tradinglab/robot.py. Crypto: OKX small-account fees,
   maker 0.08% for resting limits, taker 0.10% for market orders. The daily caps the paper books use (2 per exchange
   for the robot, 3 a day for the crypto limit book), taken in time order, never a random or best pick.
6. **Against random and against holding**, with a placebo where a model is trained, and a multiple-testing correction
   when more than one variant is tried.
7. **Money view.** Average month, median month, worst month, drawdown; ₪20,000 + ₪2,000 a month; after the 25%
   capital-gains tax; trading result separate from the dollar's move. Target about 4% a month.

Voided results that must not be repeated as findings: issue #34.
