"""Reviewed starting items for the Knowledge Center.

Outside items: written from the source page itself (Concretum Research papers page, read 14.12.2026); the result
quoted is the AUTHORS' claim (status authors_claim) until our own data tests it. Own items: results of Trading-Lab
experiments on GitHub Actions, with the run id as evidence (grade A = measured here, out of sample)."""
CONCRETUM = "Concretum Research (papers page, concretumgroup.com/papers)"

ITEMS = [
    # ------------------------------------------------------------------ outside research (authors' claims)
    dict(title="A Profitable Day Trading Strategy For The U.S. Equity Market (Zarattini, Barbon, Aziz, 2024)",
         kind="paper", topics=["opening_momentum", "strategies", "day_swing", "academic"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4729284", published="2024-04-26", reliability="C",
         findings="Authors report that 'Stocks in Play' (stocks with unusually high volume at the open) significantly "
                  "outperform regular stocks with a 5-minute Opening Range Breakout, 2016-2023.",
         limits="Working paper (SSRN), not peer reviewed. Cost model is per-share commission, much lower than the "
                "0.25% round trip Trading-Lab assumes; results depend on that. Not yet reproduced here with their exact "
                "rules (top-20 RVOL list, ATR-based stop, leverage).",
         relevance="Closest published version of our opening-momentum robot. Our own ORB tests after 0.25% costs "
                   "were negative; test their exact rules and their cost model in the replay before deciding.",
         relevance_score=10, applies_to=["orb5", "orb1", "orb15", "opening"]),
    dict(title="Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY) (Zarattini, Aziz, Barbon, 2024)",
         kind="paper", topics=["opening_momentum", "strategies", "quant"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4824172", published="2024-05-14", reliability="C",
         findings="Authors report 1,985% total return net of costs, 19.6% a year and Sharpe 1.33 for an intraday "
                  "momentum strategy on SPY, 2007 to early 2024.",
         limits="Working paper. One instrument (SPY), long sample with regime changes; leverage and sizing rules matter.",
         relevance="An index-level intraday momentum rule; Trading-Lab's index-ETF ORB test found about 0R. Worth a "
                   "replay test of the paper's own noise-band rule on SPY/QQQ.",
         relevance_score=8, applies_to=["index_momentum"]),
    dict(title="Volume Weighted Average Price (VWAP): The Holy Grail for Day Trading Systems (Zarattini, Aziz, 2024)",
         kind="paper", topics=["strategies", "day_swing", "trade_mgmt"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4631351", published="2024-04-03", reliability="C",
         findings="Authors report a VWAP trend rule turning $25,000 into $192,656 on QQQ and $2,085,417 on TQQQ.",
         limits="Working paper; leveraged ETF result; single instruments.",
         relevance="VWAP side is used as a gate in our opening rules; our big run found the VWAP filter helps but "
                   "does not turn strategies positive after costs.",
         relevance_score=7, applies_to=["vwap_reclaim", "vwap_rev_long", "vwap_rev_short"]),
    dict(title="Can Day Trading Really Be Profitable? (Zarattini, Aziz, 2024)", kind="paper",
         topics=["strategies", "day_swing", "opening_momentum"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4416622", published="2024-04-03", reliability="C",
         findings="Authors report a day-trading rule returning 1,484% versus 169% for QQQ.",
         limits="Working paper; single instrument (QQQ/TQQQ); cost assumptions decide the result.",
         relevance="Same family as our ORB; compare under identical costs in replay.", relevance_score=6,
         applies_to=["orb5"]),
    dict(title="QuanTip: Improving Performance with Fast Alphas; A Tactical Overlay for Intraday Trend Trading (2026)",
         kind="paper", topics=["quant", "timing", "strategies"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6391638", published="2026-02-16", reliability="C",
         findings="On 5-minute SPY data 2007-2026, a short-horizon mean-reversion signal is unprofitable on its own; "
                  "the paper uses it as an overlay on an intraday trend strategy.",
         limits="Working paper; SPY only.",
         relevance="Supports using mean-reversion only as a timing overlay, not as a standalone strategy (our mean_rev "
                   "strategy was negative standalone).", relevance_score=6, applies_to=["mean_rev"]),
    dict(title="Does Trend-Following Still Work on Stocks? (Zarattini, Pagani, Wilcox, 2025)", kind="paper",
         topics=["strategies", "day_swing", "trade_mgmt"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5084316", published="2025-01-07", reliability="C",
         findings="Authors report that fewer than 7% of trades drive profitability, with strong out-of-sample "
                  "performance 2005-2024.",
         limits="Working paper; long-only trend following on stocks; survivorship handling as described by authors.",
         relevance="For swing: profits come from few large winners, so exits must let winners run (owner's 'hold to "
                   "target, move stop' idea). Supports judging swing rules on total R, not win rate.",
         relevance_score=8, applies_to=["swing_trend", "hold_strong", "step"]),
    dict(title="The Power Of Price Action Reading (Zarattini, Stamatoudis, 2024)", kind="paper",
         topics=["practice", "day_swing"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4879527", published="2024-06-28", reliability="C",
         findings="Authors argue that skilled discretionary technical trading can significantly improve outcomes.",
         limits="Discretionary skill is hard to turn into rules; not testable directly.",
         relevance="Background for the owner's candle-reading approach; any rule taken from it must pass the replay.",
         relevance_score=4, applies_to=[]),
    dict(title="The Art of Financial Illusion: Martingale Betting Systems (Zarattini, Aziz, 2024)", kind="paper",
         topics=["mistakes", "risk", "psychology"], source=CONCRETUM,
         url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4678427", published="2024-04-03", reliability="C",
         findings="Statistical analysis of how martingale-style betting falsely promises high returns.",
         limits="About a class of schemes, not a strategy.",
         relevance="Guard rule: never increase size after losses to win them back; scale up only on measured edge.",
         relevance_score=6, applies_to=[]),
    dict(title="ChatGPT in Systematic Investing (Anic, Barbon, Seiz, Zarattini, 2025)", kind="paper",
         topics=["fin_ml", "quant"], source=CONCRETUM, url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5680782",
         published="2025-10-30", reliability="C",
         findings="Authors report an LLM-enhanced momentum strategy beating a long-only momentum benchmark on Sharpe and "
                  "Sortino, in-sample and in a truly out-of-sample period.",
         limits="Monthly cross-sectional momentum, not intraday. LLM back-tests risk the model knowing history; the "
                "paper's out-of-sample period is what matters.",
         relevance="Relevant to the AI desk: use the LLM on text only for decisions after its training cutoff; Trading-"
                   "Lab cannot back-test an LLM on history it may have seen.", relevance_score=6, applies_to=[]),
    # ------------------------------------------------------------------ our own measured results
    dict(title="Opening momentum (live rules) out of sample on 1-minute data, 2023-01..2026-08", kind="own_experiment",
         topics=["opening_momentum", "day_swing", "quant"], source="Trading-Lab experiment hf_opening_oos",
         published="2026-12-14", reliability="A", evidence="GitHub Actions run 49312795663",
         findings="2,382 stocks, gap>=3%, RVOL>=2, SPY/QQQ above VWAP, stronger than QQQ, next-bar fill: 1,877 trades, "
                  "-0.063R per trade at 0.25% cost, 95% CI [-0.112, -0.013]. At 0.10% cost orb5 and gap-and-go were "
                  "about +0.03R (CI includes 0). SPY-up days +0.014R vs down days -0.177R.",
         limits="Dataset has survivorship bias (current members only) and volume not split-adjusted across years.",
         relevance="Costs decide the sign: the edge, if any, is smaller than 0.25% round trip.", relevance_score=10,
         applies_to=["orb5", "gap_go", "first_pullback", "vwap_reclaim"]),
    dict(title="Strategy lab big run: 26 day strategies x 17 configurations, dev 2023-01..2025-06, hold-out 2025-07..2026-10",
         kind="own_experiment", topics=["strategies", "quant", "day_swing", "mistakes"],
         source="Trading-Lab experiment strategylab_run", published="2026-12-14", reliability="A",
         evidence="GitHub Actions run 49327759247",
         findings="All 26 strategies negative in development AND hold-out after costs; none had a confidence interval "
                  "above 0; even with zero fees (slippage only) negative, so no gross edge. Filters that made results "
                  "less bad: VWAP side, first 2 hours, gap>=2%, ATR 2-8%, price<=100.",
         limits="Same dataset limits; one cost model (0.05% slippage per side + 0.15% fees).",
         relevance="Do not trade any of these rules as they are; new ideas must beat this baseline in the replay.",
         relevance_score=10, applies_to=["orb1", "orb3", "orb5", "orb10", "orb15", "gap_go", "hod_break", "bull_flag"]),
    dict(title="Big-move precursors predict volatility, not direction", kind="own_experiment",
         topics=["fin_ml", "behaviour", "mistakes"], source="Trading-Lab experiment strategylab_run (precursors)",
         published="2026-12-14", reliability="A", evidence="GitHub Actions run 49327759247",
         findings="A logistic model reached AUC 0.89 on hold-out for 'a +3% move within 60 minutes', but its top decile "
                  "had a forward 60-minute return of -0.01%: it finds stocks that will MOVE, not stocks that will RISE.",
         limits="One model family; 4% sample of bars.",
         relevance="A high AUC on a move-size label is not a trading edge; always measure the signed return after costs.",
         relevance_score=9, applies_to=[]),
    dict(title="12 engine intraday strategies, 98 day-universe stocks, 2024-01..2026-08", kind="own_experiment",
         topics=["strategies", "day_swing"], source="Trading-Lab experiment hf_day12_oos", published="2026-12-14",
         reliability="A", evidence="GitHub Actions experiment hf_day12_oos (signals thread, 14.12.2026)",
         findings="All 12 negative in all 5 half-years under the live cost model (mean R -0.105 to -0.501).",
         limits="98 stocks only.", relevance="The previous live intraday engine had no edge on this data.",
         relevance_score=8, applies_to=[]),
    dict(title="Swing strategies: hold-out gains were market beta", kind="own_experiment",
         topics=["day_swing", "mistakes", "quant"], source="Trading-Lab experiment strategylab_swing",
         published="2026-12-14", reliability="A", evidence="GitHub Actions run 49328831160",
         findings="Momentum, pullback and relative-strength swing rules were positive in the 2025-26 hold-out but "
                  "negative in development and in 2026: they follow the market, not an edge.",
         limits="Bull-market hold-out; survivorship bias flatters long swing.",
         relevance="Judge swing rules against the index over the same days (beta), not against zero.",
         relevance_score=8, applies_to=["swing_trend"]),
    dict(title="Hugging Face syncster minute dataset: quality check", kind="dataset", topics=["quant", "mistakes"],
         source="Trading-Lab data check (signals thread)", published="2026-12-14", reliability="A",
         evidence="exp/params experiments, 14.12.2026",
         findings="Prices match Yahoo daily within 0.05% (split-adjusted) except some files unadjusted before old "
                  "splits; volume is not split-adjusted and is 0.3-0.45 of Yahoo's in 2022-2024 for many names; real "
                  "pre-market volume; data ends 23.10.2026; delisted stocks missing.",
         limits="20-symbol check.", relevance="Compare volume only to nearby days; expect survivorship bias in longs.",
         relevance_score=9, applies_to=[]),
]
