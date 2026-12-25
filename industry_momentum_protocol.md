# Industry momentum: frozen research protocol

Recorded December 24, 2026, before loading the historical return values for this experiment. This is an observational historical test, not a live or genuinely future holdout.

## Hypothesis and data

Do any of 20 prespecified long-only industry momentum rules earn a positive mean daily active return net of modeled trading costs relative to a monthly rebalanced, equal-weight basket of all ten industries? The global discovery null is that all 20 mean active returns are nonpositive. This is not a factor-adjusted alpha test.

Source: Kenneth R. French Data Library, [10 Industry Portfolios (Daily), value-weighted total returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_10_ind_port.html); [library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Record archive SHA-256, retrieval date and source header. Do not redistribute underlying daily returns. The historical series can be revised and portfolios are research constructs, not executable instruments.

- 1988–1989: warm-up only (1988 added to supply at least 399 trading sessions for the longest rule).
- 1990–2004: development.
- 2005–2015: chronological annual expanding-window validation; use only data available before each January selection.
- 2016–2025: reserved historical evaluation; do not inspect outcomes until rules and analysis code are frozen. Prior exposure to this period cannot be ruled out; record any known exposure.

## Rules and execution

Cartesian product: lookback 63, 126, 189, 252 or 378 trading sessions; skip 0 or 21 sessions; select top three or five industries. At month-end close, rank compounded returns over the exact lookback window ending at that close minus the skip; break ties by ascending industry code. Equal-weight selected industries. Execution is at the next trading session's close: old holdings earn that session's return, then trade; new holdings first earn the following session's return. No daily implicit rebalancing. Benchmark equal-weights all ten industries on the same schedule.

Initialize in cash on the first trading session of 1990; enter at that close, using December 1989 signals. Prior data are used solely for signal formation. Positions drift between monthly rebalances. Both strategy and benchmark incur 10 bps per unit of sum of absolute changes from drifted pre-trade industry weights to target weights, including initial entry from cash. Deduct cost as a fraction of pre-fee wealth (daily net growth = gross growth times one minus fee fraction). Sensitivities 0, 5 and 25 bps; never choose the primary cost using results. This abstracts from bid-ask variation, underlying index reconstitution costs, capacity, taxes and market impact.

## Inference and evaluation (next implementation milestone)

On 1990–2015 discovery paths, test the 20 net active-return means jointly with the centered circular block, fully re-studentized max-T method, 7-day primary and 21-day sensitivity, six Bartlett HAC lags, 9,999 draws, fixed seed 20261224. For non-divisible series lengths use ceil(T/block) blocks, truncate last block; same time indices for all strategies. Use one-sided rank-based p-values with plus-one correction. Freeze the rule with largest net active-return HAC t-statistic across 1990–2015 (tie by rule ID). Annual walk-forward validation separately selects using expanding prior history and trades the chosen rule each January; model actual switches rather than splice separately funded strategy returns. Evaluate frozen winner on 2016–2025 against the same benchmark, with one-sided 5% HAC test and centered paired block-bootstrap one-sided 95% lower confidence bound for mean daily active return. The holdout starts with existing positions from discovery for the frozen rule; no reset or fictitious liquidation. Report annualized arithmetic active mean, tracking error, information ratio, turnover, cumulative relative wealth and uncertainty. Primary research success requires search-adjusted discovery p <= .05 for frozen winner and positive one-sided 95% lower bound in reserved evaluation. Treat all inference as exploratory given historical data revisions, unknown exposure and differing sample sizes/dependence from simulation. No post-hoc change to universe, dates, grid or thresholds.

This protocol does not claim that any strategy earns alpha. Record all rules and negative results.
