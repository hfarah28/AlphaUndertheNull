# Alpha Under the Null

A study of false discoveries in quantitative strategy selection under dependent trials and non-Gaussian returns.

## Research protocol (v0.1)

**Question:** How do dependence, heavy tails and serial correlation affect the calibration and power of multiple-testing corrections in quantitative research?

### Baseline
All candidate returns are independent Gaussian excess returns with zero mean and unit variance. For T observations, the one-sided Student t test has exact size alpha. For N independent candidates, the family-wise error rate is 1-(1-alpha)^N. The maximum t statistic has CDF F_t(x)^N, with T-1 degrees of freedom.

Use T=252, alpha=0.05, N in {1,5,10,20,50,100,200}, 10,000 replications and fixed seed 20261215. Report empirical family-wise error, Monte Carlo standard error and theoretical benchmark. Simulate exact-null uniform p-values for the first check; later verify from raw returns.

### Extensions (planned, not completed)
- Equicorrelated Gaussian returns: rho in {0,.25,.5,.75,.9}; compare unadjusted, Bonferroni, Holm and dependence-aware max-statistic calibration.
- Standardized Student t innovations and stationary AR(1) returns; distinguish test miscalibration from selection bias.
- Sparse nonzero means to measure power alongside false discoveries.
- Deflated Sharpe Ratio and combinatorially symmetric cross-validation; evaluate each against its intended target rather than assuming identical error guarantees.
- Chronological holdout experiments on public financial data, with limitations and transaction costs where appropriate.

Use independent simulation draws for calibration and evaluation. Record seeds, versions, sample sizes and uncertainty. No claim of original academic discovery is made; the baseline is a replication of standard probability results.

## References
- Bailey & Lopez de Prado (2014), The Deflated Sharpe Ratio: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
- Bailey et al., The Probability of Backtest Overfitting: https://escholarship.org/uc/item/4w1110bb

## Status
Initial research protocol. Run `python baseline.py` after installing NumPy once the baseline implementation is added. This is a controlled statistical experiment, not a trading strategy or investment recommendation.
