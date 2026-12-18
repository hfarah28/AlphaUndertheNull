# Alpha Under the Null

An empirical study of false discoveries and statistical power in quantitative strategy selection under dependent trials.

## Research question

How do dependence, heavy tails and serial correlation affect the calibration and power of multiple-testing corrections? This is an ongoing simulation study inspired by research on backtest overfitting, not a claim of original academic discovery or a live trading strategy.

## Reproduce the experiments

Tested with NumPy 2.3.5 and SciPy 1.17.0. In a Python 3.12+ virtual environment:

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
python baseline.py
python correlated.py
python multiple_testing.py
python estimated_dependence.py > reproduced_results.csv
python heavy_tails.py > reproduced_heavy_tail_results.csv
python -m unittest -v
```

All 24 regression tests passed locally. Random seeds are fixed in each experiment. The stored [estimated_results.csv](estimated_results.csv) contains the full 27-row estimation experiment; small numerical differences across platforms are possible.

## Experiments

### 1. Independent null

For N independent, correctly calibrated one-sided tests at significance level alpha, the probability of at least one false rejection (FWER) is 1-(1-alpha)^N. The maximum of independent test statistics has CDF F(x)^N. The first benchmark simulates uniform null p-values directly, with 10,000 replications per setting, rather than raw returns.

### 2. Correlated Gaussian null

Use a one-factor model with a common standard normal draw and independent strategy-specific standard normal draws. Each statistic has variance 1 and pairwise correlation rho. Conditional on the common factor, the statistics are independent. Integrating their conditional maximum distribution over the common factor yields the population FWER, which is checked against 100,000 Monte Carlo replications.

### 3. Multiple testing

Compare unadjusted tests, Bonferroni, Holm and an oracle Gaussian max-statistic threshold. The oracle is numerically calibrated using the known joint null distribution. Simulate 100 candidate test statistics, 50,000 replications per correlation and hypothesis configuration, and five true signals with a standardized mean shift of 3 when evaluating power. FWER measures any false rejection; power measures the fraction of true signals detected.

### 4. Estimated dependence

Real researchers rarely know the true correlation. The plug-in benchmark estimates a single equicorrelation parameter from an independent simulated calibration history of length 10, 30 or 252. In the Gaussian model the common and residual covariance eigenvalues are a = 1+(N-1)rho and b = 1-rho. Their sample estimates have independent scaled chi-square distributions after demeaning. The estimator is (a_hat-b_hat)/(a_hat+(N-1)b_hat), clipped to [0,1]. The simulation draws these sufficient statistics directly, with a fresh calibration estimate for every evaluation trial.

The plug-in Max-T threshold uses a 101-point grid, interpolated in residual standard deviation to improve accuracy near perfect dependence. The oracle, plug-in and Bonferroni methods use paired evaluation draws independent of calibration. Results use 20,000 trials per correlation/history combination, 100 strategies, five nonzero mean shifts of 3, and seed 20261217.

Selected results at true correlation 0.90 (percent):

| History | Method | Global FWER | Partial-null FWER | Marginal power |
| ---: | --- | ---: | ---: | ---: |
| 10 | Bonferroni | 0.40 | 0.40 | 38.29 |
| 10 | Oracle | 4.89 | 4.83 | 73.36 |
| 10 | Plug-in | 4.67 | 4.59 | 71.79 |
| 30 | Plug-in | 4.82 | 4.75 | 73.23 |
| 252 | Plug-in | 4.70 | 4.64 | 73.39 |

Under this correctly specified model, estimating dependence preserves much of the oracle's power. The CSV also reports correlation-estimator bias via its mean, RMSE, and marginal Monte Carlo standard error for global FWER. Some estimated FWER values exceed 5% slightly; simulation results do not prove finite-sample error control. Error estimates refer to independent evaluation trials, not the correlated signals within each trial.

### 5. Heavy-tailed daily returns

Move from simulated test statistics to simulated daily returns. For each day, draw an equicorrelated Gaussian vector and multiply it by a shared scale sqrt((df-2)/Q), where Q independently follows chi-square(df). For df > 2, each innovation has unit variance; cross-sectional Pearson correlation remains rho. The common scale creates dependence in extremes even at rho = 0. Gaussian innovations are the df = infinity limit. Days remain independent.

The evaluation compares Gaussian Bonferroni and Gaussian Max-Z (known unit variance), Student-t Bonferroni (sample standard deviations and a reference t distribution with days-1 degrees of freedom), and two simulation-calibrated oracle thresholds using the maximum Z and Studentized statistics. The ordinary Student-t reference is exact under Gaussian daily returns, not under arbitrary heavy tails.

Each of 12 configurations uses 50 strategies, 10,000 independent calibration trials and 10,000 evaluation trials, 21 or 63 days, rho = 0 or .9, and df = infinity, 5 or 3. Alternatives shift five daily means by 3/sqrt(days), yielding a standardized Z mean shift of 3. The calibration and evaluation streams are independent; alternative and null evaluation use paired innovations. For m calibration maxima, the cutoff is their ceil((m+1)*(1-alpha))-th order statistic, giving unconditional global-null error control under exchangeability with a future draw (strict exceedance). This is an oracle with access to the correct data-generating process, rather than an estimated market model.

Selected results (21 days, zero Pearson correlation, percent):

| Distribution | Gaussian Max-Z FWER | Calibrated Max-T FWER | Calibrated Max-T power |
| --- | ---: | ---: | ---: |
| Gaussian | 5.18 | 4.83 | 33.41 |
| t(5) | 6.67 | 5.42 | 43.44 |
| t(3) | 8.16 | 4.52 | 58.23 |

At df=3, Studentized simulation calibration retains more marginal power than the other tested methods in this configuration. At rho=.9, Gaussian Max-Z is not consistently anti-conservative; the interaction between correlation and tail behavior matters. The full [heavy_tail_results.csv](heavy_tail_results.csv) contains 60 rows, including the critical value, global and partial-null FWER, per-signal power and Monte Carlo errors. Standard errors are conditional on the realized calibration threshold; they do not capture variability across repeated calibration samples. These findings are simulations, not trading performance.

## Limitations and next milestones

- Existing experiments use equicorrelated simulated returns or test statistics, not empirical strategy P&L or estimated full covariance matrices. The heavy-tail experiment uses known unit variance for Z methods and estimated sample variance for Studentized methods.
- Investigate robustness to heterogeneous correlations, misspecification and stationary AR(1) returns. Heavy-tail calibration currently assumes access to the true return generator.
- Extend raw-return tests to serially dependent returns, estimated calibration parameters and empirical P&L.
- Implement the Deflated Sharpe Ratio and combinatorially symmetric cross-validation for probability of backtest overfitting, evaluating each against its intended statistical target.
- Conduct chronological holdout experiments on public financial data; record data provenance, sample sizes, uncertainty and transaction costs where applicable.

## References

- Bailey & Lopez de Prado (2014), [The Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551).
- Bailey et al., [The Probability of Backtest Overfitting](https://escholarship.org/uc/item/4w1110bb).
