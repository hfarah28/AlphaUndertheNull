# Alpha Under the Null

An empirical study of false discoveries and statistical power in quantitative strategy selection under dependent trials.

## Research question

How do dependence, heavy tails and serial correlation affect the calibration and power of multiple-testing corrections? This completed simulation and empirical study is inspired by research on backtest overfitting, not a claim of original academic discovery or a live trading strategy. Read the [final research report](RESEARCH.md).

## Reproduce the experiments

Tested with NumPy 2.3.5 and SciPy 1.17.0. In a Python 3.12+ virtual environment:

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
python baseline.py
python correlated.py
python multiple_testing.py
python estimated_dependence.py > reproduced_results.csv
python heavy_tails.py > reproduced_heavy_tail_results.csv
python serial_dependence.py > reproduced_serial_results.csv
python deflated_sharpe.py > reproduced_dsr_results.csv
python backtest_overfitting.py > reproduced_pbo_results.csv
python studentized_bootstrap.py --output bootstrap_smoke
python -m unittest -v
```

All 76 regression tests passed locally on December 27, 2026. Random seeds are fixed in each experiment. The stored [estimated_results.csv](estimated_results.csv) contains the full 27-row estimation experiment; small numerical differences across platforms are possible.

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

### 6. Serially dependent daily returns

Use stationary Gaussian AR(1) processes with a shared autoregressive coefficient phi and unit marginal variance. The initial vector is drawn from its stationary Gaussian distribution; subsequent innovations have covariance (1-phi^2) times the equicorrelation matrix. For T observations, the exact variance of sqrt(T) times the sample mean is V_T = 1 + 2 sum_{k=1}^{T-1} (1-k/T) phi^k. Effective sample size for the mean is T/V_T (which may exceed T with negative autocorrelation).

Compare naive known-marginal-variance Bonferroni and Gaussian Max-Z thresholds (ignoring serial correlation), Bartlett-weighted Newey-West estimates with six lags paired with Bonferroni and Gaussian maximum thresholds, an oracle using the exact AR(1) variance and known cross-strategy correlation, and two joint circular block bootstraps. Blocks of 7 or 21 days are resampled synchronously across strategies after centering; the bootstrap computes the maximum of the resampled means divided by the original HAC scale. This is a fixed-scale approximation, not a fully re-studentized bootstrap. Longer blocks reduce the number of effectively resampled blocks.

Each of eight settings uses 20 strategies, 2,000 independent outer trials and 199 resamples per bootstrap method per trial. Cross-correlation is .5, T is 63 or 126 and phi is -.3, 0, .3 or .6. Alternatives shift three daily means by 3/sqrt(T), keeping the standardized naive numerator shift fixed; the oracle-standardized shift consequently decreases as positive autocorrelation rises. The seed is 20261217. Paired null and alternative paths share centered residuals, HAC scales and bootstrap cutoffs.

Selected global-null FWER results (percent, T=126):

| phi | Naive Max-Z | HAC Max | Block 7 | Block 21 | Oracle Max-Z |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -.3 | .35 | 7.00 | 7.45 | 11.95 | 5.25 |
| 0 | 5.00 | 7.85 | 8.15 | 12.05 | 5.00 |
| .3 | 20.95 | 11.55 | 11.80 | 13.80 | 4.65 |
| .6 | 47.90 | 18.45 | 19.35 | 17.80 | 4.40 |

At phi=.6, 126 observations imply effective sample size of approximately 32. Naive inference substantially over-rejects. The selected finite-sample HAC and fixed-scale bootstrap procedures improve on naive inference in that regime but remain anti-conservative; their higher apparent power cannot be compared fairly against the oracle without accounting for mismatched size. This is a negative result about these implementations and parameter settings, not a universal indictment of HAC or block bootstrap methods. The oracle uses parameters unavailable in practice. The [serial_results.csv](serial_results.csv) reports 56 rows including partial-null FWER, marginal power, effective sample sizes and outer-trial Monte Carlo standard errors. A zero empirical standard error when no rejections occur is not proof that the underlying probability is zero.

### 7. Deflated Sharpe Ratio (DSR)

Replicate Bailey and Lopez de Prado (2014), equations 1 and 2 and appendix 3. For the selected strategy, compute the sample mean divided by sample standard deviation, skewness and Pearson kurtosis from centered standardized returns. All inference uses per-observation Sharpe ratios; sqrt(252) annualization is reported only as a descriptive diagnostic under independent daily returns. The probabilistic Sharpe ratio (PSR) uses the normal CDF of (SR - benchmark)*sqrt(T-1)/sqrt(1-skew*SR+(kurtosis-1)*SR^2/4).

DSR sets the benchmark to the across-candidate sample standard deviation of Sharpe estimates times the expected maximum of independent standard normal draws, using the paper's Euler-Mascheroni weighted normal quantile approximation. At N=1 use the exact expectation zero; for fractional N between 1 and 2 interpolate linearly. The latter is an explicit numerical extension, not part of the paper's large-N approximation. Compare full candidate count M with the heuristic effective count rho_hat+(1-rho_hat)*M; rho_hat is the clipped mean off-diagonal Pearson correlation of the daily return sample. DSR scores are approximate confidence measures against the expected-maximum benchmark, not posterior probabilities or exact FWER-adjusted p-values.

The experiment selects the highest observed Sharpe from 20 or 100 strategies, using 63 or 126 iid daily observations, Gaussian or standardized shared-scale t(5) innovations, and Pearson correlation 0 or .9. Each of 16 settings uses 3,000 independent calibration and 3,000 evaluation paths (seed 20261218). Paired sparse alternatives add mean 3/sqrt(T) to two candidates. The oracle threshold is an independently calibrated 95th-percentile order statistic of the maximum sample Sharpe under the known global-null generator. Report acceptance of the winner, false acceptance (winner is null), and true acceptance (winner is one of the shifted strategies); the latter is not per-signal power. The PSR and DSR decision rule is score >= .95.

Selected global-null results (100 candidates, 126 Gaussian observations, percent):

| Method | rho = 0 | rho = .9 |
| --- | ---: | ---: |
| PSR | 99.17 | 18.37 |
| DSR, all trials | .07 | 4.23 |
| DSR, effective trials | .07 | 7.70 |
| Oracle maximum Sharpe | 4.93 | 5.40 |

Under independent trials the average selected annualized Sharpe is 3.59, despite every true Sharpe being zero. In the paired alternative, correct winner acceptance is 13.00% for full-count DSR and 60.43% for the oracle at rho=0. With rho=.9 the effective-count correction improves correct acceptance over full-count DSR (74.17% vs 57.03%) but increases null acceptance beyond 5%. This illustrates the differences between expected-maximum deflation and quantile calibration; it does not establish a universal ranking. The across-candidate variance is estimated within each search, and common correlation can reduce observed cross-sectional dispersion. Results depend on these implementation choices. The oracle is idealized and its reported Monte Carlo errors are conditional on the realized calibration sample.

The full [dsr_results.csv](dsr_results.csv) contains 128 rows. The implementation assumes iid daily returns and does not correct serial dependence; applying its formula to AR(1) returns would require additional treatment.

### 8. Probability of backtest overfitting (PBO)

Replicate Bailey, Borwein, Lopez de Prado and Zhu (2017), section 2. Combinatorially symmetric cross-validation (CSCV) partitions a fixed matrix of candidate returns into an even number S of contiguous, equal-length blocks, enumerates all binomial(S,S/2) training combinations, and uses the complement as the test sample. Both orientations are included. The implementation computes sample Sharpe from within-block sums and squared sums, then ranks the in-sample winner out-of-sample. Rank 1 is worst; ties use average OOS rank and the first IS maximizer. The relative rank is rank/(N+1), the logit is log(rank/(N+1-rank)), and PBO is the share of logits <=0. An exact median tie is counted as overfitting by this convention. Degenerate split variances and nonfinite returns are rejected. These are fixed strategy paths, not models refitted within each partition.

The experiment simulates 500 independent 240-day Gaussian histories per combination of 20 or 100 candidates and cross-strategy correlation 0 or .9 (seed 20261219). Paired scenarios use the same innovations: null (all daily means zero), persistent (two candidates receive mean 3/sqrt(120) throughout), and reversal (those two candidates receive that shift for 120 days and its negative thereafter). Two block counts, 8 and 10, give 70 and 252 splits each. A chronological comparator selects the best first-half strategy and ranks it on the second half. The CSV reports mean PBO, probability of negative OOS sample Sharpe, descriptive annualized IS and OOS Sharpe, shifted-candidate selection frequency (zero by convention under the null), chronological analogues, Monte Carlo standard errors across independent histories, and the 10th, 50th and 90th percentiles of history-level PBO. Overlapping partitions are not treated as independent observations. sqrt(252) annualization is descriptive, particularly in the reversal regime.

Selected findings (100 candidates, 10 blocks; percent):

| Regime | PBO, rho=0 | PBO, rho=.9 | Chronological below-median, rho=0 | Chronological below-median, rho=.9 |
| --- | ---: | ---: | ---: | ---: |
| Null | 50.71 | 50.63 | 52.00 | 51.80 |
| Persistent | 6.71 | 0.00 | 6.20 | 0.00 |
| Reversal | 53.38 | 64.04 | 93.60 | 100.00 |

Under iid null returns with exchangeable candidates and even N, the selected winner's OOS rank is uniform in expectation, so PBO is approximately 50% even though every strategy lacks true alpha. PBO is not a probability that a selected strategy has zero population Sharpe or that it loses money. For the independent reversal regime, the mean chronological winning annualized Sharpe falls from 5.31 IS to -3.88 OOS, while CSCV mixes regimes across partitions. The two protocols answer different questions; chronological tests remain essential under nonstationarity. These simulations use artificial strong signals and a deterministic midpoint break, not evidence of real trading profitability. A zero observed rate or standard error is not a guarantee of zero probability.

The full [pbo_results.csv](pbo_results.csv) contains 24 rows. Seven new tests verify direct enumeration, complement symmetry, tie orientation, batch consistency, signal ranking and input checks.

### 9. Re-studentized bootstrap calibration

The next research checkpoint compares the original fixed-HAC-scale circular block bootstrap with a fully re-studentized version. Both methods use the same centered return paths, shared circular time indices and six Bartlett HAC lags. In the latter, the HAC scale is recalculated for each resampled path. A zero-padded rolling-sum identity computes the Bartlett variance; regression tests compare it against the direct lag formula and the existing fixed-scale cutoff, including wraparound. Degenerate HAC scales raise an error instead of silently substituting a tiny denominator.

The prespecified design crosses Gaussian and standardized common-scale t(5) innovations, AR coefficients 0 and .3, and uniform correlation .5 versus four groups of five strategies with within-group correlation .7 and between-group correlation .1. Generate 252 observations for 20 strategies after 500 burn-in steps. A paired alternative shifts three candidate daily means by 2/sqrt(252). Compare fixed-scale and re-studentized maxima with HAC Bonferroni and independently simulated null HAC maximum-statistic calibration. The primary block length is 7; 21 is sensitivity. Report global and partial-null FWER, any-true-signal detection, per-signal power, Wilson intervals for binary metrics and outer-path power standard error. The paired percentile interval resamples matched outer paths within each cell to estimate change in average absolute FWER deviation from 5%; it is exploratory, particularly near the nonsmooth absolute-error boundary.

**Preliminary smoke test only:** seed 20261221, 100 independent paths per cell, 99 bootstrap draws per method and path (shared between fixed/re-studentized), and 2,000 independent oracle calibration paths per cell. For seven-day blocks, the average absolute error is reduced by 2.00 percentage points (exploratory paired percentile interval -3.13 to -0.25 pp). In both clustered autocorrelated cells the re-studentized FWER remains 10%. The procedure is not yet validated for empirical inference. The observed improvement is accompanied by lower power. See [summary](bootstrap_smoke_summary.csv) and [run metadata](bootstrap_smoke_metadata.json).

Full confirmatory simulation protocol: 2,000 paths and 999 bootstrap draws per setting, with 10,000 independent oracle calibration paths. Run separately:

```sh
python studentized_bootstrap.py --full --output bootstrap_full
```

The full experiment is now executable as eight independent deterministic cells. Run all cells locally with restart at completed-cell boundaries, or run an individual cell by index and aggregate once all eight shards exist:

```sh
python confirmatory_runner.py --output bootstrap_full --all
# Alternatively, repeat for each index 0 through 7:
python confirmatory_runner.py --output bootstrap_full --cell 0
python confirmatory_runner.py --output bootstrap_full --aggregate
```

The [GitHub Actions workflow](.github/workflows/bootstrap-confirmatory.yml) runs the eight full cells in parallel and uploads paired path-level outcomes, summary CSV and metadata as workflow artifacts. Shards carry the fixed configuration, source SHA-256 fingerprints, NumPy/SciPy versions, cell index and runtime. Aggregation rejects missing, incompatible or malformed shards; the reported runtime is summed per-cell elapsed time, not parallel wall time. A smaller eight-cell regression comparison against the original implementation produced byte-identical summary CSVs and identical paired error intervals. **Full confirmatory results (23 December 2026).** All eight simulation cells and the aggregation job completed successfully in [workflow run 51235321746](https://github.com/hfarah28/AlphaUndertheNull/actions/runs/51235321746), using source commit `a7934ed3e1e8cb772587e7d35d978ce1e5f5ff0b`. Independently re-aggregated all eight archived shards with the pinned source and NumPy/SciPy versions; both output files matched the workflow artifact byte for byte. The archive SHA-256 was `5a6e470567c4a6de93b4a248468709f1cbd8cf719ef500df4be040241161be51`. Summed cell runtime was 2,734.22 seconds (not parallel wall time). The original seed and parameters were unchanged; the smoke and full experiments are not independent replications.

Primary seven-day block results: global-null FWER (%) across the eight fixed configurations.

| Innovations | AR coefficient | Dependence | Fixed | Re-studentized | HAC Bonferroni | Oracle |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Gaussian | 0 | Uniform | 7.65 | 5.90 | 5.55 | 5.40 |
| Gaussian | 0 | Clustered | 8.40 | 5.85 | 6.10 | 5.90 |
| Gaussian | .3 | Uniform | 8.90 | 5.15 | 6.40 | 4.45 |
| Gaussian | .3 | Clustered | 10.00 | 5.95 | 7.80 | 5.45 |
| t(5) | 0 | Uniform | 6.70 | 5.65 | 4.90 | 4.95 |
| t(5) | 0 | Clustered | 6.40 | 4.95 | 4.80 | 4.45 |
| t(5) | .3 | Uniform | 9.70 | 5.80 | 7.00 | 5.20 |
| t(5) | .3 | Clustered | 9.35 | 5.15 | 7.20 | 4.95 |

Equal-weight averages over configurations and prespecified size criterion:

| Block | Mean absolute error, fixed (pp) | Mean absolute error, re-studentized (pp) | Paired difference, 95% percentile interval (pp) | Fixed / re-studentized cells >7% |
| ---: | ---: | ---: | --- | --- |
| 7 (primary) | 3.3875 | 0.5625 | -2.825 [-3.019, -2.338] | 6 / 0 |
| 21 (sensitivity) | 4.2125 | 0.99375 | -3.219 [-3.456, -2.838] | 8 / 0 |

Both comparisons satisfy the planned criterion (upper paired interval endpoint below zero); no re-studentized cell exceeds 7% by point estimate. The relative reduction in mean absolute calibration error is 83.4% for seven-day blocks. Seven-day average per-signal power is 22.19% fixed versus 17.47% re-studentized, compared with 16.68% for the oracle; the latter has access to the known generator. The largest re-studentized partial-null FWER point estimate is 5.50% for seven-day blocks. Apparent power advantages of oversized tests are not necessarily genuine improvements. These finite-sample findings do not demonstrate exact 5% control, uniform validity, or optimal power: individual Wilson intervals may cross the 7% threshold, the paired percentile interval is approximate near the nonsmooth absolute-error target, and empirical market returns need not match these eight generators. Compare the 21-day result as sensitivity rather than selecting block length by observed results.

Permanent evidence: [full summary](bootstrap_full_summary.csv), [run metadata](bootstrap_full_metadata.json), and [paired rejection indicators](bootstrap_full_paired.csv). The latter contains exact ordered 2,000-bit global-null indicator vectors for both methods within each cell/block, packed big-endian and represented as hex. Reproduce the archived FWER estimates and the two paired intervals without repeating the expensive simulation:

```sh
python bootstrap_audit.py
```

The audit uses the archived ordered binary indicators; power and the other outcomes are recorded in the original summary and can be regenerated by rerunning the full simulation. The temporary workflow archive contains all four path-level metrics. The next empirical milestone should keep seven days as primary, 21 as sensitivity, and describe market-data inference as conditional/exploratory given simulation limitations.

### 10. Empirical industry momentum (development only)

[Research protocol](industry_momentum_protocol.md), committed before the historical return values were loaded, defines 20 long-only rules: five lookbacks (63, 126, 189, 252, 378 sessions), two skip lengths (0, 21), and two breadths (top three, top five industries). The source is Kenneth R. French's [10 Industry Portfolios, daily value-weighted returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_10_ind_port.html). The December 24, 2026 retrieval used the October 2026 CRSP vintage; the ZIP SHA-256 and exact date boundaries are in [metadata](industry_development_metadata.json). Only 1988–2004 observations were parsed, with 1988–1989 signal warm-up and 3,784 trading sessions in the 1990–2004 development period. Later periods have not been analyzed in this experiment. The complete daily return archive is not redistributed.

The backtest ranks compounded returns at the last session of each month, trades at the next session's close, and lets existing positions earn that session's return. Positions drift between rebalances. The benchmark equal-weights all ten industries on the same schedule. Both portfolios start in cash, pay 10 bps per unit of L1 weight change from drifted pre-trade weights (including entry), and allocate the remaining wealth to the target weights. Sensitivity costs are 0, 5 and 25 bps. These are research portfolio returns, not directly tradable instruments; the modeled cost does not include underlying portfolio constituent turnover, variable spreads, market impact, or taxes.

Development results (annualized arithmetic active mean, not compound return or factor-adjusted alpha):

| Cost (bps per unit L1 turnover) | Positive rules / 20 | Median active mean (%) | Highest active mean (%) |
| ---: | ---: | ---: | ---: |
| 0 | 16 | 1.03 | 3.45 |
| 5 | 15 | 0.77 | 3.26 |
| 10 (primary) | 15 | 0.57 | 3.06 |
| 25 | 10 | -0.10 | 2.46 |

The largest development active mean at 10 bps belongs to the 252-session, no-skip, top-three rule; its annualized tracking error is 7.72% and information ratio is 0.396. This is a descriptive in-sample maximum, **not** the prespecified frozen winner (which will be selected by HAC t-statistic on 1990–2015). It does not constitute evidence of alpha or corrected statistical significance. Do not change the frozen rule grid or cost based on these observations.

All 80 rule/cost combinations are reported in [development summary](industry_development_summary.csv). Eight new deterministic tests cover the grid, skipped sessions, future-return perturbation, tie ordering, initial entry, old-position execution-day P&L, drifted costs, source-section selection and missing values. To reproduce the development experiment, download the archive from the source and keep it local:

```sh
python industry_momentum.py 10_Industry_Portfolios_daily_CSV.zip --output development --retrieved YYYY-MM-DD
python -m unittest -v test_industry_momentum
```

Compare the archive checksum against the recorded vintage before interpreting differences; the library reconstructs historical returns as its source data change. The next step is chronological annual selection in 2005–2015, joint search-adjusted discovery inference, and then the separately reserved 2016–2025 evaluation. The development table is not a recommendation to trade.

### 11. Walk-forward validation and search-adjusted discovery

The archive checksum matches the frozen October 2026 CRSP vintage. The discovery script parses returns only through 2015-12-31. Within the 1990–2015 discovery sample (6,553 sessions), run each of the 20 fixed rules continuously from the start of 1990. At each January from 2005 to 2015, select the highest six-lag Bartlett HAC t-statistic on fixed-path net active returns through the previous December, with ties by rule ID. Annual validation is a separately funded portfolio: both the switching portfolio and benchmark begin in cash on the first 2005 close (including entry costs) and carry their positions thereafter. Monthly target schedules are combined by year and passed through the actual drift-aware execution engine; no returns are spliced. Cost sensitivities retain primary 10-bps choices rather than reselecting.

All 11 selections were L252_S00_K5 (252 sessions, zero skip, top five). The chronological 2005–2015 results at 10 bps were +2.0792% annualized arithmetic active mean, 4.8688% annual tracking error, 0.4270 information ratio and 1.2807 relative wealth over 2,769 sessions. Annual selection stability is descriptive, not proof of robustness. Cost sensitivity (same choices):

| Cost (bps per unit L1 turnover) | Annualized active mean (%) | Relative wealth |
| ---: | ---: | ---: |
| 0 | 2.37 | 1.3222 |
| 5 | 2.22 | 1.3013 |
| 10 (primary) | 2.08 | 1.2807 |
| 25 | 1.64 | 1.2208 |

The primary discovery test jointly resamples all 20 centered active-return columns using shared circular blocks. Each draw recalculates its own six-lag Bartlett HAC scale, and the block sequence is truncated to 6,553 observations. Use 9,999 draws per block length (7 primary, 21 sensitivity), fixed seed 20261224 with two child streams. One-sided max-T p-values count bootstrap maxima at least as large as the observed statistic, with plus-one correction. The rule with highest observed HAC t-statistic is frozen, irrespective of significance.

| Frozen winner | Annual active mean | HAC t | Unadjusted normal p | Adjusted p (7 days) | Adjusted p (21 days) |
| --- | ---: | ---: | ---: | ---: | ---: |
| L252_S00_K5 | 2.1580% | 2.1419 | .0161 | .1103 | .1078 |

**The prespecified discovery criterion fails.** Only one of 20 rules has an unadjusted normal p-value below .05; none meets the .05 search-adjusted threshold under either block length. This illustrates selection bias in empirical data rather than merely synthetic null simulations. Nonrejection does not prove zero population excess return. The correction is exploratory: the simulated calibration used different sample lengths and return generators, and historical data are revised. The combined primary research success criterion cannot be met regardless of the eventual reserved-period result; evaluate the frozen rule anyway to document external validity, without altering the threshold or selecting another candidate.

[All annual validation and sensitivity results](industry_walk_forward.csv), [all discovery results](industry_discovery_summary.csv), and [frozen winner and run parameters](industry_discovery_metadata.json) are committed. Six new discovery tests and eight existing empirical tests passed. Additionally, all 21 fixed paths (including benchmark) match exactly through 2004 when computed on the truncated development panel versus the longer discovery panel, including gross/net returns, weights and turnover. No return observations from 2016–2025 were parsed for this analysis.

```sh
python industry_discovery.py 10_Industry_Portfolios_daily_CSV.zip --output discovery
python -m unittest -v test_industry_momentum test_industry_discovery
```

The reserved-period evaluation remains separate. No investment or factor-adjusted alpha claim is made.

### 12. Reserved historical evaluation (2016–2025)

The frozen rule L252_S00_K5 alone is evaluated on 2,514 trading sessions from 2016 through 2025. The source archive matches the October 2026 CRSP discovery vintage exactly; the code checks the committed discovery record and reproduces its HAC statistic on the pre-2016 prefix. Both paths run continuously from 1990 and are sliced at 2016 without liquidation or reset. No other rule is evaluated on the reserved sample.

The one-sided HAC test uses six Bartlett lags and a normal reference. The one-sided 95% basic lower bound is the observed active mean minus the 95th-percentile mean of centered, jointly resampled strategy/benchmark daily differences. Use 9,999 joint circular draws per block length, fixed seed sequence [20261224, 2016] and independently spawned streams for 7 (primary) and 21 (sensitivity) days. The implementation and tests were committed before parsing the reserved returns.

| Cost (bps per unit L1 turnover) | Annualized active mean (%) | Relative wealth | HAC p | Lower 95% bound, 7 days (%) | Lower 95% bound, 21 days (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | .9987 | 1.0883 | .2989 | -2.0892 | -2.1257 |
| 5 | .8475 | 1.0721 | .3273 | -2.2456 | -2.2754 |
| 10 (primary) | .6964 | 1.0560 | .3566 | -2.3983 | -2.4282 |
| 25 | .2429 | 1.0093 | .4491 | -2.8569 | -2.8887 |

Primary annual tracking error is 5.8741%, information ratio .1186, HAC t-statistic .3675 and annual L1 turnover 3.3734. The reserved-period active mean is positive but smaller than in discovery; this descriptive change is not a formal structural-break test. **Neither the discovery significance criterion nor the reserved lower-bound criterion was met.** We therefore do not claim persistent positive expected active return or factor-adjusted alpha.

See [all held-out metrics](industry_holdout_summary.csv), [annual results](industry_holdout_annual.csv), and [run provenance and decision flags](industry_holdout_metadata.json). Run:

```sh
python industry_holdout.py 10_Industry_Portfolios_daily_CSV.zip --output holdout
python -m unittest -v
```

All 76 regression tests passed locally. The research project is complete as specified, and the [final research report](RESEARCH.md) describes the methods, results, limitations and reproducibility steps. The historical reserved period is not a forward live test and prior exposure cannot be ruled out.

## Limitations and possible future research

- Simulation experiments use equicorrelated or clustered dependence. The initial empirical study uses historical industry research portfolio returns, not realized live strategy P&L. The heavy-tail experiment uses known unit variance for Z methods and estimated sample variance for Studentized methods.
- Investigate heterogeneous correlations, misspecification and joint heavy-tail/serial-dependence settings. Heavy-tail calibration currently assumes access to the true return generator.
- The full paired re-studentization simulation and prespecified industry-momentum study are complete. Further work could investigate lag/block-length and estimated-dependence sensitivity. Current serial-dependence experiment fixes cross-strategy correlation at .5 and uses Gaussian innovations.
- Extend DSR to dependent observations and alternative effective-trial estimators; investigate CSCV under serial dependence and heterogeneous regime shifts. Fixed-path CSCV does not replace walk-forward model fitting or an untouched chronological holdout.
- Prospectively collect unseen data or evaluate a genuinely distinct universe under a new protocol; the historical reserved evaluation is complete and should not be reused for tuning.

## References

- Newey & West (1987), heteroskedasticity and autocorrelation consistent covariance estimation. [Working paper](https://www.nber.org/papers/t0055).

- Bailey & Lopez de Prado (2014), [The Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) ([author's paper, equations 1-2 and appendix 3](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)).
- Bailey et al., [The Probability of Backtest Overfitting](https://scholarworks.wmich.edu/math_pubs/42/) (2017), DOI 10.21314/JCF.2016.322.
