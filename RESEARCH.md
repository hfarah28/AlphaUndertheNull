# Alpha Under the Null: Dependence, Multiple Testing, and the Limits of Industry Momentum Discovery

**Research report — December 27, 2026**  
**Project:** [AlphaUnderTheNull](https://github.com/hfarah28/AlphaUndertheNull)  
**Status:** independent portfolio research; not peer reviewed. Computational implementation and manuscript preparation were AI-assisted. The report documents the repository's actual experiments, not institutional endorsement or an original theoretical breakthrough.

## Abstract

Search over strategies inflates the chance of mistaking sampling noise for predictable return. We examine the calibration of simultaneous one-sided tests under correlated, heavy-tailed and serially dependent returns, then apply the method to a historical industry-momentum search. In a fixed eight-cell Monte Carlo experiment (16,000 evaluation paths, 999 joint circular block resamples per path and block length), recalculating the Bartlett long-run variance inside each resample reduced mean absolute family-wise error deviation from 5% from 3.3875 to 0.5625 percentage points for seven-day blocks. This improvement was accompanied by lower measured power. In an empirical search over 20 long-only rules on ten US industry portfolios, the highest observed HAC statistic on 1990–2015 data was 2.1419, with nominal one-sided Gaussian p = .0161 and search-adjusted p = .1103. A frozen rule evaluated continuously over 2016–2025 produced a positive annualized arithmetic active mean of .6964%, but its one-sided 95% paired bootstrap lower bound was -2.3983%. Neither prespecified discovery nor reserved-period success criterion was met. The results illustrate the distinction between backtest performance and evidence of persistent positive expected active return.

**Keywords:** multiple testing; max-T; block bootstrap; studentization; backtest overfitting; momentum; HAC; reproducibility.

## 1. Research question and design

Can dependence-aware simultaneous inference distinguish signal from selection noise in a family of quantitative strategy returns? We separate the investigation into three parts:

1. Controlled simulation of false rejection and power under known null and sparse-alternative generators.
2. A prespecified empirical search and chronological walk-forward validation, with transaction costs and delayed execution.
3. A reserved historical evaluation of exactly one frozen rule.

The relevant null for empirical rule j is that its population mean daily **active** return is nonpositive. The benchmark is a monthly equal-weight portfolio of ten industry research portfolios. Active return is not factor-adjusted alpha, and these underlying portfolios are not directly executable securities.

The multiple-comparison problem is not unique to this study. White (2000) addresses predictive superiority after model searches; Bailey and López de Prado (2014) examine selection and nonnormality in Sharpe ratio inference; Bailey et al. (2017) study backtest overfitting using combinatorial partitions. Our study is a reproducible implementation and finite-sample comparison, not a claim to invent these methods.

## 2. Statistical methods

### 2.1 Selection and family-wise error

For M independent level-alpha tests under the global null,

$$
\Pr(\text{at least one false rejection})=1-(1-\alpha)^M.
$$

For M = 20 and alpha = .05 this is 64.15%. Positive dependence can lower that probability; it does not generally eliminate multiplicity. Family-wise error rate (FWER) is distinct from the expected fraction of false discoveries. For sparse alternatives we separately record partial-null FWER and per-signal power.

For a one-factor Gaussian null, $Z_j=\sqrt{\rho}U+\sqrt{1-\rho}\epsilon_j$, where all latent normals are independent. Conditional integration gives

$$
\Pr\!\left(\max_j Z_j\le c\right)
=\int_{-\infty}^{\infty}\phi(u)
\Phi\!\left(\frac{c-\sqrt{\rho}u}{\sqrt{1-\rho}}\right)^Mdu,
$$

for $0\le\rho<1$; perfect correlation is handled separately. This supplies an idealized known-generator reference for the earlier simulation experiments.

### 2.2 HAC mean statistics

Given active-return column $x_{tj}$, let $\bar x_j=T^{-1}\sum_t x_{tj}$ and

$$
\widehat{\gamma}_{j,k}=\frac1T
\sum_{t=k+1}^{T}(x_{tj}-\bar x_j)(x_{t-k,j}-\bar x_j).
$$

With L = 6 Bartlett lags, use the Newey–West-type long-run variance (Newey and West, 1987)

$$
\widehat v_j=\widehat\gamma_{j,0}
+2\sum_{k=1}^L\left(1-\frac{k}{L+1}\right)\widehat\gamma_{j,k},
\qquad
t_j=\frac{\sqrt T\,\bar x_j}{\sqrt{\widehat v_j}}.
$$

The implementation calculates the equivalent zero-padded rolling-sum variance, and rejects degenerate scales rather than silently imposing a floor. Six lags are a fixed finite-sample convention, not a claim of consistency for arbitrary dependence.

### 2.3 Joint circular max-T bootstrap

Center each column once at its sample mean. For a block length b, draw ceil(T/b) independent uniform starting indices on the circular sample, concatenate consecutive length-b blocks and truncate to T observations. Use the same time indices for every column. On draw q, recompute the HAC scale from the resampled path and calculate

$$
M_q^*=\max_j\frac{\sqrt T\,\bar x_{jq}^*}{\sqrt{\widehat v_{jq}^*}}.
$$

The fixed-scale comparison instead uses the original $\widehat v_j$ in every resample. For B draws, the one-sided adjusted p-value is

$$
\widehat p_j=\frac{1+\sum_{q=1}^B\mathbf1\{M_q^*\ge t_j\}}{B+1}.
$$

The plus-one convention prevents zero Monte Carlo p-values; it does not establish exact finite-sample size for dependent time series. Centering imposes the boundary null. Joint resampling retains dependence within each block and between strategy columns, but breaks relationships across independently drawn block boundaries.

## 3. Simulation results

Earlier experiments provide context: independent null statistics, estimated equicorrelation, heavy-tailed returns, serial correlation, Deflated Sharpe Ratio (DSR), and probability of backtest overfitting (PBO). See the detailed [experiment log](README.md#experiments). Selected observations include:

- For 126 Gaussian observations and AR(1) coefficient .6, naive Max-Z rejected the global null 47.90% of the time; the fixed seven-day HAC block method rejected 19.35%. The known-generator reference rejected 4.40%.
- With 100 independent Gaussian candidates and 126 observations, the selected mean annualized sample Sharpe was 3.59 despite zero true Sharpe for every candidate.
- In the independent deterministic-reversal setting, CSCV PBO was 53.38%, whereas a chronological first-half selection finished below median in the second half 93.60% of the time. Mixing regimes in partitions answers a different question from forward forecasting.

These are specific simulation results, not general rankings of methods.

### 3.1 Confirmatory studentization experiment

The prespecified full design ([results](bootstrap_full_summary.csv), [metadata](bootstrap_full_metadata.json)) crosses two marginal innovation distributions (Gaussian and standardized common-scale Student-t with five degrees of freedom), two AR coefficients (0 and .3), and two cross-strategy dependence structures (uniform .5 or within-group .7/between-group .1, four groups of five).

For each cell use 252 observations after a 500-step burn-in, 20 strategy columns, 2,000 independent outer paths, 999 bootstrap draws per path for each of two block lengths and 10,000 independent calibration paths for the known-generator reference. The sparse alternative shifts three column means by $2/\sqrt{252}$, holding centered innovations fixed. Seed 20261221. The smoke run and full run reused the seed and are not independent replications.

| Innovations | AR | Dependence | Fixed FWER (%) | Re-studentized FWER (%) |
|---|---:|---|---:|---:|
| Gaussian | 0 | Uniform | 7.65 | 5.90 |
| Gaussian | 0 | Clustered | 8.40 | 5.85 |
| Gaussian | .3 | Uniform | 8.90 | 5.15 |
| Gaussian | .3 | Clustered | 10.00 | 5.95 |
| t(5) | 0 | Uniform | 6.70 | 5.65 |
| t(5) | 0 | Clustered | 6.40 | 4.95 |
| t(5) | .3 | Uniform | 9.70 | 5.80 |
| t(5) | .3 | Clustered | 9.35 | 5.15 |

Table 1. Primary seven-day block, global-null rejection estimates.

| Block | Fixed absolute error (pp) | Re-studentized absolute error (pp) | Paired change, 95% percentile interval (pp) | Cells over 7%, fixed / re-studentized |
|---:|---:|---:|---|---:|
| 7 | 3.3875 | .5625 | -2.825 [-3.019, -2.338] | 6 / 0 |
| 21 | 4.2125 | .99375 | -3.219 [-3.456, -2.838] | 8 / 0 |

Table 2. Equal-weight average absolute deviation from nominal 5% FWER.

The seven-day method reduced calibration error by 83.4%. Average per-signal detection fell from 22.19% to 17.47%; the known-generator reference had 16.68% power. The latter is not feasible in real applications. Lower nominal power may reflect elimination of excess false positives rather than inferior size-adjusted power; no size-matched power experiment is claimed. Binary outcome uncertainty is reported in the CSV via Wilson intervals, which can cross the 7% flag threshold even where point estimates do not. The paired percentile analysis is approximate near the nondifferentiable absolute-error target. All eight cells and all methods are reported, not just favorable settings.

## 4. Empirical application: industry momentum

### 4.1 Data and chronological design

The dataset is the Kenneth French Data Library's ten daily value-weighted US industry portfolios, constructed from historical US exchange-listed stocks using industry classifications. The frozen source archive uses October 2026 CRSP data. SHA-256: `2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231`. Historical revisions are possible. Daily raw data are not redistributed.

| Period | Role | Sessions evaluated |
|---|---|---:|
| 1988–1989 | Signal warm-up only | 505 |
| 1990–2004 | Development | 3,784 |
| 2005–2015 | Expanding-window validation | 2,769 |
| 1990–2015 | Combined discovery search | 6,553 |
| 2016–2025 | Reserved historical evaluation | 2,514 |

The [frozen protocol](industry_momentum_protocol.md) predates loading the return observations; the [frozen discovery record](industry_discovery_metadata.json) predates the reserved evaluation. This separation reduces direct reuse within the project, but the reserved years are historical, not prospectively collected, and prior exposure cannot be excluded.

### 4.2 Candidate construction and accounting

The 20 rules are the Cartesian product of lookbacks 63/126/189/252/378 sessions, skips 0/21 sessions and top-three/top-five breadth. Rank compounds (implemented by sums of log growth) at month-end; ties use ascending industry code. New positions take effect at the next trading close, so old holdings earn that trading session's return. The benchmark equally weights all ten industries at the same close. Holdings drift between rebalances.

If $w_{t-1}$ is the post-trade vector and $r_t$ is the industry return vector, gross return is $g_t=w_{t-1}^{\intercal}r_t$. Pre-trade weights drift according to

$$
\widetilde w_{t,i}=\frac{w_{t-1,i}(1+r_{t,i})}{1+g_t}.
$$

On a rebalance, turnover is $u_t=\sum_i|w_{t,i}-\widetilde w_{t,i}|$ and net wealth growth is $(1+g_t)(1-cu_t)$, with primary c = .001 (10 bps per unit of L1 change). No rebalance incurs zero turnover. Entry from cash incurs unit turnover. This convention charges both sides of switches and is a simplified model, not a realized cost estimate.

Daily active return is the net strategy return minus the net benchmark return. Annualized arithmetic active mean is 252 times its daily mean; tracking error is the sample daily standard deviation times $\sqrt{252}$. The information ratio divides the two. Relative wealth is the ratio of compounded net growth, not the compounded arithmetic active return.

## 5. Empirical findings

### 5.1 Development and walk-forward

At primary cost, 15 of 20 development rules had positive average active return. The highest development annualized active mean was 3.06%, attained by the 252-session/no-skip/top-three rule. This was a descriptive maximum, not the subsequent selected rule.

During 2005–2015, score each candidate using only net active returns prior to that January, maximizing the HAC t-statistic. Both the dynamically selected strategy and its benchmark enter from cash at the first 2005 close, then maintain continuous holdings; switches are executed rather than return paths being spliced. Every one of the 11 choices was the 252-session/no-skip/top-five rule. At 10 bps, the annualized active mean was 2.0792%, tracking error 4.8688%, information ratio .4270 and cumulative relative wealth 1.2807. At 25 bps the active mean fell to 1.6434%. Stable selection is descriptive; annual selections are not independent draws.

### 5.2 Discovery inference

Use all 6,553 discovery observations, 9,999 joint resamples for each block length, six HAC lags, seed 20261224 and the frozen 20-rule family. The [all-rule summary](industry_discovery_summary.csv) includes each test statistic, adjusted and nominal p-values. The highest statistic selected L252_S00_K5 irrespective of significance.

| Statistic | Frozen winner |
|---|---:|
| Annualized arithmetic active mean | 2.1580% |
| Annualized tracking error | 4.9098% |
| Information ratio | .4395 |
| HAC t-statistic | 2.1419 |
| One-sided nominal Gaussian p | .0161 |
| Seven-day max-T p (primary) | .1103 |
| 21-day max-T p (sensitivity) | .1078 |

One rule crosses the unadjusted .05 threshold; no rule crosses the adjusted threshold. The primary discovery criterion fails. This is nonrejection, not a demonstration that all population active means are zero.

### 5.3 Reserved period

Do not run the other 19 candidates in the reserved interval. Recompute the frozen rule and benchmark continuously from 1990, check the primary discovery prefix statistic against the recorded value, then slice 2016–2025 without resetting holdings. Reuse the exact archive checksum. The one-sided HAC test uses the normal reference; the basic paired circular bootstrap subtracts the centered 95th-percentile mean from the observed mean, using 9,999 draws and separate child streams derived from seed sequence [20261224, 2016]. Block lengths are 7 (primary) and 21 (sensitivity). All bounds below are annualized.

| Cost (bps) | Active mean (%) | Relative wealth | HAC p | 95% lower bound, 7 days (%) | 95% lower bound, 21 days (%) |
|---:|---:|---:|---:|---:|---:|
| 0 | .9987 | 1.0883 | .2989 | -2.0892 | -2.1257 |
| 5 | .8475 | 1.0721 | .3273 | -2.2456 | -2.2754 |
| 10 | .6964 | 1.0560 | .3566 | -2.3983 | -2.4282 |
| 25 | .2429 | 1.0093 | .4491 | -2.8569 | -2.8887 |

Table 3. Frozen rule reserved-period results; other rules not reselected.

At 10 bps, tracking error was 5.8741%, information ratio .1186 and annual L1 turnover 3.3734. The absolute arithmetic active mean remains positive but is smaller than in discovery. The difference between the two means is descriptive; a formal structural-break test was not prespecified or performed. Neither HAC rejection nor a positive lower confidence bound is achieved. The combined criterion required adjusted discovery p <= .05 and a positive seven-day reserved lower bound; both fail. See [summary](industry_holdout_summary.csv), [annual outcomes](industry_holdout_annual.csv), and [metadata](industry_holdout_metadata.json).

## 6. Limitations and interpretation

- A fixed AR(1) and simple covariance structures are useful controlled experiments, not a model of all empirical market dynamics. Volatility clustering, structural breaks, heterogeneous autocorrelation and time-varying cross-correlations are not fully addressed. The empirical sample sizes differ substantially from the simulated calibration sample.
- No uniform finite-sample FWER proof is supplied for this bootstrap under arbitrary dependence. The block lengths and HAC lags remain fixed, and the bootstrap confidence bound relies on the resampled dependence approximation. Neither testing nor validation guarantees future performance.
- The search family covers 20 declared rules, not all possible choices made before formalizing the project. Historical revisions and unknown prior exposure prevent a genuinely prospective holdout interpretation.
- The empirical result is benchmark-relative, not adjusted for factor exposures, sector risk or market beta. No claims about live trading, capacity or transaction-cost realism follow from research portfolio returns.
- A negative result can reflect weak effects, noise, changing regimes, or limited power. No causal explanation for performance decay is identified.

## 7. Conclusion

Under the eight simulated generators, re-studentization materially improves the calibration of the joint circular bootstrap at the cost of lower observed power. The empirical experiment supplies a complementary illustration: nominal significance disappeared after search adjustment, and the reserved historical sample did not establish a positive expected active return. The results therefore do not support a claim of persistent industry-momentum alpha under the prespecified criteria. The methodological value is the transparent chain from null simulations to execution-aware backtests, search-adjusted inference and a frozen historical evaluation, including unfavorable outcomes.

## 8. Reproducibility

Environment: Python 3.12, NumPy 2.3.5, SciPy 1.17.0. Run from the repository root:

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0
python -m unittest -v
python bootstrap_audit.py
# Full simulation, computationally expensive:
python confirmatory_runner.py --output bootstrap_full --all
# Download the French archive locally and verify SHA-256 before running:
python industry_momentum.py 10_Industry_Portfolios_daily_CSV.zip --output development --retrieved YYYY-MM-DD
python industry_discovery.py 10_Industry_Portfolios_daily_CSV.zip --output discovery
python industry_holdout.py 10_Industry_Portfolios_daily_CSV.zip --output holdout
```

All 76 regression tests passed locally on December 27, 2026. The full simulation was completed by [GitHub Actions](https://github.com/hfarah28/AlphaUndertheNull/actions/runs/51235321746) and its archived outputs independently re-aggregated byte for byte. The packed paired indicators reproduce the calibration comparisons without rerunning the full simulation. The reserved-period script verifies the original archive and discovery record and refuses mismatched data. Only aggregate empirical results are redistributed. If the public archive is revised, the strict vintage checksum will reject it; a different vintage is a new experiment.

## References

- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708. [Working paper](https://www.nber.org/papers/t0055).
- White, H. (2000). A reality check for data snooping. *Econometrica*, 68(5), 1097–1126. [DOI](https://doi.org/10.1111/1468-0262.00152).
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94–107. [SSRN](https://ssrn.com/abstract=2460551).
- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*. [Repository](https://scholarworks.wmich.edu/math_pubs/42/).
- French, K. R. (2026). [Ten industry portfolios: construction and data details](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/det_10_ind_port.html). October 2026 CRSP vintage retrieved December 2026.
