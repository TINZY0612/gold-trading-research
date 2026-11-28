# Detailed results

The concise paper presents investment outcomes first. This page adds the predictive tests and points to every aggregate export. A trading rule Sharpe and a regression coefficient p value answer different questions.

## Individual forecast portfolios

| Factor | CAGR | Sharpe | Max DD |
| --- | --- | --- | --- |
| Momentum | 7.9% | 0.494 | -50.7% |
| Volatility | 8.9% | 0.556 | -41.5% |
| Policy | 7.9% | 0.508 | -41.5% |
| Official reserves | 9.9% | 0.626 | -41.5% |
| Inflation | 8.8% | 0.554 | -41.5% |

## Focused combinations

| Strategy | CAGR | Sharpe | Max DD |
| --- | --- | --- | --- |
| M and P | 8.2% | 0.721 | -17.0% |
| M and V | 9.7% | 0.688 | -27.0% |
| P and V | 6.4% | 0.657 | -12.5% |
| M, P and V | 8.3% | 0.752 | -17.1% |
| Momentum + reserves | 8.8% | 0.545 | -43.1% |
| Momentum + inflation | 8.9% | 0.554 | -43.1% |
| All five mean forecasts | 9.4% | 0.589 | -41.5% |
| All five OLS | 6.5% | 0.409 | -40.7% |
| Buy and hold | 11.2% | 0.627 | -44.6% |

## Full windows and subperiods

| Period | Buy and hold | M, P and V |
| --- | --- | --- |
| 1987 to 2025 full | 0.270 | 0.459 |
| 2004 to 2025 full | 0.627 | 0.752 |
| 2004 to 2014 | 0.555 | 0.782 |
| 2015 to 2025 | 0.734 | 0.724 |
| 2004 to 2008 | 0.796 | 0.902 |
| 2009 to 2014 | 0.356 | 0.668 |
| 2015 to 2019 | 0.360 | 0.255 |
| 2020 to 2025 | 1.033 | 1.015 |

## Matched volatility sizing

| Risk estimate | CAGR | Sharpe | Max DD |
| --- | --- | --- | --- |
| Historical EWMA | 7.1% | 0.696 | -17.0% |
| GVZ | 6.8% | 0.711 | -14.3% |
| Three month IV | 6.9% | 0.697 | -15.4% |
| Six month IV | 6.7% | 0.686 | -15.4% |
| Buy and hold | 9.7% | 0.566 | -44.6% |

The first two tables use March 2004 to October 2025. The volatility comparison uses identical September 2008 to October 2025 dates. Full windows overlap the subperiods. All figures are copied from the paper without rounding changes.

## One month individual predictor tests

These primary coefficient tests use 380 monthly outcomes from March 1994 to October 2025. They are not the shorter 260-month forecast trading evaluation. Effects are decimal monthly excess return per one initial-training standard deviation of the predictor. HAC lag 6 is primary here.

| Family | Effect | Raw p | Holm p across 5 | n |
| --- | --- | --- | --- | --- |
| momentum | 0.002173 | 0.187810 | 0.779000 | 380 |
| volatility | 0.003184 | 0.155800 | 0.779000 | 380 |
| policy | 0.002076 | 0.377296 | 1.000000 | 380 |
| reserves | -0.001190 | 0.683258 | 1.000000 | 380 |
| inflation | -0.000297 | 0.717374 | 1.000000 | 380 |

None of these adjusted one month tests rejects zero at 5%. This does not prove the effects are zero or economically negligible. Equivalence and power results are provided separately.

## Return horizon checks

The matched-origin horizon extension uses its own common sample and adjusts across five families and three horizons. These coefficients predict cumulative gold returns above cash. Longer horizons overlap, and the HAC choice matters.

| Family | Months | Raw p | Holm p across 15 | n |
| --- | --- | --- | --- | --- |
| momentum | 1 | 0.302857 | 1.000000 | 375 |
| volatility | 1 | 0.170611 | 1.000000 | 375 |
| policy | 1 | 0.554754 | 1.000000 | 375 |
| reserves | 1 | 0.611176 | 1.000000 | 375 |
| inflation | 1 | 0.725113 | 1.000000 | 375 |
| momentum | 3 | 0.147247 | 1.000000 | 375 |
| volatility | 3 | 0.059987 | 0.839818 | 375 |
| policy | 3 | 0.347359 | 1.000000 | 375 |
| reserves | 3 | 0.453093 | 1.000000 | 375 |
| inflation | 3 | 0.928613 | 1.000000 | 375 |
| momentum | 6 | 0.046863 | 0.702947 | 375 |
| volatility | 6 | 0.135832 | 1.000000 | 375 |
| policy | 6 | 0.252878 | 1.000000 | 375 |
| reserves | 6 | 0.590651 | 1.000000 | 375 |
| inflation | 6 | 0.915529 | 1.000000 | 375 |

## Volatility forecast loss tests

These compare constant and EWMA risk forecasts. They are variance forecasting tests, not directional return tests. The paired loss bootstrap and two-loss Holm adjustment are retained.

| Loss | Raw one-sided p | Adjusted p |
| --- | --- | --- |
| MSE_variance | 0.110945 | 0.150925 |
| QLIKE | 0.075462 | 0.150925 |

## Combined predictors and implied volatility

The complete joint tests cover momentum plus volatility, momentum plus policy, policy plus volatility and the full combination at three, six and twelve months. The 21-test adjustment family per asset and HAC specification is recorded in `complete_joint_tests.csv`. The older smaller comparison family remains available but is not silently substituted for the expanded adjustment.

Duration matched three and six month gold option tests are in `tenor_horizon_tests.csv`, with calendar-date and month-end endpoints separated. GVZ one month results are in `gvz_one_month_extension.csv`; three and six month GVZ results are retained as different-horizon checks. Provider role labels in these dated addenda describe those experiments, not a change to the spot-first paper.

## Costs, alpha and dependence

`trading_summary.csv` reports risk budgets, costs, Sharpe, Sortino, expected shortfall, turnover, gold alpha and certainty equivalents. `macro_alpha_secondary.csv` adds equity and Treasury benchmarks. `short_summary.csv` contains all five short extensions. Correlation matrices, VIFs, known-break tests and estimated break profiles are separate files. Calendar partitions are not declared causal regimes.

The focused revision folder adds the two requested forecast pairs, comparisons around 2015, signal state means and an exact daily accounting attribution summed by period. The attribution columns are annualised sums of daily arithmetic contributions, not CAGR or alpha. They must not be described as causal economic explanations.

## How to read adjusted p values

Testing many ideas creates more chances to find a small p value by luck. Holm adjustment assesses a declared family together. It orders the raw p values, starts by multiplying the smallest by the family size, uses progressively smaller multipliers, enforces a nondecreasing adjusted sequence and caps values at one. Family sizes are part of the design and differ between the dated extensions. No p values were recalculated for this publication.

The public exports preserve all original sample labels, unadjusted values, sensitivity specifications and nonoverlapping checks. [Browse the full file index](RESULTS_INDEX.md).
