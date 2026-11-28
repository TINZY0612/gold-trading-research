# Methodology

## Samples and targets

The concise paper's primary trading window is March 2004 through October 2025. Primary predictive regressions use signals from February 1994 with subsequent one month outcomes, and at least 120 observed outcomes before an expanding forecast begins. The January 1987 long spot trading window is a robustness comparison. Sample starts follow source coverage and training conventions, not an assumed economic break at ETF inception.

The regression target is the following calendar month simple USD gold return minus the realised Treasury bill return from the Kenneth French data. Portfolio simulations execute at the next close rather than assuming a fill at the signal close. Predictive regression horizons and strategy monitoring schedules are different experiments.

## Five predictor families

| Family | Implemented definition |
| --- | --- |
| Momentum | Mean of six and twelve month gold returns minus compounded cash carry proxies. Carry uses prior business day three month Treasury constant maturity yields accrued over calendar days. |
| Volatility | Log annualised EWMA standard deviation of daily simple gold returns. Centre of mass 60 sessions, adjust false, bias false, at least 63 observations, annualisation by square root of 252. |
| Policy | Negative twenty Treasury session mean of the two year Treasury yield minus the effective federal funds rate. Rate observations are cut off at least one business day before the signal. This is a nominal short rate spread proxy, not a real yield measure or a direct probability of a Fed decision. |
| Official reserves | Twelve month growth in IMF world aggregate physical monetary gold holdings, using reference month t minus 3. This is an assumed availability lag. Holdings changes do not equal purchases or unreported central bank demand. |
| Inflation | Six month change in annual unadjusted BLS CPI inflation, series CUUR0000SA0. Use the latest computable observation whose archived release date is on or before the signal. |

Current CPI values can contain corrections. IMF values can contain revisions, backfilled reports and coverage changes. No complete original-vintage reconstruction was possible. Before 1994 the older long regression extension assumes a conservative reference month plus two month CPI availability rule. Missing CPI observations and unavailable reserve data were not imputed to extend the common five-family window into 2026.

## Simple allocation rule

For each six and twelve month lookback, score one if gold beats the cash carry proxy and zero otherwise. M is their average. P is one when the smoothed policy spread is negative and zero otherwise.

Gold weight is `min(1, ((M + P) / 2) * 0.16 / estimated_annual_volatility)`. The remaining wealth earns Treasury bill returns. Monthly monitoring, next close execution, a 100% long cap and five basis points per unit of portfolio value traded define the primary rule. The 16% budget stays fixed within a simulation. It is not a forecast of volatility or a guarantee of realised risk.

## Forecast portfolios and combinations

Each individual OLS forecast includes an intercept and one continuous predictor. The equal combination averages five fitted forecasts. Joint OLS estimates all five predictors together. A positive forecast holds `min(1, 0.16 / estimated_annual_volatility)` in gold and otherwise holds bills. These are different mappings from the simple M and P score rule.

Training and scaling use only outcomes observed by the forecast date. Ridge tuning uses chronological inner validation blocks and annual retuning inside the available training data. Training selection averages only forecasts that pass its Holm adjusted 5% screen and falls back to the historical mean when none passes.

The added momentum plus reserves and momentum plus inflation forecasts equally average their two frozen individual forecasts. They were requested after viewing earlier results and are retrospective exploratory comparisons. No new fitted coefficient or parameter selection was introduced for these pairs.

## Inference and performance

Annualised Sharpe uses monthly excess returns. CAGR compounds portfolio returns. Drawdown uses daily portfolio wealth. Tests also report Sortino, monthly expected shortfall, alpha, turnover and certainty equivalents. Different rows must be compared on matching dates and cost assumptions.

The original one month family tests use Newey-West HAC lag 6, with 3 and 12 as sensitivities, and Holm adjustment across the five families. Return horizon tests account for overlapping outcomes. Their adjustment families differ across the dated extensions and remain explicit in the column names and original addenda. The complete joint tests use a 21-comparison Holm family per asset and HAC choice. Selecting only favourable rows would invalidate the stated interpretation.

Economic comparison intervals use 2,000 paired circular block bootstrap samples with blocks of twelve months. They preserve paired strategy and benchmark months. These nominal intervals do not correct for earlier strategy selection. The 3 and 6 month option tenor tests also report their separately documented HAC and block bootstrap specifications. Equivalence tests ask whether effects lie within specified economic bounds. A large ordinary p value does not establish equivalence.

Volatility forecasting loss tests concern risk prediction, not return direction. Strong variance forecast evidence does not automatically imply profitable gold timing. Likewise a joint regression p value is not a significance test of the Sharpe of a nonlinear allocation rule.
