# Aggregate result file index

All files below are aggregate outputs or methodological receipts. They exclude row-level market observations, individual forecasts, daily accounting paths and trades. Original mixed-sample files retain GLD validation, long spot and primary spot labels.

### [breakpoint_bic_candidates.json](../research/gold_002/analysis/breakpoint_bic_candidates.json)

Methodological record or verification receipt.

### [complete_joint_tests.csv](../research/gold_002/analysis/complete_joint_tests.csv)

126 rows. Columns: `asset`, `volatility_definition`, `model`, `horizon`, `n`, `hac_lags`, `joint_wald`, `joint_df`, `p_joint`, `p_joint_boot`, `model_id`, `p_joint_holm21`, `p_joint_boot_holm21`.

### [correlation_gld_pearson.csv](../research/gold_002/analysis/correlation_gld_pearson.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_gld_spearman.csv](../research/gold_002/analysis/correlation_gld_spearman.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_spot_long_pearson.csv](../research/gold_002/analysis/correlation_spot_long_pearson.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_spot_long_spearman.csv](../research/gold_002/analysis/correlation_spot_long_spearman.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_spot_public_pearson.csv](../research/gold_002/analysis/correlation_spot_public_pearson.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_spot_public_spearman.csv](../research/gold_002/analysis/correlation_spot_public_spearman.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_spot_release_verified_pearson.csv](../research/gold_002/analysis/correlation_spot_release_verified_pearson.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [correlation_spot_release_verified_spearman.csv](../research/gold_002/analysis/correlation_spot_release_verified_spearman.csv)

5 rows. Columns: ``, `momentum`, `volatility`, `policy`, `reserves`, `inflation`.

### [episode_statistics.csv](../research/gold_002/analysis/episode_statistics.csv)

96 rows. Columns: `sample`, `frequency`, `mode`, `strategy`, `all_episodes`, `completed_episodes`, `completed_active_episodes`, `completed_active_median_days`, `completed_active_mean_return`, `completed_active_median_return`, `completed_active_excess_win_rate`, `all_episode_compound_return`.

### [equivalence_tests.csv](../research/gold_002/analysis/equivalence_tests.csv)

24 rows. Columns: `sample`, `family`, `bound`, `beta`, `se`, `n`, `p_tost`, `ci90_low`, `ci90_high`, `smallest_bound_unadjusted`, `smallest_bound_bonferroni_two`, `approximate_power_at_zero`, `p_tost_holm`.

### [addendum.json](../research/gold_002/analysis/focused_revision_2026_11_29/addendum.json)

Methodological record or verification receipt.

### [focused_revision_2026_11_29/exposure_attribution.csv](../research/gold_002/analysis/focused_revision_2026_11_29/exposure_attribution.csv)

24 rows. Columns: `first`, `last`, `component`, `annualised_sum_daily_returns`, `definition`.

### [focused_revision_2026_11_29/performance.csv](../research/gold_002/analysis/focused_revision_2026_11_29/performance.csv)

12 rows. Columns: `strategy`, `classification`, `start`, `end`, `months`, `cagr`, `annual_vol`, `sharpe`, `sharpe_zero`, `max_drawdown`, `average_exposure`, `annual_turnover`, `final_wealth`, `total_cost_fraction_sum`, `max_exposure`, `negative_cash_assumption`.

### [focused_revision_2026_11_29/signal_state_diagnostics.csv](../research/gold_002/analysis/focused_revision_2026_11_29/signal_state_diagnostics.csv)

29 rows. Columns: `first`, `last`, `family`, `state`, `months`, `mean_gold_monthly_excess`, `positive_gold_months`.

### [focused_revision_2026_11_29/subperiod_diagnostics.csv](../research/gold_002/analysis/focused_revision_2026_11_29/subperiod_diagnostics.csv)

84 rows. Columns: `first`, `last`, `strategy`, `months`, `cagr`, `sharpe`, `arithmetic_annual_excess`, `annual_excess_vol`, `average_exposure`, `annual_turnover`.

### [verification.json](../research/gold_002/analysis/focused_revision_2026_11_29/verification.json)

Methodological record or verification receipt.

### [forecast_comparisons.csv](../research/gold_002/analysis/forecast_comparisons.csv)

54 rows. Columns: `sample`, `model`, `n`, `oos_r2`, `mspe`, `mean`, `p_one_sided`, `ci95_low`, `ci95_high`, `bootstrap_draws`, `block_months`, `comparison_p`, `comparison_p_holm`, `clark_west_z`, `clark_west_p`.

### [gvz_one_month_extension.csv](../research/gold_002/analysis/gvz_one_month_extension.csv)

24 rows. Columns: `asset`, `sample`, `horizon`, `n`, `hac_lags`, `effect`, `se`, `p`, `first_signal`, `last_signal`, `p_boot`, `ci95_boot_low`, `ci95_boot_high`, `bootstrap_draws`, `block_months`, `p_holm3`, `p_boot_holm3`.

### [horizon_bootstrap.csv](../research/gold_002/analysis/horizon_bootstrap.csv)

45 rows. Columns: `sample`, `horizon`, `family`, `n`, `effect_cumulative_per_training_sd`, `p_boot`, `ci95_boot_low`, `ci95_boot_high`, `bootstrap_draws`, `block_months`, `p_boot_holm15`.

### [horizon_coefficients.csv](../research/gold_002/analysis/horizon_coefficients.csv)

135 rows. Columns: `sample`, `horizon`, `family`, `hac_lags`, `n`, `first_signal`, `last_signal`, `effect_cumulative_per_training_sd`, `se`, `p`, `ci95_low`, `ci95_high`, `training_sd`, `p_holm15`.

### [horizon_nonoverlap.csv](../research/gold_002/analysis/horizon_nonoverlap.csv)

150 rows. Columns: `sample`, `horizon`, `family`, `phase`, `n`, `hac_lags`, `effect_cumulative_per_training_sd`, `se`, `p`, `p_holm50`.

### [horizon_one_month_bridge.csv](../research/gold_002/analysis/horizon_one_month_bridge.csv)

15 rows. Columns: `sample`, `family`, `original_n`, `matched_n`, `original_hac12_p`, `matched_hac12_p`, `original_training_sd`, `matched_training_sd`.

### [horizon_receipt.json](../research/gold_002/analysis/horizon_receipt.json)

Methodological record or verification receipt.

### [horizon_verification.json](../research/gold_002/analysis/horizon_verification.json)

Methodological record or verification receipt.

### [implied_sizing_intervals.csv](../research/gold_002/analysis/implied_sizing_intervals.csv)

42 rows. Columns: `asset`, `strategy`, `benchmark`, `months`, `bootstrap_draws`, `block_months`, `observed_delta_sharpe`, `observed_delta_ce_gamma3`, `delta_sharpe_ci95_low`, `delta_sharpe_ci95_high`, `delta_ce_gamma3_ci95_low`, `delta_ce_gamma3_ci95_high`, `delta_cagr_ci95_low`, `delta_cagr_ci95_high`.

### [implied_sizing_performance.csv](../research/gold_002/analysis/implied_sizing_performance.csv)

28 rows. Columns: `asset`, `strategy`, `participation`, `risk_source`, `risk_budget`, `cost_bps`, `start`, `end`, `months`, `cagr`, `annual_vol`, `sharpe`, `sharpe_zero`, `max_drawdown`, `average_exposure`, `annual_turnover`, `final_wealth`, `total_cost_fraction_sum`, `max_exposure`, `negative_cash_assumption`, `sortino`, `monthly_es5_return`, `es5_tail_months`, `alpha_annual_arithmetic`, `alpha_se_annual`, `alpha_p`, `gold_beta`, `alpha_ci95_low`, `alpha_ci95_high`, `ce_excess_gamma1`, `ce_excess_gamma3`, `ce_excess_gamma5`.

### [implied_sizing_receipt.json](../research/gold_002/analysis/implied_sizing_receipt.json)

Methodological record or verification receipt.

### [implied_volatility_bootstrap.csv](../research/gold_002/analysis/implied_volatility_bootstrap.csv)

12 rows. Columns: `asset`, `asset_role`, `model`, `horizon`, `n`, `test_family`, `family_size`, `effect_cumulative_per_training_sd`, `se`, `p_boot`, `ci95_boot_low`, `ci95_boot_high`, `bootstrap_draws`, `block_months`, `p_boot_holm`.

### [implied_volatility_nonoverlap.csv](../research/gold_002/analysis/implied_volatility_nonoverlap.csv)

18 rows. Columns: `asset`, `horizon`, `phase`, `n`, `first_signal`, `effect_cumulative_per_training_sd`, `se`, `p`, `p_holm9`.

### [implied_volatility_receipt.json](../research/gold_002/analysis/implied_volatility_receipt.json)

Methodological record or verification receipt.

### [implied_volatility_results.csv](../research/gold_002/analysis/implied_volatility_results.csv)

36 rows. Columns: `asset`, `asset_role`, `model`, `horizon`, `n`, `test_family`, `family_size`, `effect_cumulative_per_training_sd`, `se`, `hac_lags`, `p`, `ci95_low`, `ci95_high`, `p_holm`.

### [implied_volatility_verification.json](../research/gold_002/analysis/implied_volatility_verification.json)

Methodological record or verification receipt.

### [joint_coefficients.csv](../research/gold_002/analysis/joint_coefficients.csv)

24 rows. Columns: `sample`, `family`, `beta`, `se`, `p`.

### [joint_horizon_coefficients.csv](../research/gold_002/analysis/joint_horizon_coefficients.csv)

60 rows. Columns: `asset`, `volatility_definition`, `model`, `horizon`, `predictor`, `n`, `effect`, `se`, `p_descriptive`.

### [joint_horizon_nonoverlap.csv](../research/gold_002/analysis/joint_horizon_nonoverlap.csv)

168 rows. Columns: `asset`, `volatility_definition`, `model`, `horizon`, `phase`, `n`, `wald`, `df`, `p_joint`, `p_joint_holm84`.

### [joint_horizon_receipt.json](../research/gold_002/analysis/joint_horizon_receipt.json)

Methodological record or verification receipt.

### [joint_horizon_tests.csv](../research/gold_002/analysis/joint_horizon_tests.csv)

72 rows. Columns: `asset`, `volatility_definition`, `model`, `horizon`, `n`, `hac_lags`, `joint_wald`, `joint_df`, `p_joint`, `incremental_wald`, `p_incremental`, `addition`, `r_squared`, `p_joint_boot`, `p_incremental_boot`, `bootstrap_draws`, `block_months`, `p_joint_holm12`, `p_incremental_holm12`, `p_joint_boot_holm12`, `p_incremental_boot_holm12`.

### [joint_horizon_verification.json](../research/gold_002/analysis/joint_horizon_verification.json)

Methodological record or verification receipt.

### [joint_phase_small_sample.csv](../research/gold_002/analysis/joint_phase_small_sample.csv)

168 rows. Columns: `asset`, `volatility_definition`, `model`, `horizon`, `phase`, `n`, `wald`, `df`, `p_joint`, `p_joint_holm84`, `residual_df`, `p_classical_f`, `p_hac_small_f`, `p_hc3_f`, `p_classical_f_holm84`, `p_hac_small_f_holm84`, `p_hc3_f_holm84`.

### [known_break_tests.csv](../research/gold_002/analysis/known_break_tests.csv)

13 rows. Columns: `date`, `specification`, `before`, `after`, `wald`, `p`, `df`, `p_holm`.

### [macro_alpha_secondary.csv](../research/gold_002/analysis/macro_alpha_secondary.csv)

40 rows. Columns: `sample`, `strategy`, `n`, `first_month`, `last_month`, `alpha_annual_arithmetic`, `se_annual`, `p`, `ci95_low`, `ci95_high`, `gold_beta`, `market_beta`, `treasury_beta`.

### [monitoring_intervals.csv](../research/gold_002/analysis/monitoring_intervals.csv)

16 rows. Columns: `sample`, `frequency`, `mode`, `months`, `bootstrap_draws`, `block_months`, `observed_delta_sharpe`, `observed_delta_ce_gamma3`, `delta_sharpe_ci95_low`, `delta_sharpe_ci95_high`, `delta_ce_gamma3_ci95_low`, `delta_ce_gamma3_ci95_high`, `delta_cagr_ci95_low`, `delta_cagr_ci95_high`.

### [monitoring_receipt.json](../research/gold_002/analysis/monitoring_receipt.json)

Methodological record or verification receipt.

### [monitoring_summary.csv](../research/gold_002/analysis/monitoring_summary.csv)

318 rows. Columns: `sample`, `frequency`, `mode`, `strategy`, `cost_bps`, `risk_budget`, `start`, `end`, `months`, `cagr`, `annual_vol`, `sharpe`, `sharpe_zero`, `max_drawdown`, `average_exposure`, `annual_turnover`, `final_wealth`, `total_cost_fraction_sum`, `max_exposure`, `negative_cash_assumption`, `daily_sharpe`, `daily_annual_vol`, `daily_sessions`, `monitoring_observations`, `rebalance_instructions`, `episodes`, `median_episode_days`, `mean_episode_return`, `median_episode_return`, `episode_win_rate`.

### [monitoring_verification.json](../research/gold_002/analysis/monitoring_verification.json)

Methodological record or verification receipt.

### [pair_completion_receipt.json](../research/gold_002/analysis/pair_completion_receipt.json)

Methodological record or verification receipt.

### [pair_completion_verification.json](../research/gold_002/analysis/pair_completion_verification.json)

Methodological record or verification receipt.

### [performance_intervals.csv](../research/gold_002/analysis/performance_intervals.csv)

76 rows. Columns: `sample`, `strategy`, `benchmark`, `months`, `bootstrap_draws`, `block_months`, `observed_delta_sharpe`, `observed_delta_ce_gamma3`, `delta_sharpe_ci95_low`, `delta_sharpe_ci95_high`, `delta_ce_gamma3_ci95_low`, `delta_ce_gamma3_ci95_high`, `delta_cagr_ci95_low`, `delta_cagr_ci95_high`.

### [phase2_receipt.json](../research/gold_002/analysis/phase2_receipt.json)

Methodological record or verification receipt.

### [phase3_receipt.json](../research/gold_002/analysis/phase3_receipt.json)

Methodological record or verification receipt.

### [phase4_receipt.json](../research/gold_002/analysis/phase4_receipt.json)

Methodological record or verification receipt.

### [regime_summary.json](../research/gold_002/analysis/regime_summary.json)

Methodological record or verification receipt.

### [ridge_cv_gld.json](../research/gold_002/analysis/ridge_cv_gld.json)

Methodological record or verification receipt.

### [ridge_cv_recent_four_family.json](../research/gold_002/analysis/ridge_cv_recent_four_family.json)

Methodological record or verification receipt.

### [ridge_cv_spot_long.json](../research/gold_002/analysis/ridge_cv_spot_long.json)

Methodological record or verification receipt.

### [ridge_cv_spot_release_verified.json](../research/gold_002/analysis/ridge_cv_spot_release_verified.json)

Methodological record or verification receipt.

### [secondary_attribution_note.json](../research/gold_002/analysis/secondary_attribution_note.json)

Methodological record or verification receipt.

### [short_plot_verification.json](../research/gold_002/analysis/short_plot_verification.json)

Methodological record or verification receipt.

### [short_summary.csv](../research/gold_002/analysis/short_summary.csv)

20 rows. Columns: `sample`, `strategy`, `start`, `end`, `months`, `cagr`, `annual_vol`, `sharpe`, `max_drawdown`, `annual_turnover`, `fraction_short_sessions`, `average_long_exposure`, `average_abs_short_exposure`, `max_drifted_long_exposure`, `max_drifted_short_exposure`, `annual_arithmetic_long_contribution`, `annual_arithmetic_short_contribution`, `annual_arithmetic_cash_contribution`, `cumulative_long_net_pnl`, `cumulative_short_net_pnl`, `cumulative_cash_interest`, `cumulative_borrow_cost`, `margin_covers`, `final_wealth`, `sortino`, `monthly_es5_return`, `es5_tail_months`, `alpha_annual_arithmetic`, `alpha_se_annual`, `alpha_p`, `gold_beta`, `alpha_ci95_low`, `alpha_ci95_high`, `ce_excess_gamma1`, `ce_excess_gamma3`, `ce_excess_gamma5`.

### [strategy_catalogue.json](../research/gold_002/analysis/strategy_catalogue.json)

Methodological record or verification receipt.

### [strategy_comparison.csv](../research/gold_002/analysis/strategy_comparison.csv)

57 rows. Columns: `sample`, `strategy`, `label`, `risk_budget`, `cost_bps`, `start`, `end`, `months`, `cagr`, `annual_vol`, `sharpe`, `sharpe_zero`, `max_drawdown`, `average_exposure`, `annual_turnover`, `final_wealth`, `total_cost_fraction_sum`, `max_exposure`, `negative_cash_assumption`, `sortino`, `monthly_es5_return`, `es5_tail_months`, `alpha_annual_arithmetic`, `alpha_se_annual`, `alpha_p`, `gold_beta`, `alpha_ci95_low`, `alpha_ci95_high`, `ce_excess_gamma1`, `ce_excess_gamma3`, `ce_excess_gamma5`.

### [strategy_comparison_receipt.json](../research/gold_002/analysis/strategy_comparison_receipt.json)

Methodological record or verification receipt.

### [strategy_comparison_verification.json](../research/gold_002/analysis/strategy_comparison_verification.json)

Methodological record or verification receipt.

### [strategy_intervals.csv](../research/gold_002/analysis/strategy_intervals.csv)

51 rows. Columns: `sample`, `strategy`, `benchmark`, `months`, `bootstrap_draws`, `block_months`, `observed_delta_sharpe`, `observed_delta_ce_gamma3`, `delta_sharpe_ci95_low`, `delta_sharpe_ci95_high`, `delta_ce_gamma3_ci95_low`, `delta_ce_gamma3_ci95_high`, `delta_cagr_ci95_low`, `delta_cagr_ci95_high`.

### [strategy_subperiods.csv](../research/gold_002/analysis/strategy_subperiods.csv)

209 rows. Columns: `sample`, `strategy`, `first_target`, `last_target`, `months`, `cagr`, `annual_vol`, `sharpe`, `max_drawdown`, `cumulative_return`, `positive_months`.

### [subperiod_performance.csv](../research/gold_002/analysis/subperiod_performance.csv)

44 rows. Columns: `sample`, `strategy`, `risk_budget`, `cost_bps`, `first_target`, `last_target`, `months`, `cagr`, `annual_vol`, `sharpe`, `max_drawdown`, `cumulative_return`, `positive_months`.

### [subperiod_receipt.json](../research/gold_002/analysis/subperiod_receipt.json)

Methodological record or verification receipt.

### [tenor_horizon_nonoverlap.csv](../research/gold_002/analysis/tenor_horizon_nonoverlap.csv)

18 rows. Columns: `asset`, `horizon`, `phase`, `n`, `p`, `effect`, `se`, `outcome_intervals_disjoint`, `p_holm9`.

### [tenor_horizon_receipt.json](../research/gold_002/analysis/tenor_horizon_receipt.json)

Methodological record or verification receipt.

### [tenor_horizon_tests.csv](../research/gold_002/analysis/tenor_horizon_tests.csv)

36 rows. Columns: `asset`, `role`, `endpoint`, `horizon`, `ric`, `n`, `hac_lags`, `effect`, `se`, `p`, `ci95_low`, `ci95_high`, `predictor_training_sd`, `p_boot`, `ci95_boot_low`, `ci95_boot_high`, `bootstrap_draws`, `block_months`, `p_holm2`, `p_boot_holm2`.

### [tenor_horizon_verification.json](../research/gold_002/analysis/tenor_horizon_verification.json)

Methodological record or verification receipt.

### [trading_summary.csv](../research/gold_002/analysis/trading_summary.csv)

528 rows. Columns: `sample`, `strategy`, `risk_budget`, `cost_bps`, `start`, `end`, `months`, `cagr`, `annual_vol`, `sharpe`, `sharpe_zero`, `max_drawdown`, `average_exposure`, `annual_turnover`, `final_wealth`, `total_cost_fraction_sum`, `max_exposure`, `negative_cash_assumption`, `sortino`, `monthly_es5_return`, `es5_tail_months`, `alpha_annual_arithmetic`, `alpha_se_annual`, `alpha_p`, `gold_beta`, `alpha_ci95_low`, `alpha_ci95_high`, `ce_excess_gamma1`, `ce_excess_gamma3`, `ce_excess_gamma5`.

### [univariate_coefficients.csv](../research/gold_002/analysis/univariate_coefficients.csv)

60 rows. Columns: `sample`, `family`, `hac_lags`, `n`, `first_target`, `last_target`, `effect_per_training_sd`, `se`, `p`, `ci95_low`, `ci95_high`, `training_sd`, `p_holm`.

### [unknown_break_profile.csv](../research/gold_002/analysis/unknown_break_profile.csv)

137 rows. Columns: `split`, `wald`, `unadjusted_fixed_date_p`, `rank`, `date`.

### [variance_comparisons.csv](../research/gold_002/analysis/variance_comparisons.csv)

8 rows. Columns: `sample`, `loss`, `constant_loss`, `ewma_loss`, `mean`, `p_one_sided`, `ci95_low`, `ci95_high`, `n`, `bootstrap_draws`, `block_months`, `p_holm`.

### [verification_receipt.json](../research/gold_002/analysis/verification_receipt.json)

Methodological record or verification receipt.

### [vif.csv](../research/gold_002/analysis/vif.csv)

20 rows. Columns: `sample`, `family`, `vif`.

## Units and identifiers

CAGR, return effects, volatility, drawdown and alpha are decimal values in CSVs unless a name explicitly says percent. Paper tables display percentages. Sharpe and p values are unitless. Horizon is in months, costs are basis points per traded portfolio value, and risk_budget is an annual volatility sizing budget. `p` is raw; names containing `holm` state a specific multiplicity family. Bootstrap and asymptotic HAC p values are separate columns. Empty CSV fields are missing or not applicable, never automatic zeros.
