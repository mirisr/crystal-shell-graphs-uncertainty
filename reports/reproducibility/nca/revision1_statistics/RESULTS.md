# Statistical significance results for Tables 2, 3, and 4

## Analysis design

Continuous paired differences use 20,000 patient-level bootstrap replicates for 95% confidence intervals and 100,000 two-sided sign-flip permutations. Coverage comparisons use exact McNemar tests. Table 2 Holm adjustments are applied across the seven displayed endpoints within each of the two prespecified ablation contrasts. Table 3 designates interval score for the frozen locally scaled method versus the primary Monte Carlo interval as the primary endpoint. Table 4 uses paired DeLong tests, with Holm adjustment across the two cohorts.

## Table 2

The full image-embedding graph improved deterministic MAE, Monte Carlo MAE, CRPS, and interval width relative to the non-embedding graph after Holm adjustment. The small 0.05 mm increase in Chamfer distance was also statistically distinguishable. Active-count error and empirical coverage did not differ. Relative to the no-message ablation, the full graph produced the clearest gain in active-count error and a smaller Chamfer distance. Scalar errors and coverage remained statistically comparable.

Key full graph minus non-embedding effects:

- deterministic_mae_ml: -0.477 (-0.936, -0.092), Holm-adjusted p 0.049.
- mc_mean_mae_ml: -2.090 (-2.609, -1.598), Holm-adjusted p <0.001.
- crps: -0.795 (-1.185, -0.430), Holm-adjusted p <0.001.
- chamfer_mm: 0.048 (0.037, 0.059), Holm-adjusted p <0.001.
- active_count_error: 0.060 (-0.087, 0.211), Holm-adjusted p 0.872.
- coverage_90: 0.005 (-0.030, 0.040), Holm-adjusted p 1.000.
- interval_width_ml: -11.992 (-13.097, -10.889), Holm-adjusted p <0.001.

Key full graph minus no-message effects:

- deterministic_mae_ml: -0.011 (-0.348, 0.295), Holm-adjusted p 1.000.
- mc_mean_mae_ml: -0.209 (-0.569, 0.126), Holm-adjusted p 0.964.
- crps: -0.059 (-0.351, 0.202), Holm-adjusted p 1.000.
- chamfer_mm: -0.029 (-0.044, -0.015), Holm-adjusted p <0.001.
- active_count_error: -11.896 (-14.526, -9.413), Holm-adjusted p <0.001.
- coverage_90: -0.005 (-0.040, 0.030), Holm-adjusted p 1.000.
- interval_width_ml: -0.800 (-1.377, -0.227), Holm-adjusted p 0.037.

## Table 3

The frozen locally scaled conformal method reduced the prespecified primary interval-score endpoint by 6.01 points relative to the primary Monte Carlo interval. The paired difference was -6.01 (-11.96, -0.96), p 0.033. The width difference was 1.74 (-0.42, 4.13), p 0.134, and the coverage difference was 0.015 (-0.030, 0.059), exact McNemar p 0.664.

The CQR row remains a secondary transparency analysis because its held-out performance was not used for method selection.

## Table 4

- I-SPY2 out-of-fold: model-stack minus reduced AUC difference 0.012 (-0.008, 0.031), paired DeLong p 0.231, Holm-adjusted p 0.440.
- ACRIN-6698 held-out: model-stack minus reduced AUC difference -0.019 (-0.050, 0.012), paired DeLong p 0.220, Holm-adjusted p 0.440.

Neither classifier was statistically superior within either cohort. The appropriate conclusion is that both feature sets supported useful discrimination, while the added model-stack features did not produce a statistically distinguishable AUC change.

## Canonical Table 3 freeze

The manuscript-aligned frozen locally scaled artifact reports 189 of 202 covered patients. A later reproducibility export differs by one boundary case and reports 188 of 202. The manuscript analysis retains the earlier frozen artifact because it generated the submitted table and preserves the recorded train-only selection. The later export is treated as a sensitivity check, and the primary interval-score conclusion is unchanged.
