# NAVL-AW-JEPA Out-of-Sample Benchmark Tables

## Table 1: Implied Volatility Surface Forecasting, Arbitrage & True Delta-Vega Hedging

| Model | Family | Params | IV RMSE (%) | Log-w MAE | Masked IV RMSE (%) | Cal Arb (%) | Bfly Arb (%) | Hedge RMSE | Hedge CVaR-95 | Spread Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | ablation | 9,741,071 | 16.386 | 0.2902 | 16.595 | 0.00 | 0.00 | 0.0252 | -0.0220 | 0.0034 |
| v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | ablation | 9,741,071 | 16.342 | 0.2904 | 16.343 | 0.00 | 0.00 | 0.0252 | -0.0236 | 0.0033 |
| v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | ablation | 9,767,883 | 3.719 | 0.1458 | 3.720 | 9.91 | 18.82 | 0.0245 | -0.0082 | 0.0034 |
| v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | ablation | 9,741,071 | 15.493 | 0.2860 | 15.559 | 0.00 | 0.00 | 0.0238 | -0.0218 | 0.0038 |
| v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | ablation | 9,741,071 | 13.786 | 0.2937 | 13.267 | 0.00 | 0.00 | 0.0229 | -0.0081 | 0.0037 |
| v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | ablation | 9,741,071 | 16.155 | 0.2883 | 16.273 | 0.00 | 0.00 | 0.0243 | -0.0175 | 0.0036 |
| v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | baseline_dl | 9,652,982 | 15.926 | 0.2869 | 15.922 | 0.00 | 0.00 | 0.0241 | -0.0238 | 0.0036 |
| v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | baseline_dl | 9,683,090 | 3.742 | 0.1280 | 3.596 | 10.69 | 21.78 | 0.0248 | -0.0057 | 0.0031 |
| v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | navl_aw_jepa | 9,741,071 | 15.903 | 0.2895 | 16.446 | 0.00 | 0.00 | 0.0244 | -0.0218 | 0.0036 |
| v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | navl_aw_jepa | 9,741,071 | 15.882 | 0.2915 | 16.709 | 0.00 | 0.00 | 0.0244 | -0.0203 | 0.0034 |
| v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | navl_aw_jepa | 9,741,071 | 15.900 | 0.2890 | 16.513 | 0.00 | 0.00 | 0.0245 | -0.0283 | 0.0037 |
| sticky_strike_persistence | baseline_floor | 0 | 9.760 | 0.0796 | 2.295 | 12.56 | 13.40 | 0.0244 | -0.0042 | 0.0032 |
| har_rv_ar1_linear | baseline_econ | 0 | 9.836 | 0.0867 | 2.295 | 13.63 | 12.02 | 0.0244 | -0.0042 | 0.0032 |
| pca_factor_var | baseline_econ | 0 | 8.841 | 0.1293 | 4.159 | 12.24 | 7.99 | 0.0253 | -0.0052 | 0.0029 |
| calibrated_ssvi_ar1 | baseline_quant | 0 | 22.736 | 0.5462 | 25.670 | 0.00 | 0.00 | 0.0329 | -0.0008 | 0.0009 |
| gbdt_lightgbm_har_pca | baseline_tabular | 0 | 8.098 | 0.0714 | 2.295 | 13.17 | 13.53 | 0.0244 | -0.0044 | 0.0032 |

## Table 1b: Per-Horizon Breakdown (Surface IV RMSE % & Realized-Vol RMSE)

| Model | IV 5m (%) | IV 20m (%) | IV 75m (%) | IV 5h (%) | RV 5m | RV 20m | RV 75m | RV 5h |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 16.363 | 16.377 | 16.441 | 16.362 | 0.2584 | 0.3228 | 0.4712 | 0.5207 |
| v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 16.299 | 16.315 | 16.392 | 16.362 | 0.2588 | 0.3242 | 0.4735 | 0.5228 |
| v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 3.706 | 3.708 | 3.718 | 3.744 | 0.2628 | 0.3199 | 0.4430 | 0.4996 |
| v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 15.512 | 15.488 | 15.510 | 15.459 | 0.2472 | 0.3053 | 0.4196 | 0.4504 |
| v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 13.813 | 13.798 | 13.817 | 13.713 | 0.2631 | 0.3141 | 0.4387 | 0.5012 |
| v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 16.199 | 16.171 | 16.197 | 16.045 | 0.2681 | 0.3419 | 0.5180 | 0.5634 |
| v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 15.981 | 15.941 | 15.929 | 15.850 | 0.2561 | 0.3215 | 0.4430 | 0.4700 |
| v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 3.691 | 3.671 | 3.726 | 3.883 | 0.2623 | 0.3339 | 0.4582 | 0.5120 |
| v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 15.903 | 15.897 | 15.962 | 15.848 | 0.2672 | 0.3188 | 0.4374 | 0.4921 |
| v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 16.116 | 16.017 | 15.775 | 15.600 | 0.2631 | 0.3193 | 0.4333 | 0.4687 |
| v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 15.992 | 15.964 | 15.897 | 15.739 | 0.2561 | 0.3188 | 0.4453 | 0.4666 |
| sticky_strike_persistence | 3.163 | 5.116 | 9.229 | 16.374 | 0.2681 | 0.3420 | 0.5182 | 0.5632 |
| har_rv_ar1_linear | 3.226 | 5.273 | 9.783 | 16.159 | 0.2473 | 0.3090 | 0.3932 | 0.4162 |
| pca_factor_var | 4.699 | 6.034 | 9.317 | 13.113 | 0.2475 | 0.3091 | 0.3937 | 0.4176 |
| calibrated_ssvi_ar1 | 25.303 | 24.632 | 22.521 | 17.409 | 0.2479 | 0.3088 | 0.3948 | 0.4176 |
| gbdt_lightgbm_har_pca | 3.162 | 5.095 | 9.156 | 12.104 | 0.2331 | 0.3026 | 0.3934 | 0.3987 |

## Table 2: Cross-Modal Liquidity Stress & Negative-GEX vs Positive-GEX Split

| Model | RV RMSE | RV R^2 | Spread RMSE | Spread R^2 | Tail AUROC | Neg-GEX RV | Neg-GEX AUROC | Pos-GEX RV | Pos-GEX AUROC | Stress-Norm rho |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 0.4075 | +0.141 | 0.2910 | +0.036 | 0.814 | 0.4220 | 0.826 | 0.3797 | 0.855 | +0.105 |
| v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 0.4091 | +0.134 | 0.2904 | +0.040 | 0.804 | 0.4246 | 0.826 | 0.3795 | 0.857 | -0.008 |
| v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 0.3928 | +0.202 | 0.2858 | +0.071 | 0.785 | 0.4024 | 0.803 | 0.3749 | 0.790 | +0.100 |
| v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 0.3651 | +0.311 | 0.2701 | +0.170 | 0.850 | 0.3711 | 0.876 | 0.3540 | 0.843 | -0.041 |
| v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 0.3910 | +0.209 | 0.2869 | +0.063 | 0.797 | 0.4059 | 0.814 | 0.3626 | 0.827 | +0.161 |
| v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 0.4400 | -0.001 | 0.2968 | -0.003 | 0.486 | 0.4612 | 0.512 | 0.3990 | 0.510 | -0.039 |
| v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 0.3828 | +0.242 | 0.2815 | +0.098 | 0.825 | 0.3897 | 0.864 | 0.3699 | 0.779 | -0.283 |
| v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 0.4038 | +0.157 | 0.2872 | +0.061 | 0.791 | 0.3996 | 0.854 | 0.4114 | 0.754 | -0.208 |
| v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 0.3894 | +0.216 | 0.2863 | +0.067 | 0.811 | 0.4057 | 0.832 | 0.3581 | 0.819 | +0.050 |
| v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 0.3803 | +0.252 | 0.2813 | +0.100 | 0.793 | 0.3898 | 0.822 | 0.3625 | 0.775 | +0.065 |
| v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 0.3819 | +0.246 | 0.2829 | +0.089 | 0.773 | 0.3970 | 0.810 | 0.3528 | 0.786 | +0.195 |
| sticky_strike_persistence | 0.4401 | -0.001 | 0.2967 | -0.002 | 0.500 | 0.4609 | 0.500 | 0.3995 | 0.500 | -- |
| har_rv_ar1_linear | 0.3480 | +0.374 | 0.2663 | +0.193 | 0.855 | 0.3644 | 0.865 | 0.3161 | 0.857 | -- |
| pca_factor_var | 0.3486 | +0.372 | 0.2668 | +0.190 | 0.857 | 0.3648 | 0.867 | 0.3172 | 0.860 | -- |
| calibrated_ssvi_ar1 | 0.3490 | +0.370 | 0.2666 | +0.191 | 0.854 | 0.3643 | 0.865 | 0.3193 | 0.857 | -- |
| gbdt_lightgbm_har_pca | 0.3390 | +0.406 | 0.2680 | +0.183 | 0.857 | 0.3486 | 0.875 | 0.3207 | 0.850 | -- |

## Table 3: Paired C++20 Moving-Block Bootstrap & Holm-Bonferroni Significance

Positive `Diff (Comp - Primary)` indicates the primary model achieves lower error.

| Metric | Primary | Comparator | Diff (Comp - Primary) | 95% CI | p (raw) | p (Holm) | Backend |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +15.16401 | [+13.16906, +17.54041] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +13.68810 | [+12.25613, +15.62081] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -235.89387 | [-248.28842, -227.18440] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -12.45878 | [-14.69110, -10.22348] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -62.60177 | [-72.23066, -54.79514] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +7.79531 | [+4.82561, +10.81064] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +0.97039 | [-1.76040, +3.60475] | 0.4806 | 0.9611 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -235.68270 | [-247.99261, -226.62008] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -0.62628 | [-1.47694, +0.52357] | 0.2358 | 0.7073 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | -0.01447 | [-0.87005, +1.02130] | 0.9759 | 0.9759 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | -154.51228 | [-174.69809, -137.32603] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -153.57796 | [-169.33981, -141.26785] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -171.45189 | [-188.09906, -158.35976] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +261.22003 | [+253.29420, +271.80927] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -183.93665 | [-199.80046, -171.86743] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +0.00856 | [+0.00524, +0.01076] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +0.00905 | [+0.00572, +0.01132] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | +0.00119 | [-0.00040, +0.00307] | 0.1941 | 0.6455 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -0.01367 | [-0.01841, -0.00669] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +0.00079 | [-0.00079, +0.00259] | 0.3587 | 0.6609 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.02406 | [+0.01716, +0.02907] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | -0.00392 | [-0.01059, +0.00512] | 0.3305 | 0.6609 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | +0.00599 | [-0.00114, +0.01525] | 0.1614 | 0.6455 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -0.00492 | [-0.00794, -0.00148] | 0.0035 | 0.021 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | -0.00388 | [-0.00707, -0.00028] | 0.0255 | 0.1275 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +0.02405 | [+0.01714, +0.02919] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -0.02078 | [-0.02466, -0.01548] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -0.02043 | [-0.02458, -0.01478] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | -0.02039 | [-0.02427, -0.01494] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -0.02345 | [-0.02774, -0.01766] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +0.00004 | [+0.00004, +0.00004] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +0.00004 | [+0.00004, +0.00004] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | +0.00000 | [+0.00000, +0.00004] | 0.6859 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -0.00003 | [-0.00003, -0.00001] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -0.00007 | [-0.00007, -0.00003] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -0.00000 | [-0.00001, +0.00002] | 0.7497 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | -0.00002 | [-0.00002, +0.00001] | 0.4302 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | +0.00002 | [+0.00000, +0.00006] | 0.2456 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -0.00000 | [-0.00001, +0.00000] | 0.9378 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +0.00000 | [+0.00000, +0.00001] | 0.3773 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +0.00000 | [-0.00001, +0.00005] | 0.938 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +0.00000 | [-0.00001, +0.00005] | 0.9391 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +0.00005 | [+0.00003, +0.00007] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +0.00049 | [+0.00039, +0.00054] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | +0.00000 | [-0.00000, +0.00005] | 0.8109 | 1 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +14.31660 | [+12.17583, +16.87798] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +12.25469 | [+10.80863, +14.18554] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -236.08814 | [-250.20956, -226.16244] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -11.84579 | [-14.26225, -9.42917] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -61.50677 | [-70.40663, -54.16524] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +9.11001 | [+6.03320, +12.11348] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +2.70177 | [+0.05819, +5.20518] | 0.0395 | 0.0395 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -236.15536 | [-250.38455, -225.72218] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | +6.68749 | [+5.75733, +8.09638] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +2.82471 | [+1.92264, +3.92385] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | -239.76930 | [-254.79768, -229.43488] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -239.37011 | [-254.06158, -228.91101] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -227.74466 | [-241.81111, -216.96662] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +382.30415 | [+368.80694, +399.64953] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -239.79144 | [-254.33006, -229.22323] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +14.98147 | [+12.86516, +17.59917] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +12.97910 | [+11.49926, +14.94252] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -235.80278 | [-250.65954, -224.98684] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -12.38276 | [-14.85954, -9.90441] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -61.62837 | [-70.60499, -54.01959] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +8.45167 | [+5.51062, +11.56285] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +1.68548 | [-0.82511, +4.12211] | 0.1878 | 0.1878 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -236.02117 | [-250.80746, -225.19963] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | +3.80128 | [+2.92205, +5.05250] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +2.18090 | [+1.28513, +3.28640] | 0.0002 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | -223.54587 | [-243.32778, -208.23203] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -221.93500 | [-241.51040, -207.35214] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -213.38853 | [-232.41292, -199.08697] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +349.40840 | [+337.44924, +365.45114] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -223.77879 | [-242.63747, -208.73863] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +15.00504 | [+12.77258, +17.61086] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +13.39778 | [+11.89081, +15.40485] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -237.51277 | [-255.42270, -223.41993] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -13.70286 | [-16.53738, -11.07897] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -62.90268 | [-74.47278, -53.48677] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +7.29135 | [+4.03424, +10.48929] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | -0.66733 | [-3.74174, +1.94934] | 0.6411 | 0.6411 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -237.39221 | [-256.02761, -223.41288] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -5.80688 | [-6.93932, -4.54060] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | -1.91608 | [-2.97100, -0.70459] | 0.0008999 | 0.0018 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | -167.32448 | [-204.24552, -134.98879] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -156.84657 | [-189.71738, -129.49034] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -165.76810 | [-198.76431, -137.16990] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +249.20904 | [+240.61550, +259.62594] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -168.74368 | [-204.03373, -139.29493] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +15.35259 | [+13.25062, +17.64572] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +15.35746 | [+13.64254, +17.54684] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -222.94823 | [-245.94964, -203.30411] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -11.25411 | [-13.97729, -8.69419] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -59.06947 | [-72.34331, -47.15165] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +5.89199 | [+2.81160, +9.00746] | 0.0004 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +0.36875 | [-2.83253, +3.50271] | 0.8226 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -221.88556 | [-244.84725, -201.66367] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -7.29688 | [-8.38461, -6.09467] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | -3.17320 | [-4.13904, -2.13620] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +16.91856 | [-25.21927, +61.03180] | 0.4432 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +10.15311 | [-12.22900, +33.86369] | 0.3902 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -74.72726 | [-105.57339, -43.61324] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +49.64213 | [+44.71827, +54.21150] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -98.05709 | [-126.60628, -69.17976] | 9.999e-05 | 0.0015 | cpp_openmp |

## Table 4: Multi-Seed Aggregate Summary (Mean +/- Std across Seeds)

| Model Group | Seeds | IV RMSE (%) | Cal/Bfly Arb (%) | RV R^2 | Spread R^2 | Tail AUROC | Hedge RMSE | Hedge CVaR-95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_primary_essvi_har_polar005 | 3 | 15.895 +/- 0.012 | 0.00 / 0.00 | +0.238 +/- 0.019 | +0.085 +/- 0.017 | 0.792 +/- 0.019 | 0.0244 +/- 0.0000 | -0.0235 +/- 0.0043 |

## Table 5: Per-Asset Out-of-Sample Generalization Breakdown

| Asset | Model | Windows | IV RMSE (%) | Cal/Bfly Arb (%) | RV R^2 | Spread R^2 | Tail AUROC | Hedge RMSE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QQQ | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 660 | 11.467 | 0.00 / 0.00 | +0.153 | +0.037 | 0.822 | 0.0130 |
| QQQ | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 660 | 11.369 | 0.00 / 0.00 | +0.144 | +0.042 | 0.825 | 0.0128 |
| QQQ | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 660 | 2.912 | 9.27 / 17.30 | +0.216 | +0.078 | 0.796 | 0.0085 |
| QQQ | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 660 | 11.439 | 0.00 / 0.00 | +0.343 | +0.215 | 0.873 | 0.0114 |
| QQQ | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 660 | 10.650 | 0.00 / 0.00 | +0.214 | +0.067 | 0.800 | 0.0099 |
| QQQ | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 660 | 11.364 | 0.00 / 0.00 | -0.002 | -0.004 | 0.419 | 0.0124 |
| QQQ | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 660 | 11.802 | 0.00 / 0.00 | +0.274 | +0.173 | 0.871 | 0.0105 |
| QQQ | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 660 | 3.256 | 10.14 / 21.28 | +0.236 | +0.171 | 0.851 | 0.0093 |
| QQQ | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 660 | 11.352 | 0.00 / 0.00 | +0.218 | +0.078 | 0.821 | 0.0130 |
| QQQ | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 660 | 11.308 | 0.00 / 0.00 | +0.274 | +0.138 | 0.820 | 0.0120 |
| QQQ | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 660 | 11.394 | 0.00 / 0.00 | +0.255 | +0.106 | 0.807 | 0.0136 |
| QQQ | sticky_strike_persistence | 660 | 7.983 | 10.41 / 9.68 | -0.001 | -0.002 | 0.500 | 0.0090 |
| QQQ | har_rv_ar1_linear | 660 | 8.043 | 11.67 / 8.43 | +0.370 | +0.230 | 0.849 | 0.0090 |
| QQQ | pca_factor_var | 660 | 6.942 | 9.66 / 4.71 | +0.367 | +0.232 | 0.852 | 0.0094 |
| QQQ | calibrated_ssvi_ar1 | 660 | 17.088 | 0.00 / 0.00 | +0.369 | +0.231 | 0.849 | 0.0136 |
| QQQ | gbdt_lightgbm_har_pca | 660 | 6.778 | 11.00 / 9.99 | +0.431 | +0.238 | 0.864 | 0.0090 |
| SPY | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 653 | 19.957 | 0.00 / 0.00 | +0.127 | +0.035 | 0.841 | 0.0120 |
| SPY | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 653 | 19.936 | 0.00 / 0.00 | +0.122 | +0.040 | 0.842 | 0.0121 |
| SPY | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 653 | 4.366 | 10.58 / 20.40 | +0.182 | +0.065 | 0.795 | 0.0110 |
| SPY | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 653 | 18.517 | 0.00 / 0.00 | +0.269 | +0.129 | 0.829 | 0.0116 |
| SPY | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 653 | 16.241 | 0.00 / 0.00 | +0.204 | +0.060 | 0.810 | 0.0111 |
| SPY | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 653 | 19.596 | 0.00 / 0.00 | -0.003 | -0.002 | 0.503 | 0.0117 |
| SPY | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 653 | 19.015 | 0.00 / 0.00 | +0.211 | +0.027 | 0.782 | 0.0118 |
| SPY | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 653 | 4.157 | 11.25 / 22.35 | +0.051 | -0.043 | 0.729 | 0.0114 |
| SPY | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 653 | 19.245 | 0.00 / 0.00 | +0.207 | +0.059 | 0.815 | 0.0118 |
| SPY | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 653 | 19.220 | 0.00 / 0.00 | +0.225 | +0.062 | 0.767 | 0.0118 |
| SPY | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 653 | 19.219 | 0.00 / 0.00 | +0.221 | +0.068 | 0.746 | 0.0117 |
| SPY | sticky_strike_persistence | 653 | 11.220 | 14.73 / 17.15 | -0.001 | -0.002 | 0.500 | 0.0112 |
| SPY | har_rv_ar1_linear | 653 | 11.309 | 15.56 / 15.61 | +0.378 | +0.158 | 0.863 | 0.0112 |
| SPY | pca_factor_var | 653 | 10.369 | 14.75 / 11.28 | +0.377 | +0.152 | 0.866 | 0.0115 |
| SPY | calibrated_ssvi_ar1 | 653 | 27.055 | 0.00 / 0.00 | +0.373 | +0.154 | 0.861 | 0.0163 |
| SPY | gbdt_lightgbm_har_pca | 653 | 9.214 | 15.33 / 17.13 | +0.375 | +0.133 | 0.854 | 0.0111 |
