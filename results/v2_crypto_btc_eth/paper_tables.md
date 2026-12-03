# NAVL-AW-JEPA Out-of-Sample Benchmark Tables

## Table 1: Implied Volatility Surface Forecasting, Arbitrage & True Delta-Vega Hedging

| Model | Family | Params | IV RMSE (%) | Log-w MAE | Masked IV RMSE (%) | Cal Arb (%) | Bfly Arb (%) | Hedge RMSE | Hedge CVaR-95 | Spread Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | ablation | 9,741,071 | 10.110 | 0.2016 | 9.399 | 0.00 | 0.00 | 0.3758 | -0.9324 | 0.0323 |
| v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | ablation | 9,741,071 | 10.069 | 0.2025 | 9.406 | 0.00 | 0.00 | 0.3767 | -0.9339 | 0.0322 |
| v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | ablation | 9,767,883 | 9.052 | 0.2568 | 9.033 | 1.70 | 18.57 | 0.3844 | -0.9249 | 0.0379 |
| v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | ablation | 9,741,071 | 9.905 | 0.1979 | 9.202 | 0.00 | 0.00 | 0.3809 | -0.9345 | 0.0333 |
| v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | ablation | 9,741,071 | 11.611 | 0.3212 | 12.044 | 0.00 | 0.00 | 0.3740 | -0.9150 | 0.0360 |
| v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | ablation | 9,741,071 | 10.090 | 0.2016 | 9.370 | 0.00 | 0.00 | 0.3807 | -0.9352 | 0.0331 |
| v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | baseline_dl | 9,652,982 | 10.552 | 0.2035 | 9.608 | 0.00 | 0.00 | 0.3750 | -0.9232 | 0.0332 |
| v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | baseline_dl | 9,683,090 | 8.147 | 0.2069 | 7.802 | 2.87 | 19.14 | 0.4013 | -0.9593 | 0.0358 |
| v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | navl_aw_jepa | 9,741,071 | 10.083 | 0.2004 | 9.508 | 0.00 | 0.00 | 0.3772 | -0.9295 | 0.0325 |
| v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | navl_aw_jepa | 9,741,071 | 10.092 | 0.2007 | 9.541 | 0.00 | 0.00 | 0.3776 | -0.9336 | 0.0326 |
| v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | navl_aw_jepa | 9,741,071 | 10.140 | 0.2011 | 9.503 | 0.00 | 0.00 | 0.3774 | -0.9323 | 0.0325 |
| sticky_strike_persistence | baseline_floor | 0 | 12.329 | 0.2093 | 10.529 | 18.64 | 0.83 | 0.3492 | -0.9089 | 0.0321 |
| har_rv_ar1_linear | baseline_econ | 0 | 13.148 | 0.2524 | 10.529 | 12.59 | 0.39 | 0.3536 | -0.9114 | 0.0326 |
| pca_factor_var | baseline_econ | 0 | 13.451 | 0.3082 | 12.345 | 5.44 | 0.01 | 0.3445 | -0.9187 | 0.0331 |
| calibrated_ssvi_ar1 | baseline_quant | 0 | 14.659 | 0.2891 | 14.181 | 0.00 | 0.00 | 0.3609 | -0.9232 | 0.0351 |
| gbdt_lightgbm_har_pca | baseline_tabular | 0 | 12.259 | 0.2083 | 10.529 | 18.62 | 0.83 | 0.3493 | -0.9099 | 0.0322 |

## Table 1b: Per-Horizon Breakdown (Surface IV RMSE % & Realized-Vol RMSE)

| Model | IV 5m (%) | IV 20m (%) | IV 75m (%) | IV 5h (%) | RV 5m | RV 20m | RV 75m | RV 5h |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 9.434 | 9.657 | 10.536 | 10.763 | 0.3526 | 0.4057 | 0.4609 | 0.5177 |
| v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 9.406 | 9.636 | 10.476 | 10.712 | 0.3540 | 0.4064 | 0.4634 | 0.5235 |
| v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 8.685 | 8.700 | 9.211 | 9.586 | 0.3481 | 0.3987 | 0.4586 | 0.5053 |
| v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 9.203 | 9.375 | 10.254 | 10.722 | 0.3521 | 0.4136 | 0.5023 | 0.5581 |
| v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 11.277 | 11.294 | 11.715 | 12.142 | 0.3498 | 0.4037 | 0.4591 | 0.5181 |
| v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 9.409 | 9.640 | 10.490 | 10.769 | 0.4019 | 0.4823 | 0.5331 | 0.6403 |
| v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 9.621 | 9.883 | 10.989 | 11.608 | 0.3504 | 0.4091 | 0.4968 | 0.5594 |
| v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 7.816 | 7.761 | 8.331 | 8.652 | 0.3540 | 0.4072 | 0.4715 | 0.5311 |
| v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 9.407 | 9.632 | 10.473 | 10.766 | 0.3499 | 0.3976 | 0.4608 | 0.5112 |
| v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 9.421 | 9.660 | 10.483 | 10.754 | 0.3496 | 0.3979 | 0.4577 | 0.5106 |
| v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 9.464 | 9.721 | 10.540 | 10.786 | 0.3524 | 0.4040 | 0.4622 | 0.5200 |
| sticky_strike_persistence | 10.784 | 11.548 | 12.832 | 13.940 | 0.4034 | 0.4890 | 0.5496 | 0.6584 |
| har_rv_ar1_linear | 11.475 | 12.327 | 13.663 | 14.896 | 0.3512 | 0.4028 | 0.4561 | 0.5115 |
| pca_factor_var | 12.502 | 12.907 | 13.904 | 14.421 | 0.3525 | 0.4018 | 0.4569 | 0.5128 |
| calibrated_ssvi_ar1 | 13.856 | 14.242 | 15.075 | 15.425 | 0.3507 | 0.4011 | 0.4567 | 0.5135 |
| gbdt_lightgbm_har_pca | 10.738 | 11.492 | 12.758 | 13.842 | 0.3469 | 0.3975 | 0.4529 | 0.4932 |

## Table 2: Cross-Modal Liquidity Stress & Negative-GEX vs Positive-GEX Split

| Model | RV RMSE | RV R^2 | Spread RMSE | Spread R^2 | Tail AUROC | Neg-GEX RV | Neg-GEX AUROC | Pos-GEX RV | Pos-GEX AUROC | Stress-Norm rho |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 0.4386 | +0.324 | 0.3558 | +0.299 | 0.883 | 0.4459 | 0.875 | 0.4300 | 0.893 | -0.122 |
| v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 0.4414 | +0.315 | 0.3611 | +0.278 | 0.870 | 0.4485 | 0.855 | 0.4330 | 0.888 | -0.156 |
| v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 0.4318 | +0.344 | 0.3452 | +0.340 | 0.879 | 0.4368 | 0.879 | 0.4259 | 0.878 | +0.197 |
| v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 0.4634 | +0.245 | 0.3655 | +0.261 | 0.865 | 0.4668 | 0.865 | 0.4593 | 0.866 | +0.070 |
| v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 0.4372 | +0.328 | 0.3485 | +0.328 | 0.871 | 0.4429 | 0.878 | 0.4305 | 0.863 | +0.083 |
| v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 0.5216 | +0.043 | 0.4186 | +0.030 | 0.617 | 0.5245 | 0.621 | 0.5182 | 0.617 | +0.136 |
| v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 0.4609 | +0.253 | 0.3658 | +0.259 | 0.877 | 0.4669 | 0.867 | 0.4540 | 0.888 | +0.105 |
| v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 0.4459 | +0.301 | 0.3514 | +0.316 | 0.881 | 0.4536 | 0.869 | 0.4369 | 0.896 | -0.204 |
| v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 0.4342 | +0.337 | 0.3441 | +0.344 | 0.886 | 0.4412 | 0.879 | 0.4259 | 0.893 | +0.193 |
| v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 0.4332 | +0.340 | 0.3472 | +0.333 | 0.886 | 0.4391 | 0.877 | 0.4264 | 0.897 | +0.142 |
| v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 0.4392 | +0.322 | 0.3571 | +0.294 | 0.869 | 0.4451 | 0.856 | 0.4322 | 0.885 | +0.156 |
| sticky_strike_persistence | 0.5332 | -0.000 | 0.4250 | -0.000 | 0.500 | 0.5381 | 0.500 | 0.5275 | 0.500 | -- |
| har_rv_ar1_linear | 0.4345 | +0.336 | 0.3429 | +0.349 | 0.879 | 0.4411 | 0.869 | 0.4268 | 0.890 | -- |
| pca_factor_var | 0.4351 | +0.334 | 0.3435 | +0.347 | 0.879 | 0.4419 | 0.869 | 0.4272 | 0.891 | -- |
| calibrated_ssvi_ar1 | 0.4348 | +0.335 | 0.3427 | +0.350 | 0.879 | 0.4416 | 0.870 | 0.4267 | 0.890 | -- |
| gbdt_lightgbm_har_pca | 0.4263 | +0.361 | 0.3348 | +0.380 | 0.889 | 0.4283 | 0.887 | 0.4239 | 0.890 | -- |

## Table 3: Paired C++20 Moving-Block Bootstrap & Holm-Bonferroni Significance

Positive `Diff (Comp - Primary)` indicates the primary model achieves lower error.

| Metric | Primary | Comparator | Diff (Comp - Primary) | 95% CI | p (raw) | p (Holm) | Backend |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +0.22505 | [-0.79505, +0.99599] | 0.6405 | 1 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.48118 | [-1.43079, +0.28528] | 0.2817 | 1 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -28.60009 | [-34.05995, -20.92933] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -5.05279 | [-8.59011, -0.98141] | 0.007799 | 0.0408 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +25.45136 | [+19.92819, +34.61409] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.37392 | [-0.50977, +1.20601] | 0.3895 | 1 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +9.04708 | [+5.39052, +13.45045] | 0.0004 | 0.0028 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -42.93345 | [-48.34261, -35.33618] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -0.02825 | [-0.70758, +0.65154] | 0.9341 | 1 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +1.01731 | [+0.28883, +1.74075] | 0.006799 | 0.0408 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +65.00359 | [+56.67994, +75.36965] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +80.62715 | [+72.89843, +90.24809] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +84.90514 | [+77.50654, +95.03132] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +122.39851 | [+114.59791, +132.50199] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | +62.90366 | [+54.90004, +73.20333] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +0.00597 | [+0.00404, +0.00773] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | +0.00912 | [+0.00699, +0.01138] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -0.00069 | [-0.00310, +0.00080] | 0.5302 | 1 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | +0.02065 | [+0.01683, +0.02390] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +0.00280 | [+0.00062, +0.00486] | 0.0102 | 0.06119 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.07017 | [+0.06322, +0.07686] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +0.01964 | [+0.01538, +0.02367] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | +0.00770 | [+0.00398, +0.01092] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | +0.00061 | [-0.00168, +0.00270] | 0.5978 | 1 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +0.00671 | [+0.00420, +0.00905] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +0.07900 | [+0.07147, +0.08628] | 9.999e-05 | 0.0015 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -0.00028 | [-0.00243, +0.00182] | 0.7937 | 1 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +0.00019 | [-0.00200, +0.00222] | 0.8623 | 1 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | -0.00024 | [-0.00241, +0.00183] | 0.8187 | 1 | cpp_openmp |
| liq_sq_err | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -0.00661 | [-0.00913, -0.00428] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -0.00106 | [-0.00280, +0.00006] | 0.263 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.00036 | [-0.00243, +0.00066] | 0.762 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | +0.00546 | [+0.00236, +0.01220] | 0.09819 | 0.5891 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | +0.00279 | [+0.00091, +0.00391] | 0.0002 | 0.002 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -0.00240 | [-0.00907, +0.01092] | 0.747 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.00268 | [+0.00087, +0.00307] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | -0.00161 | [-0.00255, -0.00080] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | +0.01873 | [+0.00969, +0.03876] | 0.05199 | 0.364 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | +0.00030 | [-0.00065, +0.00118] | 0.5653 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +0.00014 | [-0.00039, +0.00155] | 0.8409 | 1 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | -0.02033 | [-0.03076, -0.00710] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -0.01723 | [-0.02645, -0.00564] | 9.999e-05 | 0.0015 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -0.02361 | [-0.03458, -0.00615] | 0.0034 | 0.0272 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | -0.01199 | [-0.01829, -0.00371] | 0.0002 | 0.002 | cpp_openmp |
| hedge_sq_pnl | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | -0.02024 | [-0.03067, -0.00706] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -0.09067 | [-1.47977, +1.06207] | 0.8901 | 1 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.68170 | [-2.00972, +0.40100] | 0.2733 | 1 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -26.37568 | [-34.00470, -16.35436] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -6.45109 | [-10.38769, -2.05496] | 0.0037 | 0.0222 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +27.05404 | [+20.41287, +38.40331] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.27176 | [-0.90115, +1.39007] | 0.6407 | 1 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +4.86060 | [+2.30769, +8.14628] | 0.0024 | 0.0168 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -37.83423 | [-45.16856, -28.18386] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -0.45705 | [-1.34957, +0.47491] | 0.3197 | 1 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +1.07443 | [+0.02695, +2.04636] | 0.0372 | 0.186 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +41.82236 | [+30.61490, +55.39298] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +52.48031 | [+42.24351, +65.45674] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +71.22315 | [+62.35887, +84.78584] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +115.29895 | [+103.70786, +128.77462] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | +40.55532 | [+29.57623, +54.00581] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +0.46694 | [-1.03519, +1.60657] | 0.4927 | 0.9853 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.33919 | [-2.12153, +1.03831] | 0.6642 | 0.9853 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -31.85176 | [-44.53818, -19.97877] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -5.95116 | [-11.78817, +0.34016] | 0.05469 | 0.2735 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +23.36784 | [+14.69639, +33.16001] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +1.30979 | [-0.19297, +3.01028] | 0.1096 | 0.4384 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +6.17706 | [+1.80115, +11.49943] | 0.0139 | 0.08339 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -45.43922 | [-57.47694, -33.94559] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | +0.81547 | [-0.21509, +1.82771] | 0.1172 | 0.4384 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +1.76940 | [+0.63905, +2.78082] | 0.0017 | 0.0119 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +55.73260 | [+41.70829, +71.40180] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +69.85247 | [+59.49515, +82.68522] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +77.36553 | [+65.55882, +90.02014] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +122.79860 | [+111.12133, +136.38667] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_20m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | +54.13797 | [+40.21723, +69.96426] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | +1.19114 | [-0.16655, +2.46132] | 0.07759 | 0.3104 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.00149 | [-1.35604, +1.18529] | 0.9975 | 1 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -34.66179 | [-46.38852, -22.25867] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -4.79076 | [-9.15210, -0.21628] | 0.0354 | 0.177 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +21.46623 | [+12.22853, +33.05033] | 0.0003 | 0.0024 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.94465 | [-0.42192, +2.41972] | 0.1867 | 0.56 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +9.21162 | [+3.33062, +15.55492] | 0.005099 | 0.0357 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -48.50275 | [-60.15881, -35.61228] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | +0.13611 | [-0.93394, +1.14706] | 0.8013 | 1 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | +1.47265 | [+0.44607, +2.66426] | 0.0104 | 0.06239 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +74.75988 | [+58.81999, +93.95085] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +91.48891 | [+76.12900, +109.50730] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +93.01231 | [+77.69115, +111.72650] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +129.22165 | [+113.39404, +148.44027] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_75m | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | +72.39213 | [+56.26788, +92.09561] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -0.90972 | [-2.52051, +0.42407] | 0.237 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -1.70152 | [-3.24988, -0.31348] | 0.0232 | 0.1392 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -32.70107 | [-38.77493, -21.86997] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | -2.07016 | [-7.78504, +3.31336] | 0.457 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +18.50377 | [+12.16578, +31.56581] | 0.0017 | 0.0119 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -0.21823 | [-1.86405, +1.35136] | 0.7955 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | +15.36955 | [+10.27727, +22.16450] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | -49.30185 | [-55.41592, -38.54874] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | -0.84298 | [-2.18523, +0.85396] | 0.2755 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | -0.18123 | [-1.27167, +1.12962] | 0.7708 | 1 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +91.02359 | [+77.26179, +106.46442] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +110.72031 | [+95.57724, +128.64651] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +95.04440 | [+82.62286, +113.40343] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +125.59993 | [+111.55583, +144.29891] | 9.999e-05 | 0.0015 | cpp_openmp |
| iv_sq_err_5h | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | gbdt_lightgbm_har_pca | +87.54152 | [+73.68650, +102.43907] | 9.999e-05 | 0.0015 | cpp_openmp |

## Table 4: Multi-Seed Aggregate Summary (Mean +/- Std across Seeds)

| Model Group | Seeds | IV RMSE (%) | Cal/Bfly Arb (%) | RV R^2 | Spread R^2 | Tail AUROC | Hedge RMSE | Hedge CVaR-95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2_primary_essvi_har_polar005 | 3 | 10.105 +/- 0.031 | 0.00 / 0.00 | +0.333 +/- 0.010 | +0.324 +/- 0.026 | 0.880 +/- 0.010 | 0.3774 +/- 0.0002 | -0.9318 +/- 0.0021 |

## Table 5: Per-Asset Out-of-Sample Generalization Breakdown

| Asset | Model | Windows | IV RMSE (%) | Cal/Bfly Arb (%) | RV R^2 | Spread R^2 | Tail AUROC | Hedge RMSE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BTC | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 1024 | 6.830 | 0.00 / 0.00 | +0.287 | +0.274 | 0.869 | 0.1857 |
| BTC | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 1024 | 6.838 | 0.00 / 0.00 | +0.290 | +0.272 | 0.866 | 0.1886 |
| BTC | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 1024 | 7.899 | 3.22 / 18.15 | +0.324 | +0.317 | 0.861 | 0.1820 |
| BTC | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 1024 | 6.634 | 0.00 / 0.00 | +0.213 | +0.211 | 0.856 | 0.1883 |
| BTC | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 1024 | 10.089 | 0.00 / 0.00 | +0.313 | +0.304 | 0.850 | 0.1867 |
| BTC | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 1024 | 6.768 | 0.00 / 0.00 | +0.043 | +0.038 | 0.624 | 0.1937 |
| BTC | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 1024 | 6.889 | 0.00 / 0.00 | +0.200 | +0.196 | 0.830 | 0.1842 |
| BTC | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 1024 | 6.008 | 5.33 / 18.53 | +0.274 | +0.280 | 0.845 | 0.1843 |
| BTC | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 1024 | 6.833 | 0.00 / 0.00 | +0.309 | +0.315 | 0.866 | 0.1881 |
| BTC | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 1024 | 6.777 | 0.00 / 0.00 | +0.324 | +0.320 | 0.860 | 0.1863 |
| BTC | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 1024 | 6.809 | 0.00 / 0.00 | +0.292 | +0.281 | 0.848 | 0.1874 |
| BTC | sticky_strike_persistence | 1024 | 8.135 | 14.23 / 0.58 | -0.001 | -0.001 | 0.500 | 0.1698 |
| BTC | har_rv_ar1_linear | 1024 | 8.811 | 8.86 / 0.35 | +0.308 | +0.327 | 0.866 | 0.1798 |
| BTC | pca_factor_var | 1024 | 10.279 | 3.01 / 0.01 | +0.308 | +0.325 | 0.866 | 0.1572 |
| BTC | calibrated_ssvi_ar1 | 1024 | 10.196 | 0.00 / 0.00 | +0.308 | +0.327 | 0.867 | 0.1777 |
| BTC | gbdt_lightgbm_har_pca | 1024 | 8.095 | 14.18 / 0.58 | +0.350 | +0.361 | 0.876 | 0.1702 |
| ETH | v2_a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 1024 | 13.317 | 0.00 / 0.00 | +0.332 | +0.295 | 0.876 | 0.5301 |
| ETH | v2_a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 1024 | 13.225 | 0.00 / 0.00 | +0.315 | +0.263 | 0.841 | 0.5316 |
| ETH | v2_a3_unconstrained_mlp_har_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 1024 | 10.478 | 0.22 / 19.05 | +0.338 | +0.326 | 0.864 | 0.5337 |
| ETH | v2_a4_supervised_same_backbone_essvi_har_seed13/supervised_same_backbone_base_8m_seed13 | 1024 | 12.932 | 0.00 / 0.00 | +0.240 | +0.228 | 0.849 | 0.5368 |
| ETH | v2_a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 1024 | 13.295 | 0.00 / 0.00 | +0.336 | +0.327 | 0.873 | 0.5238 |
| ETH | v2_a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 1024 | 13.319 | 0.00 / 0.00 | +0.059 | +0.036 | 0.617 | 0.5353 |
| ETH | v2_baseline_transformer_essvi_har_seed13/transformer_ssvi_base_8m_seed13 | 1024 | 13.735 | 0.00 / 0.00 | +0.253 | +0.241 | 0.850 | 0.5295 |
| ETH | v2_baseline_transformer_mlp_har_seed13/transformer_base_8m_seed13 | 1024 | 10.347 | 0.48 / 19.59 | +0.291 | +0.280 | 0.852 | 0.5526 |
| ETH | v2_primary_essvi_har_polar005_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 1024 | 13.293 | 0.00 / 0.00 | +0.335 | +0.332 | 0.873 | 0.5315 |
| ETH | v2_primary_essvi_har_polar005_seed29/base_8m_polar_reg_ou_gmm_multimodal_seed29 | 1024 | 13.280 | 0.00 / 0.00 | +0.333 | +0.319 | 0.860 | 0.5321 |
| ETH | v2_primary_essvi_har_polar005_seed47/base_8m_polar_reg_ou_gmm_multimodal_seed47 | 1024 | 13.369 | 0.00 / 0.00 | +0.325 | +0.297 | 0.868 | 0.5312 |
| ETH | sticky_strike_persistence | 1024 | 16.507 | 23.35 / 1.02 | -0.000 | -0.000 | 0.500 | 0.4999 |
| ETH | har_rv_ar1_linear | 1024 | 17.360 | 16.48 / 0.46 | +0.339 | +0.341 | 0.881 | 0.5035 |
| ETH | pca_factor_var | 1024 | 16.653 | 7.47 / 0.02 | +0.337 | +0.342 | 0.881 | 0.4982 |
| ETH | calibrated_ssvi_ar1 | 1024 | 19.022 | 0.00 / 0.00 | +0.339 | +0.343 | 0.883 | 0.5157 |
| ETH | gbdt_lightgbm_har_pca | 1024 | 16.379 | 23.35 / 1.02 | +0.352 | +0.354 | 0.897 | 0.5001 |
