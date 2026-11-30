# NAVL-AW-JEPA Out-of-Sample Benchmark Tables

## Table 1: Implied Volatility Surface Forecasting, Arbitrage & True Delta-Vega Hedging

| Model | Family | Params | IV RMSE (%) | Log-w MAE | Masked IV RMSE (%) | Cal Arb (%) | Bfly Arb (%) | Hedge RMSE | Hedge CVaR-95 | Spread Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | ablation | 9,723,354 | 9.571 | 0.2340 | 9.214 | 0.00 | 0.00 | 0.4311 | -0.5844 | 0.0415 |
| a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | ablation | 9,723,354 | 9.956 | 0.2448 | 10.078 | 0.00 | 0.00 | 0.4497 | -0.6048 | 0.0428 |
| a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | ablation | 9,723,354 | 9.585 | 0.2359 | 9.333 | 0.00 | 0.00 | 0.4324 | -0.5806 | 0.0419 |
| a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | ablation | 9,723,354 | 10.177 | 0.2505 | 10.519 | 0.00 | 0.00 | 0.4491 | -0.5683 | 0.0431 |
| a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | ablation | 9,723,354 | 10.254 | 0.2508 | 10.841 | 0.00 | 0.00 | 0.4432 | -0.5777 | 0.0431 |
| a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | ablation | 9,723,354 | 10.062 | 0.2504 | 10.137 | 0.00 | 0.00 | 0.4327 | -0.5726 | 0.0387 |
| a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | ablation | 9,762,763 | 8.787 | 0.2373 | 9.572 | 1.00 | 12.99 | 0.4248 | -0.5645 | 0.0415 |
| a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | ablation | 9,723,354 | 9.633 | 0.2308 | 9.097 | 0.00 | 0.00 | 0.4090 | -0.5681 | 0.0389 |
| a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | ablation | 9,723,354 | 11.274 | 0.2834 | 11.568 | 0.00 | 0.00 | 0.3992 | -0.5899 | 0.0418 |
| a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | ablation | 9,723,354 | 10.111 | 0.2531 | 10.477 | 0.00 | 0.00 | 0.4622 | -0.6053 | 0.0447 |
| baseline_transformer_seed13/transformer_base_8m_seed13 | baseline_dl | 9,678,386 | 8.579 | 0.2286 | 8.444 | 1.59 | 18.87 | 0.4164 | -0.5729 | 0.0405 |
| baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | baseline_dl | 9,638,305 | 10.194 | 0.2483 | 9.769 | 0.00 | 0.00 | 0.4238 | -0.6014 | 0.0410 |
| primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | navl_aw_jepa | 9,723,354 | 10.327 | 0.2532 | 10.539 | 0.00 | 0.00 | 0.4487 | -0.5849 | 0.0424 |
| sticky_strike_persistence | baseline_floor | 0 | 10.781 | 0.2000 | 8.875 | 7.19 | 0.92 | 0.3757 | -0.5947 | 0.0333 |
| har_rv_ar1_linear | baseline_econ | 0 | 10.824 | 0.2002 | 8.875 | 4.02 | 0.49 | 0.3837 | -0.5892 | 0.0335 |
| pca_factor_var | baseline_econ | 0 | 11.425 | 0.2452 | 10.344 | 2.48 | 0.02 | 0.3978 | -0.5950 | 0.0353 |
| calibrated_ssvi_ar1 | baseline_quant | 0 | 12.527 | 0.2330 | 12.305 | 0.00 | 0.00 | 0.3952 | -0.5857 | 0.0351 |

## Table 1b: Per-Horizon Breakdown (Surface IV RMSE % & Realized-Vol RMSE)

| Model | IV 5m (%) | IV 20m (%) | IV 75m (%) | IV 5h (%) | RV 5m | RV 20m | RV 75m | RV 5h |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 9.258 | 9.363 | 9.626 | 10.017 | 0.3054 | 0.3610 | 0.4249 | 0.5048 |
| a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | 9.743 | 9.751 | 9.966 | 10.350 | 0.3198 | 0.3784 | 0.4427 | 0.5222 |
| a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 9.238 | 9.331 | 9.617 | 10.126 | 0.3111 | 0.3655 | 0.4237 | 0.5073 |
| a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | 10.037 | 10.034 | 10.209 | 10.423 | 0.3047 | 0.3710 | 0.4404 | 0.5211 |
| a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | 10.088 | 10.082 | 10.299 | 10.539 | 0.3235 | 0.3848 | 0.4486 | 0.5459 |
| a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | 9.994 | 10.063 | 10.054 | 10.136 | 0.3406 | 0.3978 | 0.4643 | 0.5720 |
| a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 8.796 | 8.603 | 8.803 | 8.941 | 0.3100 | 0.3688 | 0.4452 | 0.5254 |
| a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | 9.290 | 9.367 | 9.634 | 10.211 | 0.3141 | 0.3916 | 0.4799 | 0.5567 |
| a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 11.361 | 11.095 | 11.275 | 11.364 | 0.3133 | 0.3818 | 0.4513 | 0.5421 |
| a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 9.956 | 9.952 | 10.135 | 10.394 | 0.3370 | 0.4087 | 0.4764 | 0.5843 |
| baseline_transformer_seed13/transformer_base_8m_seed13 | 8.352 | 8.453 | 8.559 | 8.937 | 0.3184 | 0.3860 | 0.4726 | 0.5436 |
| baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | 9.871 | 9.948 | 10.227 | 10.708 | 0.3078 | 0.3942 | 0.4714 | 0.5398 |
| primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 10.153 | 10.133 | 10.377 | 10.635 | 0.3151 | 0.3739 | 0.4444 | 0.5257 |
| sticky_strike_persistence | 9.547 | 10.180 | 11.066 | 12.149 | 0.3327 | 0.4081 | 0.4875 | 0.6111 |
| har_rv_ar1_linear | 9.651 | 10.254 | 11.105 | 12.122 | 0.2942 | 0.3497 | 0.4106 | 0.4884 |
| pca_factor_var | 10.806 | 11.030 | 11.583 | 12.226 | 0.2930 | 0.3494 | 0.4097 | 0.4878 |
| calibrated_ssvi_ar1 | 12.213 | 12.337 | 12.599 | 12.945 | 0.2931 | 0.3498 | 0.4102 | 0.4875 |

## Table 2: Cross-Modal Liquidity Stress & Negative-GEX vs Positive-GEX Split

| Model | RV RMSE | RV R^2 | Spread RMSE | Spread R^2 | Tail AUROC | Neg-GEX RV | Neg-GEX AUROC | Pos-GEX RV | Pos-GEX AUROC | Stress-Norm rho |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | 0.4059 | +0.258 | 0.3713 | +0.239 | 0.841 | 0.4057 | 0.848 | 0.4061 | 0.833 | +0.053 |
| a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | 0.4225 | +0.196 | 0.3826 | +0.192 | 0.823 | 0.4209 | 0.827 | 0.4243 | 0.819 | +0.043 |
| a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | 0.4084 | +0.249 | 0.3753 | +0.222 | 0.840 | 0.4079 | 0.848 | 0.4091 | 0.831 | +0.007 |
| a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | 0.4171 | +0.217 | 0.3711 | +0.240 | 0.822 | 0.4171 | 0.830 | 0.4171 | 0.815 | +0.003 |
| a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | 0.4336 | +0.153 | 0.3842 | +0.185 | 0.825 | 0.4350 | 0.829 | 0.4320 | 0.822 | +0.031 |
| a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | 0.4520 | +0.080 | 0.4127 | +0.060 | 0.695 | 0.4533 | 0.717 | 0.4506 | 0.676 | -0.010 |
| a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | 0.4202 | +0.205 | 0.3765 | +0.218 | 0.832 | 0.4155 | 0.846 | 0.4252 | 0.817 | +0.020 |
| a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | 0.4451 | +0.108 | 0.3945 | +0.141 | 0.842 | 0.4473 | 0.835 | 0.4427 | 0.850 | +0.057 |
| a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | 0.4305 | +0.165 | 0.3821 | +0.194 | 0.808 | 0.4308 | 0.814 | 0.4302 | 0.800 | +0.050 |
| a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | 0.4607 | +0.044 | 0.4165 | +0.043 | 0.597 | 0.4605 | 0.614 | 0.4609 | 0.579 | +0.008 |
| baseline_transformer_seed13/transformer_base_8m_seed13 | 0.4385 | +0.134 | 0.3883 | +0.168 | 0.832 | 0.4353 | 0.836 | 0.4419 | 0.829 | -0.033 |
| baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | 0.4369 | +0.140 | 0.3878 | +0.170 | 0.835 | 0.4383 | 0.826 | 0.4355 | 0.844 | -0.038 |
| primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | 0.4222 | +0.197 | 0.3743 | +0.227 | 0.828 | 0.4203 | 0.828 | 0.4242 | 0.830 | +0.000 |
| sticky_strike_persistence | 0.4713 | -0.000 | 0.4258 | -0.001 | 0.500 | 0.4741 | 0.500 | 0.4682 | 0.500 | -- |
| har_rv_ar1_linear | 0.3924 | +0.307 | 0.3516 | +0.318 | 0.856 | 0.3921 | 0.851 | 0.3928 | 0.863 | -- |
| pca_factor_var | 0.3917 | +0.309 | 0.3516 | +0.318 | 0.856 | 0.3912 | 0.851 | 0.3923 | 0.863 | -- |
| calibrated_ssvi_ar1 | 0.3918 | +0.309 | 0.3519 | +0.316 | 0.857 | 0.3911 | 0.851 | 0.3926 | 0.864 | -- |

## Table 3: Paired C++20 Moving-Block Bootstrap & Holm-Bonferroni Significance

Positive `Diff (Comp - Primary)` indicates the primary model achieves lower error.

| Metric | Primary | Comparator | Diff (Comp - Primary) | 95% CI | p (raw) | p (Holm) | Backend |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -15.12826 | [-20.67155, -10.88316] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | -8.40513 | [-11.99622, -5.75719] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -14.61315 | [-20.07294, -10.40262] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | -3.32092 | [-5.97578, -0.99650] | 0.008199 | 0.041 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | -2.30383 | [-4.84489, +0.26440] | 0.07839 | 0.1568 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | -8.31411 | [-15.18139, -2.07153] | 0.0162 | 0.06479 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -30.33907 | [-38.34162, -24.67286] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | -14.00634 | [-18.71021, -9.82205] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +16.06855 | [+11.84916, +20.64465] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -4.91589 | [-11.64942, -0.09531] | 0.1081 | 0.1568 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | -34.14868 | [-42.07351, -28.11287] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | -3.69708 | [-7.23653, -0.53715] | 0.0323 | 0.09689 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +19.10350 | [+10.52298, +28.65862] | 0.0002 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +16.65514 | [+8.78622, +25.34542] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +27.81529 | [+19.29623, +37.17455] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +54.22713 | [+43.90975, +65.72373] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -0.00787 | [-0.01255, -0.00404] | 0.0005 | 0.003 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | +0.00331 | [-0.00123, +0.00749] | 0.1431 | 0.3243 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.00532 | [-0.01064, -0.00180] | 0.0281 | 0.1124 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | -0.00334 | [-0.00748, +0.00075] | 0.1081 | 0.3243 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | +0.00865 | [+0.00458, +0.01274] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | +0.02812 | [+0.02096, +0.03457] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -0.00000 | [-0.00385, +0.00432] | 0.9996 | 0.9996 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | +0.01769 | [+0.01295, +0.02217] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +0.00652 | [+0.00172, +0.01098] | 0.005999 | 0.03 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.03367 | [+0.02530, +0.04026] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | +0.01237 | [+0.00647, +0.01788] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | +0.01147 | [+0.00663, +0.01652] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +0.04251 | [+0.03404, +0.05019] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -0.02036 | [-0.02481, -0.01662] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -0.02065 | [-0.02511, -0.01683] | 9.999e-05 | 0.0016 | cpp_openmp |
| liq_sq_err | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | -0.02048 | [-0.02494, -0.01673] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -0.01548 | [-0.01972, -0.01263] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | +0.00090 | [-0.00304, +0.00419] | 0.6528 | 1 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -0.01435 | [-0.01814, -0.01099] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | +0.00033 | [-0.00234, +0.00528] | 0.9016 | 1 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | -0.00491 | [-0.01133, -0.00362] | 0.09959 | 0.2988 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | -0.01414 | [-0.02339, -0.00889] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -0.02086 | [-0.02756, -0.02006] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | -0.03405 | [-0.04174, -0.02966] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | -0.04198 | [-0.05047, -0.03051] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | +0.01226 | [+0.00753, +0.01684] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | -0.02799 | [-0.03417, -0.02383] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | -0.02175 | [-0.02424, -0.01463] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | -0.06019 | [-0.07030, -0.05081] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -0.05415 | [-0.06350, -0.04545] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | -0.04312 | [-0.04954, -0.03274] | 9.999e-05 | 0.0016 | cpp_openmp |
| hedge_sq_pnl | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | -0.04514 | [-0.05275, -0.03825] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -17.73817 | [-23.56586, -13.16259] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | -11.21672 | [-15.47341, -7.90305] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -18.49621 | [-24.28784, -14.12403] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | -3.30999 | [-6.41099, -0.82835] | 0.0202 | 0.101 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | -2.33442 | [-5.41330, +0.65658] | 0.1276 | 0.4304 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | -9.58104 | [-16.92787, -3.07065] | 0.008099 | 0.0486 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -28.00674 | [-36.49991, -21.19455] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | -16.53922 | [-21.46168, -12.47583] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +19.50653 | [+14.47055, +24.44813] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -5.24101 | [-12.40002, -0.16729] | 0.1076 | 0.4304 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | -35.78950 | [-44.84373, -28.91889] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | -7.57238 | [-12.09158, -3.62713] | 0.0004 | 0.0032 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +0.26165 | [-8.66165, +10.38157] | 0.9544 | 1 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | -1.17599 | [-9.24306, +8.16854] | 0.7939 | 1 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +15.60081 | [+6.32423, +25.31182] | 0.0021 | 0.0147 | cpp_openmp |
| iv_sq_err_5m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +53.74494 | [+42.58007, +66.89511] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -15.70797 | [-21.40161, -11.12185] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | -8.40744 | [-12.33975, -5.36659] | 0.0003 | 0.0027 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -15.96334 | [-21.55042, -11.55473] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | -2.63482 | [-5.67118, -0.05528] | 0.06829 | 0.4098 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | -1.76517 | [-4.61847, +1.02882] | 0.2206 | 0.6689 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | -4.87444 | [-12.06336, +2.18785] | 0.188 | 0.6689 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -29.67479 | [-38.05860, -23.25252] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | -16.71362 | [-22.21054, -12.23768] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +16.16815 | [+11.70671, +21.40270] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -4.18251 | [-11.67183, +1.02089] | 0.2153 | 0.6689 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | -32.29430 | [-40.92517, -25.96199] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | -5.17463 | [-9.38839, -1.45835] | 0.012 | 0.08399 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +8.90213 | [-1.80891, +21.22677] | 0.1338 | 0.6689 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +7.40032 | [-1.77474, +18.17020] | 0.1467 | 0.6689 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +18.53757 | [+8.04821, +29.30469] | 0.0008999 | 0.007199 | cpp_openmp |
| iv_sq_err_20m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +53.05690 | [+40.99205, +66.91318] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -15.08961 | [-21.49100, -10.09514] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | -8.35382 | [-12.33281, -5.25631] | 0.0002 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -14.84883 | [-21.05002, -10.23977] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | -3.83301 | [-6.82821, -1.32527] | 0.008699 | 0.0435 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | -2.64046 | [-5.64555, +0.53158] | 0.09809 | 0.1962 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | -8.18230 | [-15.38997, -1.38660] | 0.0237 | 0.07109 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -31.52526 | [-41.08294, -24.78893] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | -15.10387 | [-20.84187, -10.48320] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +15.06863 | [+10.37650, +19.92463] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -4.04194 | [-11.60316, +1.26250] | 0.2395 | 0.2395 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | -35.45448 | [-45.49576, -28.59391] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | -5.32087 | [-9.71072, -1.53858] | 0.0111 | 0.0444 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +20.02098 | [+8.71283, +31.87727] | 0.0019 | 0.0114 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +19.09492 | [+9.30415, +30.29680] | 0.0008999 | 0.006299 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +27.92979 | [+17.70797, +39.47054] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_75m | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +53.49856 | [+40.74392, +66.80414] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_noreg_seed13/base_8m_none_ou_gmm_multimodal_seed13 | -11.56575 | [-17.93583, -6.37253] | 0.0005 | 0.0045 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_rdmreg_seed13/base_8m_rdm_reg_ou_gmm_multimodal_seed13 | -5.07475 | [-9.09256, -1.91318] | 0.008299 | 0.0498 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a1_sigreg_seed13/base_8m_sig_reg_ou_gmm_multimodal_seed13 | -8.35293 | [-14.92384, -2.94190] | 0.008499 | 0.0498 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_aw2_seed13/base_8m_polar_reg_aw2_multimodal_seed13 | -2.48331 | [-5.52227, +0.21363] | 0.09359 | 0.2808 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_mse_seed13/base_8m_polar_reg_mse_multimodal_seed13 | -2.96535 | [-6.00913, -0.05248] | 0.05079 | 0.2032 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a2_w2_seed13/base_8m_polar_reg_w2_multimodal_seed13 | -10.16327 | [-17.85336, -3.73068] | 0.005899 | 0.0413 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a3_unconstrained_mlp_jepa_seed13/unconstrained_mlp_jepa_base_8m_polar_reg_ou_gmm_seed13 | -31.56038 | [-40.34691, -24.61877] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a4_supervised_same_backbone_seed13/supervised_same_backbone_base_8m_seed13 | -10.00171 | [-15.75969, -4.74519] | 0.0005 | 0.0045 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_micro_only_seed13/base_8m_polar_reg_ou_gmm_micro_only_seed13 | +13.83324 | [+8.55539, +19.47727] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | a5_surface_only_seed13/base_8m_polar_reg_ou_gmm_surface_only_seed13 | -2.66010 | [-10.17464, +3.46393] | 0.4481 | 0.8961 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_seed13/transformer_base_8m_seed13 | -33.21802 | [-41.91145, -26.06407] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | baseline_transformer_ssvi_seed13/transformer_ssvi_base_8m_seed13 | -0.08409 | [-4.50711, +4.19664] | 0.9678 | 0.9678 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | sticky_strike_persistence | +48.67167 | [+34.12335, +66.70334] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | har_rv_ar1_linear | +41.97771 | [+29.37291, +57.40593] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | pca_factor_var | +46.32300 | [+32.50676, +62.57224] | 9.999e-05 | 0.0016 | cpp_openmp |
| iv_sq_err_5h | primary_base8m_ougmm_seed13/base_8m_polar_reg_ou_gmm_multimodal_seed13 | calibrated_ssvi_ar1 | +57.79253 | [+44.82174, +72.84046] | 9.999e-05 | 0.0016 | cpp_openmp |
