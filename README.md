<div align="center">

# Fin-JEPA

**When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic JEPA**

*1,265 controlled CPU synthetic runs · 49-model held-out cryptocurrency benchmark (`BTC+ETH`, 4,096 test windows, SHA-256 verified) · Separate 9-model U.S. equities liquidity study (`SPY+QQQ`, `B = 512`)*

[![Paper PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![CI](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/fin_jepa_native.cpp)
[![Triton](https://img.shields.io/badge/Triton-GPU%20Kernels-76B900?logo=nvidia&logoColor=white)](src/fin_jepa/kernels/triton_ops.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#three-observed-regularization-regimes"><strong>Findings</strong></a> &nbsp;&middot;&nbsp;
  <a href="#implementation-faithful-theoretical-results"><strong>Theory</strong></a> &nbsp;&middot;&nbsp;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &nbsp;&middot;&nbsp;
  <a href="#held-out-crypto-benchmark-49-models"><strong>Crypto Benchmark</strong></a> &nbsp;&middot;&nbsp;
  <a href="#separate-us-equities-liquidity-study-9-models-b--512"><strong>Equities Study</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a>
</p>

</div>

---

## Three Observed Regularization Regimes

Anti-collapse regularizers for Joint-Embedding Predictive Architectures (JEPAs) — LeJEPA's isotropic Epps–Pulley penalty (`SIGReg`, Balestriero & LeCun, `arXiv:2511.08544`) and the non-isotropic radial–angular penalty (`PolarReg`, Das & Chaudhari, `arXiv:2611.31216`) — are commonly compared at fixed nominal weights `λ` under the assumption that stronger regularization monotonically improves representations. Across **1,265 controlled CPU synthetic runs**, a **49-model real-market cryptocurrency benchmark** (`NAVL-AW-JEPA`, `9,741,071` parameters, 8-bar context, `16×12` options grid, `32×8` microstructure, joint end-to-end multi-task optimization), and a **separate 9-model U.S. equities liquidity study** (`SPY+QQQ`, `micro_only`, `B = 512`), we observe three distinct regularization regimes within the investigated probabilistic JEPA configurations (rather than claiming a universal phase law):

1. **Sub-critical backfiring:** Weak regularization calibrated to step-0 gradient ratio `γ₀ ≈ 0.05` worsens collapse *below* unregularized training (`NoReg`: `12.8 ± 3.5` rank) for both `PolarReg 3/2` (`3.0 ± 0.6`, frozen-probe Spread `R² = +0.111`) and `SIGReg` (`6.2 ± 4.7`; collapsing on Seeds 13 and 29 to `2.96` and `4.02` rank and shrinking norm on Seed 47 to `0.19`).
2. **High effective rank with reduced linear probe accessibility ("noise-washing"):** Uncalibrated `SIGReg` (`λ = 0.05`, `γ₀ ≈ 16.0` at `B = 1024`) reaches `60.2 / 64` effective rank while yielding weak frozen-`z_t` Ridge probe scores (`Spread R² = +0.105 ± 0.005`, `RV R² = +0.150`, AUROC `0.738`). This degradation is **partially masked in end-to-end metrics** (`−0.12` to `−0.14` Spread `R²` gap between the full liquidity head and the skip-free frozen-`z_t` probe), consistent with compensation by the causal HAR residual skip connection (isolating the skip connection's unique causal share requires a matched no-skip ablation). Linear probes measure linear accessibility of evaluated liquidity targets and do not rule out nonlinearly encoded or non-liquidity information.
3. **High-rank, high-probe non-isotropic regime:** Front-loaded `High → Low PolarReg 3/2` (`48.3 ± 4.1` rank, pinned `||z|| = 7.85 ± 0.12`, 3/3 positive stress–norm Spearman `ρ`) and `polar_naive` (`51.6 ± 1.1` rank, drifting `||z|| = 2.82 ± 1.77`) preserve both high effective rank and strong skip-free frozen-`z_t` Ridge probes (`Probe Spread R² = +0.281` / `+0.321`, `Probe RV R² = +0.267` / `+0.309`). Notably, `γ₀` alone is not a sufficient statistic across regularizer families: `polar_naive` starts at `γ₀ ≈ 10.04` yet self-attenuates in our logged probes to `γ_t = 0.065–0.090` by step `3,749`.

![Observed regularization regimes and full-head vs frozen-probe divergence](results/figures/fig1_three_regime_phase.png)

---

## Implementation-Faithful Theoretical Results

Section 3.3 of the revised manuscript establishes four implementation-faithful results (all verified numerically via PyTorch autograd and SciPy directly against [`src/fin_jepa/losses/polar_reg.py`](src/fin_jepa/losses/polar_reg.py) without additional training):

1. **Discrete 17-knot `SIGReg` quadrature periodicity & exact Bessel-function spherical-average decay (Theorem 1):** Separating continuous infinite-domain decay ($F_\infty(s) = \sqrt{\pi} s e^{-s^2/4}$) and truncated continuous decay ($O(s^{-1} e^{-t_{\max}^2})$) from the implemented 17-knot uniform trapezoidal quadrature on $[-5, 5]$ ($\Delta t = 0.625$, $S = 256$ random slices):
   - On any fixed slice, the discrete per-sample gradient does **not** vanish as $|s| \to \infty$; it is **strictly periodic** with fundamental period $T_s = 2\pi/\Delta t = 16\pi/5 \approx 10.0531$, **reverses sign (becoming repulsive)** on every odd half-period $(5.027, 10.053)$, and is **uniformly bounded** globally by $\frac{1}{B}\|\nabla_\mu \mathcal{L}_{\mathrm{SIG}}^{\mathrm{quad}}\|_2 \le C_{\mathrm{quad}} := 2\sum_{k=0}^{16} a_k |t_k| e^{-t_k^2} \approx 1.8642$.
   - Averaging the discrete 17-knot gradient over isotropic slices $v \sim \mathrm{Unif}(\mathbb{S}^{d-1})$ yields an exact closed-form **Bessel-function identity** scaling as $O(R^{-(d-1)/2})$: for $d = 64$, the expected radial restoring pull decays as **$O(R^{-31.5})$** — peaking at $+0.122$ near $R = 8.1$, dropping to $+2.4 \times 10^{-3}$ at $R = 40$ (already below the exact $S = 256$ Monte Carlo standard error $\pm 6.7 \times 10^{-3}$), and falling below $2.1 \times 10^{-7}$ for $R \ge 60$. This discrete geometry is directly consistent with our observed Seed-47 `SIGReg γ₀ = 0.30` mean-shift runaway (`||z|| = 1,011.14`, `η_μ = 1.000`, `Probe Spread R² = +0.064`; 1/3 seeds).
2. **Exact detached-target `PolarReg` radial derivative & linear restoring lower bound (Proposition 2):** Retaining the angular cosine factor $c_i := \langle u_i, \hat{u}_i \rangle = (1 + \eta_a^2\alpha^2\|g_i\|_2^2)^{-1/2} \in (0, 1]$ gives $\frac{\partial \mathcal{L}_{\mathrm{Polar}}}{\partial r_i} = \frac{2}{Bd}\big[(1 + (\eta_r - 1)c_i)r_i - \eta_r c_i r_i^*\big]$, yielding universal linear restoring bounds $\frac{2}{Bd}(r_i - \eta_r r_i^*) \le \frac{\partial \mathcal{L}_{\mathrm{Polar}}}{\partial r_i} \le \frac{2\eta_r}{Bd} r_i$ for all $\eta_r \ge 1, \eta_a \ge 0$, inward strengthening when $\hat{r}_i < 0$ ($r_i > \frac{3}{2} r_i^*$ at $\eta_r = 3$), and unbounded linear large-mean-shift pull (explicitly distinguished from second-moment-normalized AdamW updates).
3. **Embedding-space subspace invariance & parameter-space NTK caveat (Proposition 1):** Both detached-target `PolarReg` and `polar_naive` satisfy $P_{V^\perp}\nabla_{z_i}\mathcal{L}_{\mathrm{reg}}(Z) = 0$ on proper subspaces $V \subsetneq \mathbb{R}^d$ (with explicit $\epsilon_{\mathrm{norm}} = 10^{-6}$, degenerate-denominator $\alpha = 0$, and conditional local $O(\epsilon)$ Lipschitz scaling), while full neural-network parameter updates act through the NTK operator $J_\theta J_\theta^\top$ and can still inject orthogonal components.
4. **Fixed-distribution `SIGReg` batch-size scaling (Proposition 3):** Holding data distribution, weights, and slice count fixed, `SIGReg`'s Frobenius gradient ratio scales as $\Theta_p(B)$ under non-null population discrepancy and $O_p(\sqrt{B})$ under the isotropic Gaussian null, whereas `PolarReg` is $O_p(1)$.

![Discrete 17-knot SIGReg aliasing, d=64 Bessel spherical-average decay, and cross-market evidence](results/figures/fig4_sigreg_failure_modes.png)

---

## Controlled Interventions & Scoped Empirical Mechanisms

- **Finite-time path dependence under matched nominal and LR-weighted exposure:** Swapping only the first 600 steps between front-loaded (`High → Low`) and back-loaded (`Low → High`) `PolarReg 3/2` — with identical initial weights, initial optimizer/EMA states, minibatch streams, constant LR and disabled EMA warmup on `[0, 600)`, `3,150` common trailing steps, and machine-identical `Σλ_t` and `Ση_t λ_t` — separates held-out test rank by **`+30.2`** (`48.3 ± 4.1` vs. `18.1 ± 5.3`), doubles frozen-probe Spread `R²` (**`+0.281` vs. `+0.139`**, `2.03×`), and improves full Spread `R²` (`+0.308` vs. `+0.263`) across all 3 seeds without overlap (reported as finite-time path dependence rather than asymptotic irreversibility, as `Low → High` recovers slowly over the common tail and post-step-0 gradients/AdamW moments/EMA trajectories naturally diverge once schedules differ).
- **Learned vs. frozen temporal covariance control (`ou_fixed_cov`):** Replacing the learned state-dependent Coupled-OU covariance (`ou_gmm`) with a frozen step-0 router-weighted temporal covariance control (`ou_fixed_cov`) at calibrated `γ₀ = 0.05` reverses weak-`PolarReg` rank collapse in synthetic controls (`Learned − Fixed` negative on `5/5` series for both 4 experts and 1 expert; `-4.93 → +9.22` for 4-expert `PolarReg 1/1`) and raises 9.74M-parameter crypto rank **`7.2×`** (`3.02 → 21.76`) and frozen-probe Spread `R²` **`2.35×`** (`+0.111 → +0.261`) on `3/3` seeds. Because freezing $\Sigma_{i,e}$ simultaneously removes covariance adaptation, state dependence, covariance-side pole gradients, and expert-specific covariance variation — and reduces step-0 $\|\nabla_Z\mathcal{L}_{\mathrm{trans}}\|_F$ by **`15.6×`** (`0.00698 → 0.00045`) — this isolates the net effect of the learned-covariance block rather than proving $\lambda_{\min}(\Sigma_{\mathrm{OU}})$ contraction is the unique causal mediator.

![Equal-exposure finite-time path dependence on 9.74M Crypto Fin-JEPA](results/figures/fig2_order_hysteresis_real.png)

---

## Held-Out Crypto Benchmark (49 Models)

Evaluated on **`4,096` evenly strided chronological `test` windows** (`--strict-paper --eval-split test`, 44 SHA-256-verified final step-3,750 neural checkpoints + 5 classical/tabular baselines, `0` skipped; 10,000-replicate C++20 4-fold moving-block bootstrap with block length `15` sampled windows $\approx 57.6$ bars $\approx 4.8$ h and per-metric Holm–Bonferroni correction across 48 comparators against pre-specified primary checkpoint `High → Low` Seed 29) on 36 `BTC + ETH` shards (`235,910` train / `47,030` val / `31,480` test origins, 96-bar / 8-hour purge). Multi-seed GPU rows ($N = 3$) are reported as descriptive mean ± sample SD across seeds `{13, 29, 47}`:

| Model (Held-Out Crypto Test, 4,096 Windows) | Repr Rank | Probe RV R² (No Skip) | Probe Spd R² (No Skip) | Full RV R² | Full Spd R² | Tail AUROC | IV RMSE (%) ↓ | Cal / Bfly Grid (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`polar_naive` JEPA (3s mean)** | **`51.6 ± 1.1`** | **`+0.309 ± 0.004`** | **`+0.321 ± 0.003`** | `+0.326` | `+0.322` | `0.877` | `9.977` | **`0.00 / 0.00`** |
| **`High → Low Polar 3/2` JEPA (3s mean)** | **`48.3 ± 4.1`** | **`+0.267 ± 0.007`** | **`+0.281 ± 0.010`** | `+0.321` | `+0.308` | `0.874` | `9.979` | **`0.00 / 0.00`** |
| `Low → High Polar 3/2` (equal exposure, 3s) | `18.1 ± 5.3` | `+0.182 ± 0.034` | `+0.139 ± 0.025` | `+0.324` | `+0.263` | `0.869` | `9.983` | `0.00 / 0.00` |
| `Polar 3/2 γ₀=0.05` (`ou_fixed_cov`, 3s) | `21.8 ± 1.6` | `+0.255 ± 0.008` | `+0.261 ± 0.013` | `+0.275` | `+0.277` | `0.861` | `9.971` | `0.00 / 0.00` |
| `Polar 3/2 γ₀=0.05` (`ou_gmm`, sub-crit., 3s) | `3.0 ± 0.6` | `+0.139 ± 0.006` | `+0.111 ± 0.006` | `+0.295` | `+0.236` | `0.859` | `9.979` | `0.00 / 0.00` |
| `SIGReg λ=0.05` (`γ₀≈16`, high-rank/low-probe, 3s) | `60.2 ± 0.3` | `+0.150 ± 0.004` | `+0.105 ± 0.005` | `+0.308` | `+0.243` | `0.854` | `9.949` | `0.00 / 0.00` |
| `NoReg` (`ou_gmm`, 3 seeds) | `12.8 ± 3.5` | `+0.237 ± 0.027` | `+0.234 ± 0.049` | `+0.302` | `+0.256` | `0.862` | `9.986` | `0.00 / 0.00` |
| `Surface-Only JEPA` (Ablation A5, s13) | `1.8` | `+0.011` | `+0.005` | `+0.003`★ | `+0.002` | `0.495` | `9.945` | `0.00 / 0.00` |
| Supervised Same-Backbone (`eSSVI`, s13) | `41.0` | `+0.203` | `+0.216` | `+0.218`★ | `+0.235` | `0.853` | `10.029` | `0.00 / 0.00` |
| Supervised `Transformer + eSSVI` (s13, `d=256`) | `208.7` | `+0.186` | `+0.187` | `+0.222`★ | `+0.231` | `0.861` | `10.115` | `0.00 / 0.00` |
| Supervised `Transformer + MLP` (unconstr., s13, `d=256`) | `128.1` | `+0.252` | `+0.253` | `+0.277`★ | `+0.286` | `0.868` | **`9.567`**‡ | `5.45 / 17.69` |
| Unconstrained `MLP-JEPA` (Ablation A3, s13) | `4.4` | `+0.194` | `+0.170` | `+0.315` | `+0.271` | `0.872` | `11.072`† | `4.13 / 21.35` |
| `HAR-RV + AR(1)` Linear | — | — | — | `+0.324` | `+0.345` | `0.873` | `12.820`† | `4.27 / 0.53` |
| `PCA Factor VAR(1)` | — | — | — | `+0.324` | `+0.344` | `0.874` | `13.414`† | `1.76 / 0.05` |
| `Calibrated SSVI-AR(1)` (0/0% arb quant) | — | — | — | `+0.324` | `+0.344` | `0.874` | `14.469`† | `0.00 / 0.00` |
| `LightGBM GBDT` (56 causal features) | — | — | — | **`+0.342`**★ | **`+0.362`** | **`0.880`** | `12.979`† | `5.27 / 0.85` |

*Bootstrap markers condition strictly on the single pre-specified primary checkpoint `High → Low` Seed 29 (`9.970%` IV RMSE): † `p_H = 0.0048` favoring primary on `iv_sq_err`; ‡ `p_H = 0.0222` favoring unconstrained `Sup. Transformer + MLP` on `iv_sq_err` (at `5.45%` calendar / `17.69%` butterfly grid violations); ★ `p_H = 0.0048` on `liq_sq_err` (favoring primary over all three supervised DL baselines, `Surface-Only`, `Micro-Only`, and `Sticky-Strike`; favoring `LightGBM` on 1D liquidity; `Unconstrained MLP-JEPA` also has `p_H = 0.0068` favoring primary). Calendar (`176` adjacent tenor pairs) and butterfly (`168` interior strike–tenor nodes) violation rates have separate denominators and are never summed. Classical baselines also achieve lower simulated single-step Delta–Vega hedge PnL RMSE (`0.316–0.320` vs. `0.334–0.335`).*

![Accuracy-arbitrage trade-off and multi-horizon IV curves](results/figures/fig5_financial_pareto_horizons.png)

---

## Separate U.S. Equities Liquidity Study (9 Models, `B = 512`)

*Additional to the 49-model crypto benchmark:* `9` models (`3` regularizers × `3` seeds `{13, 29, 47}`) trained on 8 monthly `SPY + QQQ` RTH shards (`XNAS.ITCH`, `micro_only` mode with 6 non-gamma channels, `surface_recon_weight = 0`, **`B = 512`**, `1,000` steps, validation-MSE `best.pt`, nominal `λ = 0.05`, `9,656` train / `1,824` val / `1,306` test origins after removing 36 post-early-close Nov 29 bars). Full liquidity head metrics (no step-0 `γ₀` or separate frozen-`z_t` probe was run in this script):

| Method (`λ = 0.05`, `B = 512`) | `r_eff` | Innov. Rank | `||z||` | `η_μ` | Test MSE ↓ | RV R² | Spread R² | Tail AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SIGReg`** | **`42.19 ± 0.52`** | **`41.39 ± 0.40`** | `8.10 ± 0.22` | `0.018` | **`0.0882 ± 0.0009`** | **`+0.285 ± 0.008`** | **`+0.084 ± 0.006`** | `0.766 ± 0.009` |
| `PolarReg 1/1` | `21.72 ± 5.60` | `29.07 ± 6.81` | `1.32 ± 0.16` | `0.998` | `0.0986 ± 0.0019` | `+0.181 ± 0.019` | `+0.062 ± 0.002` | **`0.780 ± 0.003`** |
| `NoReg` | `32.22 ± 7.27` | `36.95 ± 6.48` | `2.35 ± 0.21` | `1.000` | `0.1032 ± 0.0008` | `+0.134 ± 0.009` | `+0.054 ± 0.002` | `0.767 ± 0.006` |

*Scope:* Nominal `λ = 0.05` `PolarReg 1/1` again drops effective rank below `NoReg` (`21.7` vs. `32.2`), while `SIGReg` avoids crypto's rank-`60.2` saturation (`42.2` rank, `+0.285` full-head RV `R²`). Although the `2×` smaller batch size (`B = 512` vs. `1024`) acts in the direction predicted by Proposition 3, crypto and equities differ simultaneously in asset class, modality, dataset size, step budget, checkpoint rule, and auxiliary surface loss weight (and `γ₀` was not measured directly on equities). Accordingly, this study provides cross-market empirical evidence consistent with sub-critical `PolarReg` backfiring and batch-size sensitivity rather than a controlled causal isolation of batch size alone.

> Full archived results live in [`results/README.md`](results/README.md), [`results/confirmatory_test/`](results/confirmatory_test/), [`results/equities_liquidity_v1.json`](results/equities_liquidity_v1.json), and [`results/synthetic_stability/`](results/synthetic_stability/). Run `python paper/generate_figures.py` to regenerate all 5 vector PDF figures directly from archived JSONs.

---

## Quickstart

### Local Setup & Tests (110 Passing)

```bash
# 1. Create environment and install editable package
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Build the zero-dependency C++20 + OpenMP native engine (~1s)
python native/build_native.py --force

# 3. Run static checks and all 110 unit, gradcheck, stability, causality, arbitrage, and resume tests
ruff check src tests scripts native paper/generate_figures.py
mypy src
pytest -v

# 4. Regenerate all 5 publication figures directly from archived results/
python paper/generate_figures.py
```

### Google Colab Notebooks (Single-Click)

- **01 Crypto ETL (`BTC + ETH`, Free CPU, USD 0.00):** [`notebooks/01_colab_free_cpu_data_etl.ipynb`](notebooks/01_colab_free_cpu_data_etl.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/01_colab_free_cpu_data_etl.ipynb)
- **02 GPU Training & Full v3 Sweep:** [`notebooks/02_colab_blackwell_gpu_train.ipynb`](notebooks/02_colab_blackwell_gpu_train.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/02_colab_blackwell_gpu_train.ipynb)
- **04 U.S. Equities Liquidity Study (`SPY + QQQ`, `B = 512`):** [`notebooks/04_equity_liquidity_from_archive.ipynb`](notebooks/04_equity_liquidity_from_archive.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/04_equity_liquidity_from_archive.ipynb)
- **05 Stability, Equal-Exposure Order & Fixed-OU Controls:** [`notebooks/05_crypto_stability_intervention.ipynb`](notebooks/05_crypto_stability_intervention.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/05_crypto_stability_intervention.ipynb)

---

## Paper & Documentation

- **[`paper/main.pdf`](paper/main.pdf)** — Complete 26-page preprint (*When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic JEPA*), with LaTeX source ([`paper/main.tex`](paper/main.tex)), bibliography ([`paper/references.bib`](paper/references.bib)), and direct arXiv upload bundle ([`paper/arxiv_source.tar.gz`](paper/arxiv_source.tar.gz)).
- **[`paper/REVISION_REPORT.md`](paper/REVISION_REPORT.md)** — Itemized pre-publication scientific, mathematical, and editorial revision log, zero-training verification analyses, reproducibility flags, adversarial audit summary, and open experimental questions.
- **[`paper/CLAIM_AUDIT.md`](paper/CLAIM_AUDIT.md)** — Epistemic classification of every major claim into mathematically established, directly supported, qualified, mechanistic hypothesis, and removed overclaims.
- **[`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md)** — Formal derivations for dealer GEX feedback, detached-target `PolarReg`, discrete 17-knot `SIGReg` quadrature & Bessel-function spherical averages, Laplace-Lift MoE, Coupled-OU likelihood, Hard `eSSVI`, and Delta–Vega hedging.
- **[`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md)** — Tensor contracts, verified parameter ladder (`9,741,071` trainable params for `base_8m`), FP32 islands, and ablation matrix.
- **[`docs/DATA_AND_LEAKAGE_CONTRACT.md`](docs/DATA_AND_LEAKAGE_CONTRACT.md)** — Point-in-time causality contract, global wall-clock purged splits, `--validation-only` exploratory separation, and SHA-256 checkpoint integrity.

## Citation

```bibtex
@misc{iancu2026jepa_backfires,
  author = {Iancu, Andrei-Anton},
  title  = {When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic {JEPA}},
  year   = {2026},
  note   = {Preprint and open-source benchmark suite at \url{https://github.com/iancuuandrei/fin-jepa}}
}
```

## Disclosure of AI Assistance

Large language models and agentic coding assistants (primarily **Gemini 4 Neon** and **GPT-6.3-Astra**) were used extensively throughout this project under the author's direct supervision across code implementation, experimental scripting, log auditing, adversarial mathematical/methodological review, and manuscript drafting. The author directed all research decisions, ran the experiments, audited the code, proofs, and archived results, and takes full responsibility for the entire repository and paper.

## License

MIT License — see [`LICENSE`](LICENSE).
