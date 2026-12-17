<div align="center">

# Fin-JEPA

**When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic JEPA**

*1,265 controlled CPU synthetic runs · 49-model locked confirmatory crypto benchmark (4,096 untouched test windows, SHA-256 verified) · 3-seed U.S. equities (`SPY+QQQ`) cross-market replication*

[![Paper PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![CI](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/fin_jepa_native.cpp)
[![Triton](https://img.shields.io/badge/Triton-GPU%20Kernels-76B900?logo=nvidia&logoColor=white)](src/fin_jepa/kernels/triton_ops.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#key-findings-the-three-regime-law"><strong>Findings</strong></a> &nbsp;&middot;&nbsp;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &nbsp;&middot;&nbsp;
  <a href="#confirmatory-test-benchmark-49-models"><strong>Benchmark</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/05_crypto_stability_intervention.ipynb"><strong>Stability Notebook (Colab)</strong></a>
</p>

</div>

---

## Key Findings: The Three-Regime Law

Anti-collapse regularizers for Joint-Embedding Predictive Architectures (JEPAs) — LeJEPA's isotropic Epps–Pulley penalty (`SIGReg`) and the non-isotropic radial–angular penalty (`PolarReg`, Das & Chaudhari, `arXiv:2611.31216`) — are commonly compared at fixed nominal weights `λ`. We show that in **probabilistic JEPAs with learned transition covariances** (`NAVL-AW-JEPA`, `9.74M` parameters), regularized training obeys a **scale-calibrated three-regime law**:

1. **Sub-critical backfiring:** Weak regularization (step-0 gradient ratio `γ₀ ≈ 0.05`) actively **worsens** collapse *below* unregularized training (`NoReg`: `12.8 ± 3.5` rank) for both `PolarReg 3/2` (`3.0 ± 0.6`, frozen-probe Spread `R² = +0.111`) and `SIGReg` (`6.2 ± 4.7`).
2. **Over-regularized isotropic noise-washing:** Uncalibrated `SIGReg` (`λ = 0.05`, `γ₀ = 16.0` at `B = 1024`) achieves deceptive `60.2 / 64` effective rank while **obliterating** frozen-`z_t` linear probes (`Spread R² = +0.105 ± 0.005`, `RV R² = +0.150`, indistinguishable from rank-`3.0` collapsed models) — completely masked in end-to-end metrics by the causal HAR skip connection.
3. **Non-isotropic sweet spot:** Front-loaded `High → Low PolarReg 3/2` (`48.3 ± 4.1` rank, pinned `||z|| = 7.85 ± 0.12`, 3/3 positive stress–norm `ρ`) and `polar_naive` (`51.6 ± 1.1` rank) preserve high rank **and** rich frozen representations (`Probe Spread R² = +0.281` / `+0.321`, `Probe RV R² = +0.267` / `+0.309`).

![The three-regime law and HAR skip masking trap](results/figures/fig1_three_regime_phase.png)

### Three Isolated Causal Mechanisms (3/3 Seeds, Zero Overlap on Confirmatory Test)

- **Warmup-neutralized equal-exposure path dependence:** Swapping only the first 600 steps between front-loaded (`High → Low`) and back-loaded (`Low → High`) `PolarReg 3/2` with constant LR/EMA on `[0, 600)`, `3,150` identical common trailing steps, and **`1.000000×` identical `Σλ` and `Σlr·λ`** separates confirmatory test rank by **`+30.2`** (`48.3` vs. `18.1`), doubles frozen-probe Spread `R²` (**`+0.281` vs. `+0.139`**, `2.02×`), and improves end-to-end Spread `R²` (`+0.308` vs. `+0.263`) across all 3/3 seeds with zero overlap.
- **Learned temporal covariance amplification:** Freezing the step-0 router-weighted OU covariance (`ou_fixed_cov`) rescues weak `PolarReg 3/2 (γ₀ = 0.05)` by **`7.3×`** in rank (`3.0 → 21.8`) and **`2.35×`** in frozen-probe Spread `R²` (`+0.111 → +0.261`, 3/3 zero overlap), replicating a `-4.93 → +9.22` sign reversal across 520 controlled CPU synthetic runs (both 4-expert and 1-expert).
- **Analytical Epps–Pulley tail-gradient vanishing & batch-size scaling:** We prove that `SIGReg`'s restoring gradient under large mean shifts decays super-exponentially as `O(|s| exp(-s²/4))` — observed directly as a **Seed-47 runaway explosion (`||z|| = 1,011.1`, `η_μ = 1.000`, `Probe Spread R² = +0.064`)** at `γ₀ = 0.30` — while `PolarReg`'s linear radial pull holds `||z|| = 7.85 ± 0.12` on 3/3 seeds. Simultaneously, `SIGReg`'s linear batch-size scaling shifts fixed `λ = 0.05` out of crypto's noise-washing trap (`B = 1024`) directly into the healthy regime on U.S. equities (`SPY+QQQ`, `B = 256`, `4×` weaker: rank `42.2`, `RV R² = +0.285`).

![Equal-exposure order hysteresis on 9.74M Crypto Fin-JEPA](results/figures/fig2_order_hysteresis_real.png)

---

## Confirmatory Test Benchmark (49 Models)

Evaluated once on **`4,096` untouched chronological `test` windows** (`--strict-paper --eval-split test`, 44 SHA-256-verified neural checkpoints + 5 classical/tabular baselines, `0` skipped, 10,000-replicate C++20 moving-block bootstrap + Holm–Bonferroni) on 36 `BTC + ETH` shards (`235,910` train / `47,030` val / `31,480` test origins, 8h purge):

| Model (Confirmatory Test, 4,096 Windows) | Repr Rank | Probe RV R² (No Skip) | Probe Spd R² (No Skip) | Full RV R² | Full Spd R² | Tail AUROC | IV RMSE (%) ↓ | Cal / Bfly Arb (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`polar_naive` JEPA (3 seeds)** | **`51.6 ± 1.1`** | **`+0.309 ± 0.004`** | **`+0.321 ± 0.003`** | **`+0.326`** | **`+0.322`** | **`0.877`** | **`9.977`** | **`0.00 / 0.00`** |
| **`High → Low Polar 3/2` JEPA (3 seeds)** | **`48.3 ± 4.1`** | **`+0.267 ± 0.007`** | **`+0.281 ± 0.010`** | `+0.321` | `+0.308` | `0.874` | **`9.979`** | **`0.00 / 0.00`** |
| `Low → High Polar 3/2` (equal exposure, 3s) | `18.1 ± 5.3` | `+0.182 ± 0.034` | `+0.139 ± 0.025` | `+0.324` | `+0.263` | `0.869` | `9.983` | `0.00 / 0.00` |
| `Polar 3/2 γ=0.05` (`ou_fixed_cov`, 3s) | `21.8 ± 1.6` | `+0.255 ± 0.008` | `+0.261 ± 0.013` | `+0.275` | `+0.277` | `0.861` | `9.971` | `0.00 / 0.00` |
| `Polar 3/2 γ=0.05` (`ou_gmm`, sub-crit, 3s) | `3.0 ± 0.6` | `+0.139 ± 0.006` | `+0.111 ± 0.006` | `+0.295` | `+0.236` | `0.859` | `9.979` | `0.00 / 0.00` |
| `SIGReg λ=0.05` (`γ=16`, noise-wash, 3s) | `60.2 ± 0.3` | `+0.150 ± 0.004` | `+0.105 ± 0.005` | `+0.308` | `+0.243` | `0.854` | `9.949` | `0.00 / 0.00` |
| `NoReg` (`ou_gmm`, 3 seeds) | `12.8 ± 3.5` | `+0.237 ± 0.027` | `+0.234 ± 0.049` | `+0.302` | `+0.256` | `0.862` | `9.986` | `0.00 / 0.00` |
| Supervised Same-Backbone (`eSSVI`) | `41.0` | `+0.203` | `+0.216` | `+0.218` | `+0.235` | `0.853` | `10.029` | `0.00 / 0.00` |
| Supervised `Transformer + eSSVI` | `208.7` | `+0.186` | `+0.187` | `+0.222` | `+0.231` | `0.861` | `10.115` | `0.00 / 0.00` |
| Unconstrained `MLP-JEPA` (Ablation A3) | `4.4` | `+0.194` | `+0.170` | `+0.315` | `+0.271` | `0.872` | `11.072`† | `4.13 / 21.35` |
| `HAR-RV + AR(1)` Linear | — | — | — | `+0.324` | `+0.345` | `0.873` | `12.820`† | `4.27 / 0.53` |
| `PCA Factor VAR(1)` | — | — | — | `+0.324` | `+0.344` | `0.874` | `13.414`† | `1.76 / 0.05` |
| `Calibrated SSVI-AR(1)` (0% arb quant) | — | — | — | `+0.324` | `+0.344` | `0.874` | `14.469`† | `0.00 / 0.00` |
| `LightGBM GBDT` (56 causal features) | — | — | — | **`+0.342`** | **`+0.362`** | **`0.880`** | `12.979`† | `5.27 / 0.85` |

*† Statistically significant IV squared-error win for `High → Low` JEPA at `p_H = 0.0048` (Holm–Bonferroni, 10,000-replicate C++20 block bootstrap). Transparently, 1D tabular `LightGBM` leads scalar liquidity while incurring `6.12%` static arbitrage and `+3.00` IV pts higher surface error; classical baselines also show slightly lower single-step simulated Delta-Vega hedge RMSE (`0.316–0.320` vs. `0.334–0.335`).*

![Accuracy-arbitrage Pareto frontier and multi-horizon IV curves](results/figures/fig5_financial_pareto_horizons.png)

> Full archived results live in [`results/confirmatory_test/`](results/confirmatory_test/), [`results/equities_liquidity_v1.json`](results/equities_liquidity_v1.json), and [`results/synthetic_stability/`](results/synthetic_stability/). Run `python paper/generate_figures.py` to regenerate all 5 vector PDF figures directly from the archived JSONs.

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
ruff check src tests scripts native
mypy src
pytest -v

# 4. Regenerate all 5 publication figures directly from archived results/
python paper/generate_figures.py
```

### Google Colab Notebooks (Single-Click)

- **01 Crypto ETL (`BTC + ETH`, Free CPU, USD 0.00):** [`notebooks/01_colab_free_cpu_data_etl.ipynb`](notebooks/01_colab_free_cpu_data_etl.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/01_colab_free_cpu_data_etl.ipynb)
- **02 GPU Training & Full v3 Sweep:** [`notebooks/02_colab_blackwell_gpu_train.ipynb`](notebooks/02_colab_blackwell_gpu_train.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/02_colab_blackwell_gpu_train.ipynb)
- **04 U.S. Equities Liquidity Replication (`SPY + QQQ`):** [`notebooks/04_equity_liquidity_from_archive.ipynb`](notebooks/04_equity_liquidity_from_archive.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/04_equity_liquidity_from_archive.ipynb)
- **05 Stability, Equal-Exposure Order & Fixed-OU Controls (Validation-Only + Confirmatory Test):** [`notebooks/05_crypto_stability_intervention.ipynb`](notebooks/05_crypto_stability_intervention.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/05_crypto_stability_intervention.ipynb)

---

## Paper & Documentation

- **[`paper/main.pdf`](paper/main.pdf)** — Complete 19-page arXiv preprint (*When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic JEPA*), with LaTeX source ([`paper/main.tex`](paper/main.tex)), bibliography ([`paper/references.bib`](paper/references.bib)), and direct arXiv upload bundle ([`paper/arxiv_source.tar.gz`](paper/arxiv_source.tar.gz)).
- **[`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md)** — Formal derivations for dealer GEX feedback, `PolarReg`, Laplace-Lift MoE, Coupled-OU likelihood, Hard `eSSVI` proofs, and real-price Delta-Vega hedging.
- **[`docs/DATA_AND_LEAKAGE_CONTRACT.md`](docs/DATA_AND_LEAKAGE_CONTRACT.md)** — Point-in-time causality contract, global wall-clock purged splits, `--validation-only` exploratory separation, and SHA-256 atomic checkpoints.

## Citation

```bibtex
@misc{iancu2026jepa_backfires,
  author = {Iancu, Andrei-Anton},
  title  = {When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic {JEPA}},
  year   = {2026},
  note   = {Preprint and open-source benchmark suite at \url{https://github.com/iancuuandrei/fin-jepa}}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
