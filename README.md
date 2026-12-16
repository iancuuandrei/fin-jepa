<div align="center">

# Fin-JEPA

**A Polar-regularized financial world model that predicts `0.00%`-arbitrage options volatility surfaces and liquidity stress — preserving 81.5% latent rank where isotropic `SIGReg` collapses to 28.7%.**

[![Paper PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-B31B1B?logo=adobeacrobatreader&logoColor=white)](paper/main.pdf)
[![CI](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/fin_jepa_native.cpp)
[![Triton](https://img.shields.io/badge/Triton-GPU%20Kernels-76B900?logo=nvidia&logoColor=white)](src/fin_jepa/kernels/triton_ops.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="#results-cross-market-16-model-benchmark"><strong>Results</strong></a> &nbsp;&middot;&nbsp;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &nbsp;&middot;&nbsp;
  <a href="#how-it-works"><strong>How It Works</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/MATHEMATICAL_MODEL.md"><strong>Math</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/02_colab_blackwell_gpu_train.ipynb"><strong>Run on Colab</strong></a>
</p>

</div>

---

## What Is Fin-JEPA?

Intraday spot price returns are close to noise, making raw price prediction an ill-posed target for deep learning. **Market risk and liquidity**, however, obey tight physical and economic constraints: options prices must form an arbitrage-free 2D implied-volatility surface across strikes and maturities, and options dealers continuously hedge their gamma exposure in the underlying order book — dampening moves when long gamma (`GEX > 0`) and amplifying liquidity dry-ups when short gamma (`GEX < 0`).

**`NAVL-AW-JEPA`** (`9.74M` trainable parameters) is a multimodal Joint-Embedding Predictive Architecture that couples both markets in one continuous 64-D world model (`+5m` to `+5h` horizons) using three targeted mechanisms:

1. **Polar Marginal Regularization (`PolarReg`):** Replaces isotropic Gaussian regularization (`SIGReg`) with separate radial ($\chi_{64}$) and spherical ($\mathbb{S}^{63}$) marginal matching (Das & Chaudhari, `arXiv:2611.31216`). Because norm and direction are never forced to be independent, vector length $\|z_t\|_2$ naturally tracks market stress intensity while angular direction encodes market regime.
2. **Hard Per-Tenor Extended SSVI (`eSSVI`):** Projects predicted latent states through a differentiable box-cone Gatheral–Jacquier surface head in FP32, guaranteeing **`0.00%` calendar and `0.00%` butterfly static arbitrage** by construction across every strike and expiry.
3. **Rough-Memory Bicausal Dynamics (`Laplace-Lift MoE + ou_gmm`):** Propagates power-law volatility memory via 4 regime experts (16 exponential poles each) trained with a closed-form Coupled-OU Gaussian mixture likelihood — a certified upper bound on the bicausal adapted 2-Wasserstein distance ($\mathcal{AW}_2^2$).

Everything in this repository — PyTorch world model, fused Triton GPU kernels, zero-dependency C++20/OpenMP ETL & bootstrap engine, 62 automated tests, single-click Colab notebooks, and the complete 24-page preprint ([`paper/main.pdf`](paper/main.pdf)) — runs on a **single GPU**.

---

## Results: Cross-Market 16-Model Benchmark

We evaluate **16 models** (11 neural configurations across 3 primary seeds + a 56-feature causal **LightGBM GBDT** + 4 classical quant/econometric baselines) on strictly purged chronological out-of-sample splits across two distinct real markets:

- **24/7 Crypto Options (`BTC + ETH`, 2024-01 to 2025-06):** 36 Deribit + Binance Vision shards (`235,910` train / `47,030` val / `31,480` test origins; `3,750` steps × `1024`).
- **U.S. Equity Index Options (`SPY + QQQ`, 2024-08 to 2024-11 RTH):** 8 Databento `OPRA.PILLAR` + `XNAS.ITCH` shards (`9,704` train / `1,834` val / `1,313` test origins; `1,000` steps × `512`).

![Cross-market PolarReg vs SIGReg vs NoReg validation](results/figures/fig2_polarreg_geometry.png)

### Benchmark Summary

| Model (16-Model Suite) | Crypto IV% ↓ | Crypto Arb% ↓ | Crypto RV R² ↑ | Crypto Rank / 64 | Equities IV% ↓ | Equities Arb% ↓ | Equities RV R² ↑ | Equities Rank / 64 | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`NAVL-AW-JEPA` (Primary, 3-seed)** | **`10.11 ± 0.03`** | **`0.00`** | **`+0.333 ± 0.010`** | **`52.2 / 64`** | **`15.90 ± 0.01`** | **`0.00`** | **`+0.238 ± 0.019`** | **`50.1 / 64`** | **0% arb, full rank, 6/6 positive stress $\rho$** |
| **Ablation A1: `SIGReg` (isotropic)** | `10.07` | `0.00` | `+0.315` | `18.4 / 64` | `16.34` | `0.00` | `+0.134` | `28.1 / 64` | Severe collapse + negative stress $\rho$ on both |
| **Ablation A1: `NoReg`** | `10.11` | `0.00` | `+0.324` | `18.2 / 64` | `16.39` | `0.00` | `+0.141` | `28.2 / 64` | Loses to `PolarReg` (`p_H = 0.0015` on both) |
| **Ablation A4: Supervised (`eSSVI`)** | `9.91` | `0.00` | `+0.245` | — | `15.49` | `0.00` | `+0.311` | — | JEPA wins big on 236k crypto (`+9.2` pts RV R²) |
| **`Transformer + eSSVI`** | `10.55` | `0.00` | `+0.253` | — | `15.93` | `0.00` | `+0.242` | — | Constrained WNO+SSM beats dense attention on crypto |
| **`Transformer + MLP` (unconstrained)** | `8.15` | `22.01` | `+0.301` | — | `3.74` | `32.47` | `+0.157` | — | Massive static arb; worst crypto hedging (`0.401`) |
| **`LightGBM GBDT` (56 causal feats)** | `12.26` | `19.45` | **`+0.361`** | — | `8.10` | `26.70` | **`+0.406`** | — | Leads 1D scalar RV; loses crypto 2D IV & violates arb |
| **`HAR-RV AR(1)` Linear** | `13.15` | `12.98` | `+0.336` | — | `9.84` | `25.65` | `+0.374` | — | Strong 1D vol baseline; arbitrage-violating surface |
| **`Calibrated SSVI` (0% arb quant)** | `14.66` | `0.00` | `+0.335` | — | `22.74` | `0.00` | `+0.370` | — | `NAVL-AW-JEPA` cuts IV RMSE by **-31% / -30%** |

### Key Findings

- **Cross-market confirmation of `PolarReg` (`p_H = 0.0015` on BOTH markets):** Replacing isotropic `SIGReg` with `PolarReg` (`λ = 0.05`) prevents massive dimensional collapse (`52.2` vs. `18.4 / 64` on crypto; `50.1` vs. `28.1 / 64` on U.S. equities), induces strictly positive Spearman correlation between latent radius $\|z_t\|_2$ and realized market stress across **all 6/6 primary seeds** (`+0.193, +0.142, +0.156` crypto; `+0.050, +0.065, +0.195` equities, while `SIGReg` is negative on both), and outperforms both `SIGReg` and `NoReg` under 10,000-replicate C++20 moving-block bootstrap with Holm–Bonferroni correction on crypto liquidity (`p_H = 0.0015`) and on **all three** U.S. equities families (`IV`, `liquidity`, and `hedging`, `p_H = 0.0015`).
- **Arbitrage-free 2D surface dominance on crypto (`p_H <= 0.0028`):** `NAVL-AW-JEPA` (`10.11%` IV RMSE, `0.00%` arb) beats `LightGBM` (`12.26%`, `19.45%` arb), `Sticky-Strike` (`12.33%`), `HAR-RV` (`13.15%`), `PCA-VAR` (`13.45%`), `Calibrated SSVI` (`14.66%`, `-31.1%` relative), and `Transformer + eSSVI` (`10.55%`) across all four horizons (`+5m` to `+5h`). It also beats the exact same 9.74M supervised backbone on liquidity (`+9.2` pts RV R², `+8.3` pts Spread R², `p_H = 0.0015`) and real-price Delta-Vega hedging (`p_H = 0.0020`).
- **Honest U.S. equities penny-option floor & GBDT Pareto frontier:** On `SPY + QQQ`, raw OPRA quotes (`Sticky-Strike`) contain **`26.0%` static arbitrage (`31.9%` on `SPY`)** from `$0.01–$0.02` minimum-tick deep-OTM short-dated puts. Any `0.00%`-arbitrage Gatheral–Jacquier projection is mathematically barred from fitting those wings (`QQQ 11.35%` vs. `SPY 19.23%`), yet `NAVL-AW-JEPA` still cuts IV RMSE by **`-30.1%`** vs. arbitrage-free `Calibrated SSVI` (`p_H = 0.0015`), crosses below `Sticky-Strike` and `HAR-RV` at `+5h`, and ties `LightGBM` / `HAR-RV` on RTH hedging (`0.0244`, `18` paths). Meanwhile, `LightGBM` leads pure 1D scalar liquidity (`RV R² +0.361` crypto, `+0.406` equities), and at `1,000` steps on the small `9.7k`-origin equities split, pure supervised training converges faster than JEPA.

![Static arbitrage vs surface IV RMSE Pareto frontier](results/figures/fig3_pareto_arbitrage.png)

![Multi-horizon IV RMSE curves from 5m to 5h](results/figures/fig4_horizon_curves.png)

> Full 16-model JSON/Markdown/LaTeX tables, per-asset breakdowns (`BTC, ETH, QQQ, SPY`), paired bootstrap CIs, and SHA-256 digests are archived in [`results/README.md`](results/README.md), [`results/v2_crypto_btc_eth/`](results/v2_crypto_btc_eth/), and [`results/v2_equities_spy_qqq/`](results/v2_equities_spy_qqq/). Run `python paper/generate_figures.py` to regenerate every figure directly from the frozen JSONs.

---

## How It Works

![NAVL-AW-JEPA v2 end-to-end architecture](results/figures/fig1_architecture.png)

Each component targets a specific failure mode of financial representation learning:

| Component | Problem It Solves | Implementation | Source |
| :--- | :--- | :--- | :--- |
| **2D Wavelet–Fourier NO (`WNO`)** | Captures smooth global smile/term coupling + sharp ATM/0DTE kinks without dense attention noise | 4 Tucker-factorized spectral layers (`5×4` modes, FP32 FFT island) + 2D Haar detail filters | [`encoders.py`](src/fin_jepa/models/encoders.py) |
| **Log-Sig Selective `SSM`** | Summarizes 32-sub-step order-flow bursts invariantly to event-clock speed in $O(T)$ | Parameter-free Haar scattering + depth-2 antisymmetric Lévy areas $A_{ab}$ + 4-layer real-diagonal SSM | [`encoders.py`](src/fin_jepa/models/encoders.py) |
| **`PolarReg` (`λ = 0.05`)** | Prevents dimensional collapse without fighting predictive norm–direction coupling | Separate FP32 order-statistic matching of radial ($\chi_{64}$) and spherical ($\mathbb{S}^{63}$) marginals | [`polar_reg.py`](src/fin_jepa/losses/polar_reg.py) |
| **`Laplace-Lift MoE` + `ou_gmm`** | Models rough volatility memory ($H \approx 0.1$) & multimodal Gamma-Flip tails without filtration leakage | 4 Top-2 regime experts × 16 positive decay poles; closed-form $4\times 4$ Cholesky OU mixture ($\mathcal{AW}_2^2$ bound) | [`predictor.py`](src/fin_jepa/models/predictor.py), [`ou_likelihood.py`](src/fin_jepa/losses/ou_likelihood.py) |
| **Hard Per-Tenor `eSSVI`** | Eliminates negative risk-neutral densities and broken Greeks under stress shocks | Nested box-cone per-tenor $(\theta_j, \rho_j, \psi_j)$ + masked causal ATM anchor in FP32 (`0.00%` arb) | [`no_arbitrage.py`](src/fin_jepa/surface/no_arbitrage.py) |
| **Extrinsic 16× Transcoder** | Extracts sparse transition circuits without hurting continuous predictive geometry | Frozen world model + post-hoc JumpReLU temporal transcoder (`64 → 1024 → 64`, STE $L_0$) | [`transcoder.py`](src/fin_jepa/models/transcoder.py) |

Verified parameter scaling presets (`python -m fin_jepa.cli inspect-presets`): `tiny` (`0.51M`), `small_2m` (`2.67M`), **`base_8m` (`9.74M`, primary)**, and `large_24m` (`34.09M`).

---

## Native C++20 + OpenMP & Fused Triton Kernels

CPU-heavy ETL, implied-volatility inversion, path signatures, and 10,000-replicate block bootstrap run in a zero-dependency **C++20 + OpenMP** shared library ([`native/fin_jepa_native.cpp`](native/fin_jepa_native.cpp)) with automatic Python fallbacks, paired with fused **Triton GPU kernels** ([`triton_ops.py`](src/fin_jepa/kernels/triton_ops.py)) and a VRAM-resident multi-shard batcher ([`memmap_store.py`](src/fin_jepa/data/memmap_store.py)):

| Native C++20 Routine | Workload | Python / SciPy | C++20 + OpenMP | Speedup / Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Black–Scholes IV (Halley + Brent) | 100k option quotes | `15,305 ms` | `6.05 ms` | **2,530×** |
| Fold-Stratified Moving-Block Bootstrap | 10k replicates | `1,092 ms` | `0.80 ms` | **1,365×** |
| Haar Scattering + Depth-2 Lévy Areas | 16k windows | `238 ms` | `4.47 ms` | **53×** |
| Streaming BBO Sub-Bar Aggregation | 1M quotes | — | `14.6 ms` | **68.5M rows/s** |
| OPRA Quote-to-Surface + Signed GEX | 100k quotes | — | `5.4 ms` | **18.5M quotes/s** |

---

## Quickstart

### Local Setup & Tests

```bash
# 1. Create environment and install editable package
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Build the zero-dependency C++20 + OpenMP native engine (~1s)
python native/build_native.py --force

# 3. Run static checks and all 62 unit, gradcheck, causality, arbitrage, and resume tests
ruff check src tests scripts native
mypy src
pytest -v

# 4. Inspect scaling presets and run a 3-step synthetic training smoke test
python -m fin_jepa.cli inspect-presets
python -m fin_jepa.cli smoke-train --preset tiny --steps 3
```

### Data Dry-Runs & Paper Figure Reproduction

```bash
# Dry-run $0 crypto plan (Deribit + Binance Vision)
python -m fin_jepa.cli plan-free-crypto --days 30

# Dry-run Databento OPRA + ITCH live cost check (free metadata API; hard budget gate)
python -m fin_jepa.cli estimate-databento --config configs/navl_aw_jepa_8m.yaml

# Regenerate all 5 vector paper figures (paper/figures/*.pdf) & README PNGs (results/figures/*.png)
python paper/generate_figures.py
```

### Google Colab Notebooks (Single-Click)

- **01 Crypto ETL (`BTC + ETH`, Free CPU, USD 0.00):** [`notebooks/01_colab_free_cpu_data_etl.ipynb`](notebooks/01_colab_free_cpu_data_etl.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/01_colab_free_cpu_data_etl.ipynb)
- **03 U.S. Equities ETL (`SPY + QQQ`, Budget-Gated Databento OPRA + ITCH):** [`notebooks/03_databento_us_equities_etl.ipynb`](notebooks/03_databento_us_equities_etl.ipynb) — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/03_databento_us_equities_etl.ipynb)
- **02 GPU Training and Evaluation** — [Open in Colab](https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/02_colab_blackwell_gpu_train.ipynb)

In notebook 02, run cells 1–3 with existing v3 shards. Cell 3 benchmarks candidate
surface-encoder execution plans (including unchunked zero-recompute full-VRAM
Blackwell plans `full_fft`, `full_fft_nhwc`, `full_dft`, and `full_dft_autotune`
on 80–96 GB GPUs such as the RTX PRO 6000) on copies of the initial model using
the configured batch and a separate training sampler. Each trial discards warmup
steps and times five complete updates with persistent NVMe TorchInductor caching.
The report in `surface_timing.json` includes individual times, peak allocated
memory and feature differences. Check `median_step_s` and `speedup_vs_reference`
before starting cell 4. The time estimate covers one training run and excludes
evaluation and Drive I/O.

The tuner keeps 15% memory headroom and the original implementation if the
measured gain is below 3%. The accelerated variants can change rounding and
dropout draws. Cell 4 starts an isolated `_tuned` sweep and records the selected
plan in `sweep.json` for all seeds, ablations and resumes. Existing v3 runs stay
in their original directories. To resume, use the same code revision and market
with `FRESH_START = False`.

---

## Paper & Documentation

- **[`paper/main.pdf`](paper/main.pdf)** — Complete 24-page arXiv preprint (*Polar-Regularized Financial World Models: Arbitrage-Free Implied-Volatility Surfaces and Liquidity Stress Under Coupled Market Dynamics*), with LaTeX source ([`paper/main.tex`](paper/main.tex)), 39 verified references ([`paper/references.bib`](paper/references.bib)), and direct arXiv upload bundle ([`paper/arxiv_source.tar.gz`](paper/arxiv_source.tar.gz)).
- **[`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md)** — Formal derivations for dealer GEX feedback, `PolarReg`, Laplace-Lift MoE, Coupled-OU $\mathcal{AW}_2^2$ bounds, Hard `eSSVI` proofs, and real-price Delta-Vega hedging.
- **[`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md)** — Tensor shape & FP32 mixed-precision contracts, scaling ladder, and the predeclared A1–A6 ablation matrix.
- **[`docs/DATA_AND_LEAKAGE_CONTRACT.md`](docs/DATA_AND_LEAKAGE_CONTRACT.md)** — Three-Clock point-in-time causality contract, zero intra-shard normalization leakage, global wall-clock purged splits, and atomic SHA-256 checkpoints.
- **[`results/README.md`](results/README.md)** — Archived `v1_btc2024`, `v2_crypto_btc_eth`, and `v2_equities_spy_qqq` benchmark packs and supervisor training ledgers.

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite as:

```bibtex
@article{iancu2026navlawjepa,
  author  = {Iancu, Andrei-Anton},
  title   = {Polar-Regularized Financial World Models: Arbitrage-Free Implied-Volatility Surfaces and Liquidity Stress Under Coupled Market Dynamics},
  year    = {2026},
  note    = {Preprint and open-source benchmark suite at \url{https://github.com/iancuuandrei/fin-jepa}}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
