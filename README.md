<div align="center">

# Fin-JEPA

**No-Arbitrage Volatility-Liquidity Adapted-Wasserstein Joint-Embedding Predictive Architecture**

*A multimodal financial world model coupling 2D options implied-volatility surfaces and order-book liquidity under dealer gamma feedback.*

[![CI](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/fin-jepa/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/fin_jepa_native.cpp)
[![Triton](https://img.shields.io/badge/Triton-GPU%20Kernels-76B900?logo=nvidia&logoColor=white)](src/fin_jepa/kernels/triton_ops.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="docs/MATHEMATICAL_MODEL.md"><strong>Mathematical Model</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/ARCHITECTURE_SPEC.md"><strong>Architecture Spec</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/DATA_AND_LEAKAGE_CONTRACT.md"><strong>Data &amp; Leakage Contract</strong></a> &nbsp;&middot;&nbsp;
  <a href="results/README.md"><strong>Benchmarks</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/01_colab_free_cpu_data_etl.ipynb"><strong>Crypto ETL</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/03_databento_us_equities_etl.ipynb"><strong>Equities ETL</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/iancuuandrei/fin-jepa/blob/main/notebooks/02_colab_blackwell_gpu_train.ipynb"><strong>GPU Train</strong></a>
</p>

</div>

---

## Overview

`fin-jepa` models **implied-volatility surfaces, liquidity stress, and dealer-driven regime shifts** rather than directional spot returns.

Instead of predicting noisy price returns under point MSE, `NAVL-AW-JEPA` (`9.74M` trainable parameters in v2 `base_8m`) compresses coupled 2D total-variance surfaces, high-frequency order-book microstructure, and strictly causal 7-day multi-scale HAR summaries into a continuous 64-D latent state, predicting multi-horizon conditional distributions (`+5m` to `+5h`) that decode directly into **provably arbitrage-free implied-volatility surfaces (0.00% calendar and butterfly violations)** and **liquidity stress forecasts**.

## Architecture (v2)

```mermaid
flowchart LR
    A["Options Surface +<br/>Order Flow + 7d HAR"] --> B["Multimodal Encoder<br/>2D WNO + LogSig SSM"]
    B --> C["64-D Latent State<br/>PolarReg (0.05)"]
    C --> D["Regime Predictor<br/>Laplace-Lift MoE (ou_gmm)"]
    D --> E["Hard Extended SSVI<br/>Per-Tenor eSSVI (0.00% Arb)"]
    D --> F["Liquidity & Regime<br/>Stress Forecast"]
    C -.->|"Frozen"| G["16x Sparse Transcoder<br/>Post-Hoc Circuits"]
```

Core components:

- **Coupled Multimodal Encoder (`src/fin_jepa/models/encoders.py`):** Tucker-factorized 2D Wavelet-Fourier Neural Operator (`SpectralConv2d` + Haar detail filters) over the `(k, tau)` implied-variance / dealer-GEX grid, paired with parameter-free Haar scattering, depth-2 Levy areas, and a real-diagonal selective SSM over Kyle-Obizhaeva normalized order flow.
- **Strictly Causal Multi-Scale HAR Context (`src/fin_jepa/data/memmap_store.py`):** Precomputes causal 5m / 1h / 1d / 1w realized volatility, spread, OFI, and GEX summaries (`context_har`) injected identically into `NAVL-AW-JEPA` and all neural baselines for fair comparison.
- **Hard Static No-Arbitrage Projection (`src/fin_jepa/surface/no_arbitrage.py`):** Decodes future surfaces in FP32 via a differentiable per-tenor Extended SSVI head (`HardESSVISurfaceHead`, Corbetta-Cohort-Laachir-Martini / Hendriks-Martini box-cone parameterization) with masked causal ATM anchor modulation, enforcing **0.00%** calendar and Durrleman butterfly arbitrage violations by construction.
- **Polar Marginal Regularization (`src/fin_jepa/losses/polar_reg.py`):** Matches radial ($\chi_d$) and angular ($\mathbb{S}^{d-1}$) marginals separately (`polar_weight = 0.05` in v2) without forcing norm-direction independence, alongside `SIGReg` and `RDMReg` for ablation A1.
- **Bicausal Multi-Horizon Dynamics (`src/fin_jepa/losses/ou_likelihood.py`, `adapted_sinkhorn.py`):** Primary closed-form Coupled-OU Mixture Likelihood (`ou_gmm`) derived from the Laplace-Lift decay poles (exact cross-horizon Cholesky covariance across all 4 horizons, bounding $\mathcal{AW}_2^2$ via the bicausal Talagrand inequality), with empirical debiased Adapted-Sinkhorn (`aw2`), marginal `w2`, and `mse` retained for ablation A2.
- **Post-Hoc Sparse Interpretability (`src/fin_jepa/models/transcoder.py`):** Freezes the continuous world model and fits an extrinsic 16x JumpReLU temporal transcoder to extract sparse transition features without constraining predictive geometry.

Detailed derivations and contracts are documented in:
- [`docs/MATHEMATICAL_MODEL.md`](docs/MATHEMATICAL_MODEL.md)
- [`docs/ARCHITECTURE_SPEC.md`](docs/ARCHITECTURE_SPEC.md)
- [`docs/DATA_AND_LEAKAGE_CONTRACT.md`](docs/DATA_AND_LEAKAGE_CONTRACT.md)

## Scaling Presets

Verified via `python -m fin_jepa.cli inspect-presets`:

| Preset | `d_model` | `d_lat` | WNO / SSM Layers | Experts (Top-2) | Trainable Params (v1 SSVI) | Trainable Params (v2 eSSVI + HAR) |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 64 | 32 | 2 / 2 | 2 | `0.50M` | `0.51M` |
| `small_2m` | 128 | 48 | 3 / 3 | 4 | `2.65M` | `2.67M` |
| `base_8m` *(primary)* | 224 | 64 | 4 / 4 | 4 | `9.72M` | `9.74M` |
| `large_24m` | 352 | 64 | 6 / 6 | 8 | `34.06M` | `34.09M` |

## Empirical Benchmark Results (v2 Cross-Market)

All evaluation runs on strictly purged chronological out-of-sample splits (`end_keys < val_start_key < test_start_key`) with real-price Delta-Vega hedging (`CVaR-95`, RMSE, half-spread costs) and 10,000-replicate fold-stratified C++20 moving-block bootstrap with Holm-Bonferroni correction. Full 16-model tables, LaTeX exports, and training ledgers are archived in [`results/README.md`](results/README.md).

| Model (16-Model Cross-Market Suite) | Crypto `BTC+ETH` IV RMSE (%) | Crypto Arb (%) | Crypto `RV R^2` | Crypto Eff. Rank | Equities `SPY+QQQ` IV RMSE (%) | Equities Arb (%) | Equities `RV R^2` | Equities Eff. Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NAVL-AW-JEPA Primary (3-seed)** | **10.11 ± 0.03** | **0.00** | **+0.333 ± 0.010** | **52.2 / 64** | **15.90 ± 0.01** | **0.00** | **+0.238 ± 0.019** | **50.1 / 64** |
| Ablation A1: `SIGReg` (isotropic) | 10.07 | 0.00 | +0.315 | 18.4 / 64 | 16.34 | 0.00 | +0.134 | 28.1 / 64 |
| Ablation A1: `NoReg` | 10.11 | 0.00 | +0.324 | 18.2 / 64 | 16.39 | 0.00 | +0.141 | 28.2 / 64 |
| Ablation A4: Supervised (`eSSVI`) | 9.91 | 0.00 | +0.245 | — | 15.49 | 0.00 | +0.311 | — |
| `Transformer + eSSVI` | 10.55 | 0.00 | +0.253 | — | 15.93 | 0.00 | +0.242 | — |
| `Transformer + MLP` (unconstrained) | 8.15 | 22.01 | +0.301 | — | 3.74 | 32.47 | +0.157 | — |
| `LightGBM GBDT` (`HAR+PCA`) | 12.26 | 19.45 | +0.361 | — | 8.10 | 26.70 | +0.406 | — |
| `Calibrated SSVI` (0% Arb quant) | 14.66 | 0.00 | +0.335 | — | 22.74 | 0.00 | +0.370 | — |

Key empirical takeaways:
- **Cross-Market `PolarReg` Validation ([`v2_crypto_btc_eth/`](results/v2_crypto_btc_eth/), [`v2_equities_spy_qqq/`](results/v2_equities_spy_qqq/)):** Replacing isotropic `SIGReg` with `PolarReg` (`w = 0.05`) prevents severe dimensional collapse (`52.2` vs `18.4/64` on Crypto; `50.1` vs `28.1/64` on US Equities), yields strictly positive latent-norm vs market-stress Spearman correlation across **6/6 primary seeds** (vs negative for `SIGReg` on both markets), and beats `SIGReg` & `NoReg` at `p_Holm = 0.0015` on Crypto liquidity and on all three US Equities metric families (`IV`, `liquidity`, `hedging`).
- **Arbitrage-Free Surface vs Scalar Liquidity Pareto Frontier:** On Crypto (`36` shards, `236k` train origins), `NAVL-AW-JEPA` beats `LightGBM GBDT`, `Sticky-Strike`, `HAR-RV`, `PCA-VAR`, and `Calibrated SSVI` on 2D IV RMSE across all 4 horizons (`p_Holm = 0.0015`), beats `Transformer + eSSVI` (`p_Holm = 0.0028`), and outperforms `Supervised Same Backbone` on liquidity (`+9.2` pts `RV R^2`, `p_Holm = 0.0015`) and hedging (`p_Holm = 0.0020`). On US Equities (`8` RTH OPRA+ITCH shards, `9.7k` train origins), raw quotes contain `26.0%` static arbitrage (`31.9%` on `SPY`) from deep-OTM short-dated penny options; `HardESSVISurfaceHead` guarantees `0.00%` static arbitrage (`-30.1%` IV RMSE vs `Calibrated SSVI`, `p_Holm = 0.0015`, tying `LightGBM`/`HAR-RV` on RTH hedging at `0.0244`), while `LightGBM` establishes an honest scalar-liquidity frontier (`RV R^2 +0.361` Crypto, `+0.406` Equities).
- **Archived v1 Baseline ([`results/v1_btc2024/`](results/v1_btc2024/)):** 17-model single-asset BTC 2024 sweep that diagnosed the four v1 bottlenecks resolved in v2.

## Native Acceleration

CPU-heavy ETL, implied-volatility inversion, and bootstrap inference run in a zero-dependency C++20 + OpenMP shared library ([`native/fin_jepa_native.cpp`](native/fin_jepa_native.cpp)), paired with fused Triton GPU kernels ([`src/fin_jepa/kernels/triton_ops.py`](src/fin_jepa/kernels/triton_ops.py)) and a VRAM-resident multi-shard batcher ([`src/fin_jepa/data/memmap_store.py`](src/fin_jepa/data/memmap_store.py)):

| Routine | Workload | Baseline | C++20 + OpenMP | Speedup / Throughput |
|---|---|---:|---:|---:|
| Black-Scholes IV (Halley + Brent) | 100k quotes | `15,305 ms` (SciPy) | `6.05 ms` | `2,530x` |
| Haar Scattering + Depth-2 Log-Sig | 16k windows | `238 ms` (PyTorch CPU) | `4.47 ms` | `53x` |
| Fold-Stratified Block Bootstrap | 10k replicates | `1,092 ms` (NumPy) | `0.80 ms` | `1,365x` |
| Streaming BBO Sub-Bar Aggregation | 1M quotes | — | `14.6 ms` | `68.5M rows/s` |
| OPRA Quote-to-Surface + GEX | 100k quotes | — | `5.4 ms` | `18.5M quotes/s` |

## Installation & Verification

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Compile C++20 + OpenMP shared library (~1s)
python native/build_native.py --force

# Run static checks and all 62 tests
ruff check src tests scripts native
mypy src
pytest -v

# Inspect presets and run a synthetic training smoke test
python -m fin_jepa.cli inspect-presets
python -m fin_jepa.cli smoke-train --preset tiny --steps 3
```

## Data Pipelines & Cloud Reproduction

All data ingestion commands default to dry-run mode unless `--execute` is passed, and Databento pulls enforce a hard live-metadata budget gate (`--confirm-budget`):

```bash
# Dry-run $0 crypto plan (Deribit + Binance Vision)
python -m fin_jepa.cli plan-free-crypto --days 30

# Dry-run Databento OPRA + ITCH cost check (free metadata API with --live-api)
python -m fin_jepa.cli estimate-databento --config configs/navl_aw_jepa_8m.yaml
```

Colab notebooks decouple CPU shard compilation from GPU training with atomic checkpointing and Drive FUSE guards:

1. [`notebooks/01_colab_free_cpu_data_etl.ipynb`](notebooks/01_colab_free_cpu_data_etl.ipynb) — Streaming Deribit + Binance Vision ETL (`BTC + ETH`, USD 0.00).
2. [`notebooks/03_databento_us_equities_etl.ipynb`](notebooks/03_databento_us_equities_etl.ipynb) — Budget-gated Databento `OPRA.PILLAR` + `XNAS.ITCH` ETL (`SPY + QQQ`, RTH bars).
3. [`notebooks/02_colab_blackwell_gpu_train.ipynb`](notebooks/02_colab_blackwell_gpu_train.ipynb) — Pausable GPU supervisor & automated paper benchmark runner.

## Repository Layout

```text
fin-jepa/
├── configs/
│   ├── navl_aw_jepa_8m.yaml         # Base model, grid, training, and Databento plan config
│   ├── v2_queue_8m.yaml             # v2 crypto sweep (BTC+ETH, 11 jobs x 3750 steps)
│   ├── v2_queue_equities_8m.yaml    # v2 US equities sweep (SPY+QQQ, 11 jobs, batch_size=512)
│   └── legacy_v1/                   # Archived v1 queues for results/v1_btc2024 reproducibility
├── docs/                            # Mathematical specification, architecture, and leakage contract
├── native/                          # C++20 + OpenMP acceleration library and build script
├── notebooks/                       # Colab CPU ETL and GPU training notebooks
├── results/                         # Archived out-of-sample benchmark JSON/Markdown/LaTeX tables
├── scripts/                         # Trainer, baseline trainer, supervisor, evaluator, ETL CLI
├── src/fin_jepa/
│   ├── data/                        # Streaming crypto & Databento ETL, HAR, VRAM memmap batcher
│   ├── eval/                        # Multi-horizon benchmark suite, DM/Holm tests, Delta-Vega hedging
│   ├── kernels/                     # Fused Triton SSM scan and Envelope-Theorem Sinkhorn kernels
│   ├── losses/                      # PolarReg, SIGReg, RDMReg, CoupledOUMixtureLoss, Adapted-Sinkhorn
│   ├── models/                      # 2D WNO, Scattering/LogSig SSM, Laplace-Lift MoE, Transcoder, baselines
│   ├── native/                      # Typed ctypes bindings with pure-Python fallbacks
│   ├── runtime/                     # Atomic I/O, SHA-256 checkpoints, RNG restoration, retry/pause guards
│   └── surface/                     # Hard SSVI & Extended SSVI projections, Durrleman audit, Greeks, GEX
└── tests/                           # 62 unit, gradcheck, causality, arbitrage, and resume tests
```

## Citation

See [`CITATION.cff`](CITATION.cff) or cite as:

```bibtex
@software{iancu2026finjepa,
  author  = {Iancu, Andrei},
  title   = {NAVL-AW-JEPA: No-Arbitrage Volatility-Liquidity Adapted-Wasserstein World Model},
  year    = {2026},
  url     = {https://github.com/iancuuandrei/fin-jepa},
  version = {0.2.0}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
