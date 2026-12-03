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

## Empirical Benchmark Status

All evaluation runs on strictly purged chronological out-of-sample splits (`end_keys < val_start_key < test_start_key`) with real-price Delta-Vega hedging (`CVaR-95`, RMSE, half-spread costs) and 10,000-replicate fold-stratified moving-block bootstrap with Holm-Bonferroni correction. See [`results/README.md`](results/README.md) for the full ledger.

- **Archived v1 Baseline ([`results/v1_btc2024/`](results/v1_btc2024/)):** 17-model single-asset BTC 2024 sweep (Deribit + Binance). Confirmed **0.00%** static arbitrage across all SSVI models (vs 12.99%-18.87% butterfly violations for unconstrained neural decoders) and identified four bottlenecks addressed in v2: rigid 3-parameter global SSVI skew, short 40-minute receptive field vs 7-day HAR, unanchored calm-bar hedging turnover, and over-weighted `PolarReg` (`0.50 -> 0.05`).
- **Active v2 Sweeps:**
  - **Crypto Multi-Asset (`BTC + ETH`, 2024-01 to 2025-06, 36 shards):** 11-job neural queue in [`configs/v2_queue_8m.yaml`](configs/v2_queue_8m.yaml) + 5 zero-GPU baselines (`Sticky-Strike`, `HAR-RV`, `PCA-VAR`, `Calibrated SSVI`, `LightGBM GBDT`) = 16-model benchmark.
  - **US Equities (`SPY + QQQ`, 2024-08 to 2024-11 RTH, 8 Databento OPRA + ITCH shards):** 11-job neural queue in [`configs/v2_queue_equities_8m.yaml`](configs/v2_queue_equities_8m.yaml) (`78` RTH bars/day, `19,656` bars/year) + 5 zero-GPU baselines = 16-model benchmark.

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
│   ├── v2_queue_8m.yaml             # Active v2 crypto sweep (BTC+ETH, 11 jobs x 3750 steps)
│   ├── v2_queue_equities_8m.yaml    # Active v2 US equities sweep (SPY+QQQ, 11 jobs x 1500 steps)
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
