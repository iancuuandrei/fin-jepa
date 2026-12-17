# Architecture, Systems & Ablation Specification — `NAVL-AW-JEPA`

> **Normative Architectural & Systems Design Document for `fin-jepa`**  
> Covers inductive biases, exact tensor contracts, verified parameter budgets, mixed-precision boundaries, C++20/Triton acceleration, and the predeclared A1–A6 experimental protocol.

---

## 1. Architectural Design Principles & Empirical Rationale

Every design choice in `NAVL-AW-JEPA` is grounded in three architectural design principles for financial representation learning:

1. **Compressive Representation Regime ($`D_{\mathrm{in}} \gg d_{\mathrm{lat}}`$):**  
   Anti-collapse regularizers fail when asked to *expand* a tiny low-dimensional feature vector into a high-dimensional latent sphere. Here, each context window contains $`8 \times (4 \times 16 \times 12 + 32 \times 8) = 8{,}192`$ spatiotemporal inputs compressed aggressively into $`d_{\mathrm{lat}} \in \{32, 48, 64\}`$ (compression ratio $`>128\times`$).
2. **Structurally Constrained Mixing (Feng et al., [arXiv:2609.31680](https://arxiv.org/abs/2609.31680)):**  
   Unconstrained dense global self-attention over noisy financial tick tokens memorizes idiosyncratic noise and scales quadratically. We replace unconstrained temporal/spatial attention with **physics-matched constrained operators**:
   - **2D Factorized Wavelet–Fourier Neural Operator (WNO/FNO)** on option surfaces: Fourier spectral modes capture smooth global skew/term-structure coupling, while 2D Haar wavelet detail filters localize sharp ATM/0DTE volatility kinks.
   - **Parameter-Free Scattering + Depth-2 Log-Signature + Real-Diagonal Selective SSM** on microstructure: strictly negative real poles ($`\mathrm{decay}_t = \exp(-\Delta t \cdot \mathrm{softplus}(\log a)) \in (0, 1)`$) guarantee non-oscillatory $`O(T)`$ causal filtering.
3. **Right-Sized Financial Scaling Ladder (Merchant et al., `Market-1T`, [arXiv:2610.09048](https://arxiv.org/abs/2610.09048)):**  
   Financial time series exhibit strong non-stationarity and finite effective degrees of freedom; empirical financial scaling laws place the optimal capacity sweet spot around **5M–12M trainable parameters**. Rather than guessing, we lock four presets spanning **0.50M → 34.06M** parameters to measure scaling curves directly.

---

## 2. Verified Parameter Scaling Ladder

To keep `base_8m` inside the ~8M–10M regime without sacrificing operator depth, [`SpectralConv2d`](../src/fin_jepa/models/encoders.py) uses a **Tucker/rank-factorized spectral bottleneck** (`rank = max(16, channels // 2)`, `modes_k = 5`, `modes_tau = 4`), reducing spectral weight count by ~4x compared to dense complex 4D tensors while retaining full expressivity and `bfloat16`/`safetensors` compatibility (storing real and imaginary weights separately).

| Preset | `d_model` | `d_lat` | WNO Layers | Micro SSM Layers | MoE Experts (Top-2) | Predictor Hidden | Trainable Params (v1 / v2) | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tiny` | 64 | 32 | 2 | 2 | 2 | 128 | **0.50M / 0.51M** | Unit tests, CPU smoke, lower scaling anchor |
| `small_2m` | 128 | 48 | 3 | 3 | 4 | 224 | **2.65M / 2.67M** | Mid-scale ladder anchor |
| **`base_8m`** *(primary)* | 224 | 64 | 4 | 4 | 4 | 384 | **9.72M / 9.74M (`9,741,071`)** | Primary research model (all v2/v3 benchmarks & stability interventions) |
| `large_24m` | 352 | 64 | 6 | 6 | 8 | 512 | **34.06M / 34.09M** | Upper scaling boundary test |

*(Verify exact parameter counts anytime via `python -m fin_jepa.cli inspect-presets`.)*

---

## 3. Canonical Tensor Contracts

| Tensor | Shape | Dtype (Storage / GPU) | Semantics |
|---|---|---|---|
| `context_surface` | `(B, T_ctx, 4, 16, 12)` | `float16` / `bfloat16` | Channels: `0`: total variance $`w`$, `1`: bid-ask IV spread, `2`: $`\mathrm{sign}(\mathrm{GEX})\ln(1+|\mathrm{GEX}|)`$, `3`: $`\ln(1 + \sum|\mathrm{OI}|)`$. |
| `surface_mask` | `(B, T_ctx, 16, 12)` | `float16` / `bfloat16` | Product of real quote availability (`observed_mask`) and random JEPA visibility mask (`1 - mask_ratio`). |
| `context_micro` | `(B, T_ctx, 32, 8)` | `float16` / `bfloat16` | Causal Kyle–Obizhaeva normalized channels: cumulative vol-scaled return, `arcsinh(OFI)`, log relative spread, imbalance, log RV, causal activity z-score $`\ln W`$, scaled GEX, short-gamma stress interaction. |
| `context_har` | `(B, 12)` | `float32` | Strictly causal 12-feature 7-day multi-scale Corsi HAR summary at the current bar origin, injected into the liquidity residual skip of `NAVL-AW-JEPA` and neural baselines. |
| `future_surface` | `(B, H, 4, 16, 12)` | `float16` / `bfloat16` | Unmasked target surfaces at horizons $`H = (1, 4, 15, 60)`$ bars (+5m, +20m, +75m, +5h). |
| `future_micro` | `(B, H, 32, 8)` | `float16` / `bfloat16` | Unmasked target microstructure streams at horizons $`H`$. |
| `future_liquidity_targets` | `(B, H, 2)` | `float32` | Future log ratios $`\big(\ln(\mathrm{RV}_{t+h}/\mathrm{RV}_t),\; \ln(\mathrm{spread}_{t+h}/\mathrm{spread}_t)\big)`$. |
| `valid_bar_mask` | `(N_steps,)` | `uint8` | `1` iff real underlying activity occurred in bar $`t`$; `0` on outages, halts, and empty bars. |
| `bar_timestamps_ms` | `(N_steps,)` | `int64` | Exact UTC epoch milliseconds per bar (required for non-uniform RTH equity calendars). |

---

## 4. Hybrid High-Performance Systems Architecture

```mermaid
flowchart LR
    subgraph CPU["Stage 1: Streaming CPU ETL (<250 MB RAM)"]
        RAW["Deribit JSONL + Binance Vision ZIPs"]
        STREAM["Chunked Reader + np.bincount"]
        CPP["C++20 + OpenMP Engine<br/>BS IV Solver + 2D Surface & GEX"]
        SHARD["Atomic float16 Memmap Shards<br/>valid_bar_mask + SHA-256"]
        RAW --> STREAM --> CPP --> SHARD
    end

    subgraph GPU["Stage 2: GPU-Resident Training"]
        NVME["Local NVMe Shard Copy"]
        VRAM["VRAM-Resident Multi-Shard Pool<br/>Segment Isolation + Purged Splits"]
        TRITON["BF16 + Triton SRAM Kernels<br/>Fused SSM + Envelope Sinkhorn"]
        CKPT["Atomic RNG-Exact Checkpoints"]
        NVME --> VRAM --> TRITON --> CKPT
    end

    SHARD -->|"Persisted Shards"| NVME
```

### 4.1 Mixed-Precision & `torch.compile` Boundary Map

Under Blackwell `bfloat16` autocast, 7-bit mantissa precision can destabilize FFTs, exponentials, variance differences, and log-probabilities. `NAVL-AW-JEPA` therefore enforces explicit **FP32 islands** (with negligible compute overhead):

| Module | Precision | Rationale |
|---|---|---|
| 2D Convs, MLPs, GRU, Linear Projections | **`bfloat16`** | Maximum Tensor Core throughput on RTX PRO 6000 Blackwell. |
| [`SpectralConv2d`](../src/fin_jepa/models/encoders.py) (`rfft2` / `irfft2`) | **FP32** | Avoids complex FFT precision loss and cuFFT half-precision constraints. |
| [`HardSSVISurfaceHead`](../src/fin_jepa/surface/no_arbitrage.py) / [`HardESSVISurfaceHead`](../src/fin_jepa/surface/no_arbitrage.py) & `surf_loss` | **FP32** | Preserves exact Durrleman convexity $`g(k, \tau) \ge 0`$ and clean $`\ln(w)`$ gradients across both global SSVI (v1) and per-tenor Extended SSVI (v2). |
| [`LaplaceLiftMoEPredictor`](../src/fin_jepa/models/predictor.py) mixture variance | **FP32** | Parallel-axis formula $`\mathbb{E}[\sigma_e^2] + \mathbb{E}[(\mu_e - \mu)^2]`$ prevents catastrophic cancellation. |
| [`PolarRegLoss`](../src/fin_jepa/losses/polar_reg.py) & [`LatentAdaptedWassersteinLoss`](../src/fin_jepa/losses/adapted_sinkhorn.py) | **FP32** | Exact order-statistic quantiles and log-domain Sinkhorn stability. |
| [`triton_ops.py`](../src/fin_jepa/kernels/triton_ops.py) & SciPy quantile cache | `@torch.compiler.disable` | Prevents `torch.compile` graph-break failures on custom Triton autograd & SciPy helpers while compiling the rest of the network cleanly. |

---

## 5. Predeclared 1-Variable Ablation Matrix

Every scientific contrast is isolated by changing **one controlled component** relative to the primary `base_8m` configuration (v3 stability & benchmark queues in [`configs/v3_stability_crypto_8m.yaml`](../configs/v3_stability_crypto_8m.yaml) and [`configs/v3_stability_crypto_multiseed_8m.yaml`](../configs/v3_stability_crypto_multiseed_8m.yaml); historical v2/v1 queues in [`configs/v2_queue_8m.yaml`](../configs/v2_queue_8m.yaml), [`configs/v2_queue_equities_8m.yaml`](../configs/v2_queue_equities_8m.yaml), and [`configs/legacy_v1/ablation_queue_8m.yaml`](../configs/legacy_v1/ablation_queue_8m.yaml)), keeping data shards, purged splits, batcher RNG, optimizer, and step count matched:

| Contrast ID | Control | Treatment | Evaluated Question |
|---|---|---|---|
| **A1 & v3 Stability (Regularizer & Schedule)** | `SIGReg` / `NoReg` / `Low → High` | **`High → Low PolarReg 3/2`**, **`polar_naive`**, **`ou_fixed_cov`** | Tests sub-critical backfiring, finite-time path dependence under matched nominal & LR-weighted exposure, learned-covariance amplification (`ou_fixed_cov`), and frozen-probe vs. full-head divergence. |
| **A2 (Dynamics Loss)** | Point `MSE` / Marginal `W_2` / Empirical `AW_2` / `ou_fixed_cov` | **`ou_gmm` (Coupled-OU Mixture)** | Evaluates closed-form multi-horizon Cholesky transition likelihood and isolates the net effect of learned state-dependent OU covariances against fixed-covariance controls. |
| **A3 (Surface Physics)** | Unconstrained MLP readout | **Hard Extended SSVI (`eSSVI`)** | Enforces Hendriks & Martini (2019) / Corbetta et al. (2019) box-cone constraints across $[\tau_1, \tau_{12}]$ and achieves `0.00% / 0.00%` observed calendar/butterfly grid violations vs. unconstrained neural violations (`4.13%–5.45%` / `17.69%–21.35%`). |
| **A4 (Controlled Backbone & Mixing)** | Supervised same-backbone (`W-FNO+SSM+Laplace+eSSVI+HAR`) & HAR-matched dense Transformers | **`NAVL-AW-JEPA` (joint end-to-end training)** | Evaluates joint end-to-end JEPA multi-task optimization against matched supervised deep backbones and unconstrained Transformers (reporting exact accuracy–arbitrage trade-offs). |
| **A5 (Cross-Modal GEX)** | `surface_only` & `micro_only` | **`multimodal`** | Evaluates joint options + microstructure encoding against unimodal ablations (`Surface-Only` reaches `9.945%` IV RMSE with near-zero liquidity skill; `multimodal` preserves both surface and liquidity forecasting). |
| **A6 (Sparsity Paradigm)** | Intrinsic `RDMReg` bottleneck | **Continuous latents + Extrinsic 16x JumpReLU Transcoder** | Decouples continuous predictive geometry from post-hoc sparse circuit discovery. |
