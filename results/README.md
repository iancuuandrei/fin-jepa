# Archived Benchmark Results

This directory archives the self-contained JSON, Markdown, CSV, and figure outputs backing the revised manuscript (*When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic JEPA*, [`paper/main.pdf`](../paper/main.pdf)), along with historical pre-v3 archives.

---

## Authoritative Manuscript Artifacts (v3 Stability, Crypto 49-Model Benchmark & Equities 9-Model Study)

| Path | Scope & Split (`train / val / test`) | Models / Runs | Role in Revised Manuscript |
|---|---|---:|---|
| [`confirmatory_test/`](confirmatory_test/) | **Crypto (`BTC + ETH`)**, Jan 1, 2024–Jun 30, 2025 (36 shards; `235,910 / 47,030 / 31,480` origins, 96-bar purge; `4,096` strided test windows) | **49 models** (`44` step-3,750 neural + `5` classical/tabular) | Primary held-out crypto benchmark (`Table 3`, `Table 5`, `Table 6` test half, `Table 7`, `Figures 1, 2c, 3b, 4c, 5`). |
| [`equities_liquidity_v1.json`](equities_liquidity_v1.json) | **Separate U.S. Equities (`SPY + QQQ`)**, Aug 1–Nov 29, 2024 (`XNAS.ITCH` RTH, `micro_only`, **`B = 512`**, `1,000` steps, `best.pt`; `9,656 / 1,824 / 1,306` origins) | **9 models** (3 regularizers × 3 seeds, *additional* to the 49 crypto models) | Separate cross-market liquidity study (`Table 4`, `Figure 4c`, `Section 6.4`). No step-0 `γ₀` or frozen-`z_t` probe was run in this script. |
| [`crypto_v3_trajectories.json`](crypto_v3_trajectories.json) | Logged validation & training-step trajectories for v3 crypto stability runs (including 17-step gradient probes & OU eigenvalues) | 29 stability runs | Trajectory diagnostics (`Figure 2a–b`, `Section 6.1–6.2`, `polar_naive` realized `γ_t` self-attenuation `8.67–11.22 → 0.065–0.090`). |
| [`synthetic_stability/`](synthetic_stability/) | Controlled CPU rotated multi-timescale AR(1) suites (`d = 64`, `B = 128`, 5 fresh series × 2 seeds) | **1,265 unique CPU runs** (`485 + 240 + 20 + 520`) | Controlled synthetic mechanism study (`Table 1`, `Figure 3a`, `Section 4`). |
| [`figures/`](figures/) | Rasterized PNG copies of the 5 active vector PDFs from `paper/figures/` | 5 active figures | Generated directly from archived JSONs via `python paper/generate_figures.py`. |

### Summary of Authoritative Held-Out Highlights

- **Observed regularization regimes (`confirmatory_test/paper_results.json`, 3-seed descriptive means ± SD):**
  - *Sub-critical backfiring:* `PolarReg 3/2 γ₀=0.05` (`ou_gmm`) drops to `3.0 ± 0.6` rank and `+0.111 ± 0.006` frozen-probe Spread `R²` (below `NoReg` `12.8 ± 3.5`, `+0.234 ± 0.049`); weak `SIGReg γ₀=0.05` drops to `6.2 ± 4.7` rank (`2.96` / `4.02` on Seeds 13/29; norm `0.19` on Seed 47).
  - *High-rank, low-probe ("noise-washing"):* Uncalibrated `SIGReg λ=0.05` (`γ₀ ≈ 16`, `B = 1024`) attains `60.2 ± 0.3` rank yet `+0.105 ± 0.005` frozen-probe Spread `R²` (`−0.14` gap vs. full-head `+0.243`).
  - *High-rank, high-probe non-isotropic:* Front-loaded `High → Low PolarReg 3/2` (`48.3 ± 4.1` rank, `||z|| = 7.85 ± 0.12`, Probe Spread `R² = +0.281 ± 0.010`) and `polar_naive` (`51.6 ± 1.1` rank, drifting `||z|| = 2.82 ± 1.77`, Probe Spread `R² = +0.321 ± 0.003`).
- **Equal-exposure finite-time path dependence (`3/3` seeds):** `High → Low` vs. `Low → High` (`3,150` common trailing steps, matched `Σλ_t` and `Ση_t λ_t`) separates test rank (`48.3` vs. `18.1`) and frozen Spread `R²` (`+0.281` vs. `+0.139`, `2.03×`).
- **Learned vs. frozen covariance (`ou_fixed_cov`, `3/3` seeds):** Freezing step-0 router-weighted OU covariance raises weak `PolarReg 3/2` rank **`7.2×`** (`3.02 → 21.76`) and frozen Spread `R²` **`2.35×`** (`+0.111 → +0.261`), matching the synthetic `Learned − Fixed` sign reversal (`5/5` series with both 4 experts and 1 expert).
- **Financial surface & liquidity trade-offs (`Table 5`):** Bootstrap tests condition strictly on the pre-specified single primary checkpoint `High → Low Seed 29` (`9.970%` IV RMSE; 10,000-replicate 4-fold moving-block bootstrap, `b = 15` sampled windows, Holm–Bonferroni across `48` comparators per metric family). Unconstrained `Sup. Transformer+MLP` achieves the lowest overall IV RMSE (`9.567%`, `p_H = 0.0222` favoring comparator) at `5.45%` calendar / `17.69%` butterfly violations; `HardESSVISurfaceHead` models achieve `0.00% / 0.00%` observed grid violations (`Surface-Only JEPA` `9.945%` with near-zero liquidity skill; multimodal `polar_naive` `9.977%` and `High → Low` `9.979%`, `-4.49` IV pts vs. arbitrage-free `Calibrated SSVI-AR(1)` `14.469%`, Seed-29 `p_H = 0.0048`). Calendar (`176` pairs) and butterfly (`168` nodes) rates are always reported separately and never summed.
- **Separate U.S. equities study (`equities_liquidity_v1.json`, `B = 512`, `micro_only`, 9 models):** `PolarReg 1/1 (λ=0.05)` drops rank below `NoReg` (`21.72 ± 5.60` vs. `32.22 ± 7.27`), while `SIGReg (λ=0.05)` reaches `42.19 ± 0.52` rank and `+0.285 ± 0.008` full-head RV `R²` (cross-market evidence consistent with Proposition 3, not causal isolation of batch size alone).

---

## Historical Pre-v3 Archives (Preserved for Provenance Only)

The subdirectories below store outputs from earlier pre-v3 prototype sweeps (using the legacy direct-quantile `PolarReg` loss and legacy `SIGReg` normalization prior to the v3 Epps–Pulley / detached-target alignment audit):

| Directory | Dataset & Split | Sweep Config | Models | Status |
|---|---|---|---:|---|
| [`v1_btc2024/`](v1_btc2024/) | BTC 2024 (12 Deribit + Binance shards) | [`configs/legacy_v1/ablation_queue_8m.yaml`](../configs/legacy_v1/ablation_queue_8m.yaml) | 17 | Historical v1 archive |
| [`v2_crypto_btc_eth/`](v2_crypto_btc_eth/) | BTC + ETH 2024-01 to 2025-06 (36 shards) | [`configs/v2_queue_8m.yaml`](../configs/v2_queue_8m.yaml) (`3,750` × `1024`) | 16 | Historical v2 archive (legacy loss scaling) |
| [`v2_equities_spy_qqq/`](v2_equities_spy_qqq/) | SPY + QQQ 2024-08 to 2024-11 RTH (8 OPRA + ITCH shards; raw OPRA quotes had `12.56%` calendar and `13.40%` butterfly grid violations on `Sticky-Strike`) | [`configs/v2_queue_equities_8m.yaml`](../configs/v2_queue_equities_8m.yaml) (`1,000` × `512`) | 16 | Historical v2 archive (legacy loss scaling) |

> **Note on archival completeness:** `confirmatory_test/paper_results.json` archives aggregate metrics and bootstrap CIs/p-values rather than raw per-window loss vectors, and `equities_liquidity_v1.json` archives 3-seed summary statistics. See [`paper/REVISION_REPORT.md`](../paper/REVISION_REPORT.md) Section 4 for full archival provenance details.
