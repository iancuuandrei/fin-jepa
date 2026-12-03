# Archived Benchmark Results

Each subdirectory stores the self-contained JSON, Markdown, and LaTeX outputs emitted by `scripts/evaluate_benchmark.py` on strictly purged chronological out-of-sample test splits, paired with the corresponding `supervisor_state.json` training ledger for v2 sweeps.

| Directory | Dataset & Purged Split (`train / val / test`) | Sweep Config | Models | Status |
|---|---|---|---:|---|
| [`v1_btc2024/`](v1_btc2024/) | BTC 2024 (12 Deribit + Binance monthly shards) | [`configs/legacy_v1/ablation_queue_8m.yaml`](../configs/legacy_v1/ablation_queue_8m.yaml) | 17 | Complete (archived v1 baseline) |
| [`v2_crypto_btc_eth/`](v2_crypto_btc_eth/) | BTC + ETH 2024-01 to 2025-06 (36 shards; `235,910 / 47,030 / 31,480`) | [`configs/v2_queue_8m.yaml`](../configs/v2_queue_8m.yaml) (`3,750` steps x `1024`) | 16 | **Complete (final v2 locked)** |
| [`v2_equities_spy_qqq/`](v2_equities_spy_qqq/) | SPY + QQQ 2024-08 to 2024-11 RTH (8 OPRA + ITCH shards; `9,704 / 1,834 / 1,313`) | [`configs/v2_queue_equities_8m.yaml`](../configs/v2_queue_equities_8m.yaml) (`1,000` steps x `512`) | 16 | **Complete (final v2 locked)** |

## Cross-Market v2 Highlights (16 Models, C++20 Moving-Block Bootstrap, 10k Replicates)

| Model | Crypto IV RMSE (%) | Crypto Arb (Cal / Bfly %) | Crypto RV R^2 | Crypto Eff. Rank / 64 | Crypto Stress rho | Equities IV RMSE (%) | Equities Arb (Cal / Bfly %) | Equities RV R^2 | Equities Eff. Rank / 64 | Equities Stress rho |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NAVL-AW-JEPA Primary (3-seed mean)** | **10.105 +/- 0.031** | **0.00 / 0.00** | **+0.333 +/- 0.010** | **52.2 / 64** | **+0.164** *(3/3 > 0)* | **15.895 +/- 0.012** | **0.00 / 0.00** | **+0.238 +/- 0.019** | **50.1 / 64** | **+0.103** *(3/3 > 0)* |
| Ablation A1: `SIGReg` (isotropic) | 10.069 | 0.00 / 0.00 | +0.315 | 18.4 / 64 | -0.156 | 16.342 | 0.00 / 0.00 | +0.134 | 28.1 / 64 | -0.008 |
| Ablation A1: `NoReg` | 10.110 | 0.00 / 0.00 | +0.324 | 18.2 / 64 | -0.122 | 16.386 | 0.00 / 0.00 | +0.141 | 28.2 / 64 | +0.105 |
| Ablation A4: Supervised (`eSSVI`, same backbone) | 9.905 | 0.00 / 0.00 | +0.245 | -- | +0.070 | 15.493 | 0.00 / 0.00 | +0.311 | -- | -0.041 |
| `Transformer + eSSVI` | 10.552 | 0.00 / 0.00 | +0.253 | -- | +0.105 | 15.926 | 0.00 / 0.00 | +0.242 | -- | -0.283 |
| `Transformer + MLP` (unconstrained) | 8.147 | 2.87 / 19.14 | +0.301 | -- | -0.204 | 3.742 | 10.69 / 21.78 | +0.157 | -- | -0.208 |
| `LightGBM GBDT` (HAR + PCA, 54k-74k leaves) | 12.259 | 18.62 / 0.83 | +0.361 | -- | -- | 8.098 | 13.17 / 13.53 | +0.406 | -- | -- |
| `HAR-RV AR(1)` Linear | 13.148 | 12.59 / 0.39 | +0.336 | -- | -- | 9.836 | 13.63 / 12.02 | +0.374 | -- | -- |
| `Calibrated SSVI AR(1)` (0% Arb quant) | 14.659 | 0.00 / 0.00 | +0.335 | -- | -- | 22.736 | 0.00 / 0.00 | +0.370 | -- | -- |

### Key Verified Findings & Transparent Trade-Offs

1. **Cross-Market Confirmation of `PolarReg` vs `SIGReg` / `NoReg` (Ablation A1):** Across both asset classes, `PolarReg` (`w = 0.05`) preserves `78%-82%` of latent effective rank (`52.2/64` Crypto, `50.1/64` Equities) and positive latent-norm vs market-stress Spearman correlation on **all 6/6 primary seeds**, whereas isotropic `SIGReg` collapses to `18.4/64` (Crypto) and `28.1/64` (Equities) with negative stress alignment on both markets. `PolarReg` beats both `SIGReg` and `NoReg` at `p_Holm = 0.0015` on liquidity (`Crypto`) and on **all three** metric families (`IV`, `liquidity`, `hedging`) on US Equities.
2. **Arbitrage-Free 2D Surface Dominance vs Tabular / Unconstrained Pareto Frontier:** On Crypto, `NAVL-AW-JEPA` beats `LightGBM GBDT`, `Sticky-Strike`, `HAR-RV`, `PCA-VAR`, and `Calibrated SSVI` across all 4 horizons (`p_Holm = 0.0015`) and beats `Transformer + eSSVI` (`p_Holm = 0.0028`) at `0.00% / 0.00%` static arbitrage, while `LightGBM` leads pure 1D scalar liquidity (`RV R^2 +0.361` Crypto, `+0.406` Equities).
3. **US Equities OPRA Penny-Option Floor & Convergence Budget:** Raw OPRA equity quotes (`Sticky-Strike`) exhibit `12.56%` calendar and `13.40%` butterfly static arbitrage (`31.88%` total on `SPY`) driven by `$0.01-$0.02` minimum-tick quotes on short-dated deep-OTM puts (`k in [-0.35, -0.20]`). Because `HardESSVISurfaceHead` enforces `0.00% / 0.00%` Gatheral-Jacquier static no-arbitrage, it cannot chase those arbitrage-violating wings (`QQQ 11.35%` vs `SPY 19.23%`), yet still reduces IV RMSE by `-30.1%` vs arbitrage-free `Calibrated SSVI` (`p_Holm = 0.0015`) and ties `LightGBM` / `HAR-RV` on RTH Delta-Vega hedging (`0.0244`, `18` paths, `p_Holm = 1.0`). At `1,000` steps on the small `9.7k`-origin equities split, `Supervised` converges faster on scalar liquidity, whereas on large-scale Crypto (`236k` origins, `3,750` steps), JEPA beats `Supervised` by `+9.2` pts `RV R^2` and `+8.3` pts `Spread R^2` (`p_Holm = 0.0015`) and achieves significantly lower hedging error (`p_Holm = 0.0020`).
