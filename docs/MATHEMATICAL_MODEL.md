# Mathematical Specification — `NAVL-AW-JEPA`

> Formal mathematical specification of `fin-jepa`, tracing a coupled volatility-surface and order-book snapshot from causal inputs through latent dynamics, arbitrage-free surface projection, sparse interpretability, and Delta-Vega hedging evaluation.

---

## Pipeline Overview

Directional spot returns are near-noise at intraday horizons, whereas **implied-volatility surfaces, order-book liquidity dry-ups, and dealer-driven regime shifts** obey tight structural constraints. `NAVL-AW-JEPA` models both markets jointly in six stages:

```mermaid
flowchart LR
    S1["1. Inputs<br/>Options Surface +<br/>Order Flow &amp; HAR"] --> S2["2. Latent Space<br/>64-D State z_t<br/>(PolarReg)"]
    S2 --> S3["3. Predictor<br/>4 Regime Experts +<br/>16 Rough Poles"]
    S3 --> S4["4. Transition Loss<br/>Coupled-OU GMM<br/>(AW2 Upper Bound)"]
    S3 --> S5["5. Surface Output<br/>Hard eSSVI Head<br/>(0.00% Arb)"]
    S2 -.->|"Frozen"| S6["6. Interpretability<br/>16x Sparse<br/>Transcoder"]
```

1. **Observe both markets (Section 1):** Read the 2D options implied-variance surface (including signed Dealer Gamma Exposure), high-frequency underlying order flow, and strictly causal multi-scale HAR summaries (`5m / 1h / 1d / 1w`).
2. **Regularize latent geometry (Section 2):** Compress both streams into a 64-D state $`z_t`$ regularized by **`PolarReg`**, allowing vector radius $`\|z_t\|`$ to track stress intensity while unit direction encodes regime.
3. **Propagate rough memory across regimes (Section 3):** Route $`z_t`$ through a **4-expert Laplace-Lift SSM** (16 strictly positive poles) that captures rough volatility memory ($`H \approx 0.1`$) across `+5m, +20m, +75m, +5h`.
4. **Match multi-horizon conditional laws causally (Section 4):** Train the predictor with closed-form **Coupled-OU Mixture Likelihood (`ou_gmm`)**, bounding bicausal $\mathcal{AW}_2^2$ via the bicausal Talagrand inequality (with empirical Adapted-Sinkhorn `aw2` retained for ablation A2).
5. **Decode arbitrage-free option surfaces (Section 5):** Project predicted states through **Hard Extended SSVI (`HardESSVISurfaceHead`)** with masked causal ATM anchor modulation, guaranteeing **0.00% static arbitrage** across all strikes and maturities.
6. **Inspect circuits & hedge real options (Sections 6–7):** Fit a post-hoc **16x JumpReLU Sparse Transcoder** on frozen latents and evaluate on real-price **Delta-Vega hedging PnL & CVaR-95**.

---

## 1. The Two Market Inputs & Why They Are Coupled

### 1.1 Representing the Options Market as Total Variance

Instead of raw option prices (which mix spot level, strike, and time), we represent the options market on a canonical 2D grid of **log-moneyness** $`k = \ln(K / F_\tau)`$ (`16` strikes) and **time to maturity** $`\tau`$ (`12` tenors from 1 day to 180 days) using **total implied variance**:

```math
w(k, \tau, t) \;=\; \sigma_{\mathrm{IV}}^2(k, \tau, t) \cdot \tau \;>\; 0
```

Working in $`w(k, \tau)`$ makes no-arbitrage geometry dramatically cleaner: calendar no-arbitrage is simply non-decreasing $`w`$ along maturity $`\tau`$.

### 1.2 The Dealer Gamma–Liquidity Feedback Loop

**Intuition:** Options market makers stay delta-neutral by continuously hedging in the underlying futures/stock market. Their positioning flips how the entire market behaves:
- When dealers are **long gamma** ($`\mathrm{GEX}_t > 0`$), they automatically buy dips and sell rallies—*supplying liquidity* and calming volatility.
- When dealers flip **short gamma** ($`\mathrm{GEX}_t < 0`$), hedging forces them to sell into drops and buy into rallies—*draining liquidity* and amplifying moves into crashes.

Aggregate **Dealer Gamma Exposure (GEX)** per 1% spot move sums signed dealer inventory $`s_i \cdot \mathrm{OI}_i`$ times Black–Scholes gamma $`\Gamma_i`$ across active contracts (multiplier $`M`$):

```math
\mathrm{GEX}_t \;=\; \sum_{i} s_i \,\Gamma_i \,\mathrm{OI}_i \, M \, S_t^2 \cdot 10^{-2}
```

When mechanical dealer hedging demand $`\Delta Q_t^{\mathrm{hedge}} \approx -\mathrm{GEX}_t \cdot (\Delta S_t / S_t)`$ hits an order book with Kyle price-impact illiquidity $`\lambda_t`$, any external flow shock $`\Delta Q_t^{\mathrm{exo}}`$ gets amplified by:

```math
\frac{\Delta S_t}{S_t} \;=\; \frac{\lambda_t \, \Delta Q_t^{\mathrm{exo}}}{1 + \lambda_t \, \mathrm{GEX}_t}
```

> [!IMPORTANT]
> **Why coupling both markets matters:** As $`\lambda_t \, \mathrm{GEX}_t \to -1^+`$, the denominator collapses toward zero—liquidity vanishes and volatility explodes nonlinearly. A spot-only model is blind to $`\mathrm{GEX}_t`$; an options-only model is blind to order-book illiquidity $`\lambda_t`$.

*Implementation:* [`compute_dealer_gex`](../src/fin_jepa/surface/no_arbitrage.py), [`crypto_etl.py`](../src/fin_jepa/data/crypto_etl.py) (causal taker-aggressor inventory decay), [`databento_etl.py`](../src/fin_jepa/data/databento_etl.py) (strictly prior-day $`T - 1`$ OI). Raw dollar GEX is compressed via $`\mathrm{sign}(g)\ln(1 + |g|)`$ so extreme BTC/SPY values stay finite in `float16`.

### 1.3 Making Microstructure Universal & Strictly Causal

**Intuition:** A raw dollar spread on BTC at 65,000 looks completely different from SPY at 520. To let one model transfer across assets and volatility eras without memorizing price levels, we normalize microstructure streams using **Kyle–Obizhaeva (2016) trading activity**:

```math
W_t \;=\; \sigma_t \, P_t \, V_t
```

where $`\sigma_t`$ is realized volatility, $`P_t`$ is price, and $`V_t`$ is volume. Every feature is scaled using **strictly causal exponential moving averages** (bar $`t`$ only ever sees bars $`0 \dots t`$, never future bars in the month). When top-of-book `bookTicker` quotes are absent (such as post-April 2024 Binance Vision), we extract the **realized trade-bounce effective spread** directly from buyer- vs. seller-initiated executions in `aggTrades`:

```math
\hat{h}_{\mathrm{eff}} \;=\; \frac{|\bar{P}_{\mathrm{buy}} - \bar{P}_{\mathrm{sell}}|}{\tfrac{1}{2}(\bar{P}_{\mathrm{buy}} + \bar{P}_{\mathrm{sell}})}
```

To summarize each 32-sub-step burst of order flow without brittle attention over irregular ticks, [`WaveletScatteringLogSig`](../src/fin_jepa/models/encoders.py) extracts multi-scale Haar wavelet scattering coefficients plus **Depth-2 Lévy Areas**:

```math
A_{ab}(X) \;=\; \frac{1}{2}\sum_{k=1}^{L-1}\Big(\tilde{X}_{k+\frac{1}{2}}^{a}\,\Delta X_k^{b} - \tilde{X}_{k+\frac{1}{2}}^{b}\,\Delta X_k^{a}\Big), \qquad 1 \le a < b \le C
```

**How to read $`A_{ab}`$:** It measures **signed lead–lag area** between channel $`a`$ and channel $`b`$ (for example, whether sell order flow *precedes* spread widening). Crucially, Lévy areas are invariant to clock-speed/time-warping, so fast bursts and slow minutes map to the exact same geometry.

---

## 2. Shaping the 64-D Latent Space (`PolarReg`)

**The problem:** A Joint-Embedding Predictive Architecture (JEPA) predicts future embeddings from past embeddings. Without a regularizer, the encoder cheats by outputting the same constant vector everywhere (**representation collapse**).

**Why standard Gaussian regularizers hurt finance:** Recent JEPA regularizers like `SIGReg` force embeddings into an isotropic Gaussian $`\mathcal{N}(0, I_d)`$. Write any embedding vector in **polar coordinates** as $`u_i = \rho_i \hat{u}_i`$, where:
- $`\rho_i = \|u_i\|_2`$ is the **radius** (magnitude / intensity), and
- $`\hat{u}_i = u_i / \rho_i \in \mathbb{S}^{d-1}`$ is the **angle** (unit direction).

An isotropic Gaussian forces radius and direction to be **statistically independent** ($`\rho \perp \hat{u}`$)—squashing calm days and 5-sigma liquidity crashes onto the same average shell.

**Our solution — `PolarReg` (Das & Chaudhari, [arXiv:2611.31216](https://arxiv.org/abs/2611.31216)):** Match the radial marginal and the angular marginal **separately**, without forcing independence:

```math
\mathcal{L}_{\mathrm{PolarReg}}(U) \;=\; \frac{1}{b\,d}\sum_{r=1}^{b}\left(\rho_{(r)} - q_r^{\chi}\right)^2 \;+\; \frac{d}{m}\sum_{r=1}^{m}\left(S_{(r)} - q_r^{\mathrm{sphere}}\right)^2
```

- $`\rho_{(r)}`$ are the sorted batch norms, matched against exact chi-distribution quantiles $`q_r^{\chi} = F_{\chi_d}^{-1}\!\big((r - 0.5)/b\big)`$.
- $`S_{(r)}`$ are the $`m = b(b-1)/2`$ sorted pairwise cosines $`\langle \hat{u}_i, \hat{u}_j \rangle`$, matched against exact uniform-sphere quantiles $`q_r^{\mathrm{sphere}}`$ (where $`(1 + S)/2 \sim \mathrm{Beta}((d-1)/2,\,(d-1)/2)`$).
- The $`1/d`$ and $`d`$ factors keep both loss terms $`O(1)`$ across all latent dimensions (`32, 48, 64`).

> [!TIP]
> **Intuition:** Because `PolarReg` does *not* enforce $`\rho \perp \hat{u}`$, the encoder is free to place calm states at small norms in one directional cone and Gamma-Flip stress states at large norms in another cone—giving us an automatic stress gauge ($`\|z_t\|`$) and regime classifier ($`z_t / \|z_t\|`$).

*Implementation:* [`PolarRegLoss`](../src/fin_jepa/losses/polar_reg.py) (with `SIGRegLoss` and `RDMRegLoss` included for ablation A1).

---

## 3. Forecasting Regimes & Rough Memory (`Laplace-Lift MoE`)

**The problem:** Market volatility has **rough memory**—autocorrelation decays slowly like a power law $`G(\Delta t) \propto \Delta t^{-\gamma}`$ (Rough Bergomi Hurst exponent $`H \approx 0.1`$), not a single exponential—and its dynamics switch sharply across regimes (calm positive-gamma vs. squeeze vs. crash).

**Bernstein–Widder Markovian Lift:** Any completely monotone power-law decay kernel can be written as a positive weighted sum of decaying exponentials across log-spaced timescales (from 1 bar to ~500 bars):

```math
G(\Delta t;\, z_t) \;=\; \sum_{k=1}^{M} w_k(z_t) \, e^{-\alpha_k(z_t)\,\Delta t}, \qquad \alpha_k(z_t) > 0, \quad w_k(z_t) \ge 0
```

In [`LaplaceLiftMoEPredictor`](../src/fin_jepa/models/predictor.py), **$`E = 4`$ regime experts** (Top-2 sparse routing with Switch load balancing) each evolve $`M = 16`$ strictly positive poles ($`\alpha_k > 0`$ via `softplus`, $`w_k \ge 0`$ via `softmax`) to forecast conditional means $`\mu_e`$ and variances $`\sigma_e^2`$ across all four horizons (`+5m, +20m, +75m, +5h`) in a single pass.

**Combining experts cleanly in FP32:** When two regime experts disagree, uncertainty should *increase* (epistemic regime uncertainty). Combining routed gates $`g_e(z_t)`$ via the exact parallel-axis variance formula keeps total variance strictly positive and immune to BF16 cancellation:

```math
\mu_{\mathrm{mix}} \;=\; \sum_{e=1}^{E} g_e \, \mu_e, \qquad \sigma_{\mathrm{mix}}^2 \;=\; \sum_{e=1}^{E} g_e \Big(\sigma_e^2 + (\mu_e - \mu_{\mathrm{mix}})^2\Big)
```

### Two Built-In Crash Early-Warning Signals

1. **Critical Slowing Down (CSD):** As a dynamical system approaches a tipping point (Gamma Flip / liquidity break), its slowest decay rate approaches zero—shocks stop mean-reverting:

```math
\kappa_{\min}(t) \;=\; \sum_{e=1}^{E} g_e(z_t)\,\min_{1 \le k \le M} \alpha_k^{(e)}(z_t) \;\longrightarrow\; 0^+
```

2. **Gamma-Flip Ambiguity:** Normalized router entropy $`H(\pi_t) = -\frac{1}{\ln E}\sum_e \pi_e \ln \pi_e \in [0, 1]`$ spikes when the market sits right on a regime boundary.

---

## 4. Training on Joint Multi-Horizon Distributions Without Leakage (`ou_gmm` & `AW2`)

**Why point MSE fails:** Suppose given today's negative-gamma state, there is a 70% chance the market stays quiet and a 30% chance volatility doubles. Minimizing squared error forces the model to predict the **blurry average** of the two—an unrealistic middle state that underestimates tail risk.

**Why ordinary optimal transport ($`W_2`$) also fails:** Backhoff-Veraguas et al. (2020) proved that dynamic hedging values $`V(\mu)`$ are **discontinuous** under ordinary $`W_2`$, because ordinary $`W_2`$ allows couplings that match paths by peeking at future outcomes (filtration leakage). Restricting transport to **bicausal couplings** defines the **Adapted 2-Wasserstein distance** ($`\mathcal{AW}_2`$), restoring Lipschitz stability for every dynamic hedging objective:

```math
\big|V(\mu) - V(\nu)\big| \;\le\; L \cdot \mathcal{AW}_2(\mu, \nu)
```

### 4.1 Closed-Form Coupled-OU Mixture Likelihood (`transition_loss="ou_gmm"`)

When the encoder targets stationary unit coordinate variance and each regime expert evolves a completely monotone decay kernel $`G_e(h) = \sum_{k=1}^M w_{e,k} e^{-\alpha_{e,k} h}`$ ($`\sum_k w_{e,k} = 1`$), those two assumptions already specify the **exact joint Gaussian conditional covariance** across all forecast horizons $`h_1 < \dots < h_H`$ via the superposition-of-OU Schur complement:

```math
\mathrm{Cov}_e(h_a, h_b \mid z_t) \;=\; G_e(|h_a - h_b|) \;-\; G_e(h_a)\,G_e(h_b)
```

This adds **zero extra covariance parameters** (the same poles and weights define both the mean persistence and the exact $`H \times H`$ cross-horizon covariance) and solves three structural weaknesses of empirical Sinkhorn losses simultaneously:

1. **Exact Cross-Horizon Correlation & Zero k-NN Curse of Dimensionality:** In 64 dimensions at batch size 1024, nearest-neighbor conditioning collapses toward unconditional batch draws; a $`4 \times 4`$ Cholesky solve in [`CoupledOUMixtureLoss`](../src/fin_jepa/losses/ou_likelihood.py) evaluates the exact joint likelihood cleanly with zero particles or neighbor bias.
2. **True Multimodality (One Regime Per Path):** Rather than collapsing the 4 experts into a single moment-matched Gaussian before scoring, we retain each expert as a distinct mixture component over the full $`H`$-step trajectory via `logsumexp`:

```math
\mathcal{L}_{\mathrm{OU\text{-}GMM}} \;=\; -\frac{1}{H\,d_{\mathrm{lat}}}\,\mathbb{E}\!\left[\ln\sum_{e=1}^{E} g_e(z_t)\,\mathcal{N}\!\Big(z_{t+\mathbf{h}};\; \boldsymbol{\mu}_e(z_t),\; \mathrm{diag}(\mathbf{s}_e^2) \otimes C_e(z_t)\Big)\right]
```

3. **Certified Adaptedness Upper Bound & Closed-Form Gaussian $`\mathcal{AW}_2`$:** By the bicausal Talagrand inequality (Backhoff-Veraguas et al., 2016), minimizing forward KL for Gaussian-kernel dynamics minimizes a certified upper bound on the true adapted Wasserstein distance:

```math
\mathcal{AW}_2^2(\mu_{\mathrm{true}}, \mu_{\mathrm{model}}) \;\le\; 4\sigma^2\,(1 + 2L^2)^{H-1}\,\mathrm{KL}(\mu_{\mathrm{true}} \,\|\, \mu_{\mathrm{model}})
```

Furthermore, between any two discrete-time Gaussian process laws with Cholesky factors $`L_1, L_2`$, [`closed_form_gaussian_aw2_sq`](../src/fin_jepa/losses/ou_likelihood.py) evaluates the exact Gunasingam & Wong (2024) squared adapted distance directly:

```math
\mathcal{AW}_2^2 \;=\; \|\mu_1 - \mu_2\|_F^2 \;+\; \|L_1\|_F^2 \;+\; \|L_2\|_F^2 \;-\; 2\sum_{t=1}^{H}\big|\langle L_{1,:,t},\; L_{2,:,t}\rangle\big|
```

and [`exact_stress_exceedance_prob`](../src/fin_jepa/losses/ou_likelihood.py) yields the exact noncentral chi-square exceedance probability $`\mathbb{P}(\|z_{t+h}\| > \tau_{\mathrm{stress}} \mid \|z_t\|)`$.

### 4.2 Empirical Adapted-Sinkhorn Baseline (`transition_loss="aw2"`)

For head-to-head ablation contrast **A2** (`ou_gmm` vs. `aw2` vs. marginal `w2` vs. `mse`), we retain [`LatentAdaptedWassersteinLoss`](../src/fin_jepa/losses/adapted_sinkhorn.py) using debiased Sinkhorn divergence (Feydy et al., 2019) via our SRAM-fused Envelope-Theorem Triton kernel [`fused_entropic_ot_dual`](../src/fin_jepa/kernels/triton_ops.py) ($`\partial \mathrm{OT}_\varepsilon / \partial C = P^*`$).

<details>
<summary><strong>Formal 2-Step Backward-DP Adapted-Sinkhorn Recursion (Eckstein &amp; Pammer, 2024)</strong></summary>

For exact discrete transition trees (implemented in [`adapted_sinkhorn_tree_distance`](../src/fin_jepa/losses/adapted_sinkhorn.py) and tested on Backhoff-Veraguas et al.'s filtration-leakage counterexample in [`tests/test_losses_jepa.py`](../tests/test_losses_jepa.py)):

```math
V_T \;\equiv\; 0, \qquad V_{t-1}(i, j) \;=\; \mathrm{OT}_\varepsilon\!\Big(\hat{\mu}_t(\cdot \mid i),\; \nu_t(\cdot \mid j);\; C_t + V_t\Big)
```

where $`C_t(u, v) = \|u - v\|_2^2`$ and $`V_0`$ gives the exact squared bicausal distance $`\mathcal{AW}_{2,\varepsilon}^2`$.

</details>

---

## 5. Decoding Arbitrage-Free Volatility Surfaces (`Hard SSVI`)

**The problem:** A smooth surface $`w(k, \tau)`$ is free of static arbitrage if and only if two PDE inequalities hold everywhere:
1. **No Calendar Arbitrage:** Longer-dated options cannot have less total variance: $`\partial_\tau w(k, \tau) \ge 0`$.
2. **No Butterfly Arbitrage (Durrleman's Condition):** Implied risk-neutral probabilities cannot be negative:

```math
g(k, \tau) \;=\; \left(1 - \frac{k\,w_k}{2w}\right)^2 - \frac{w_k^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w_{kk}}{2} \;\ge\; 0
```

When both hold, Dupire local variance $`\sigma_{\mathrm{loc}}^2 = \partial_\tau w / g`$ is strictly nonnegative everywhere.

**Why we use a hard projection instead of a soft penalty:** A soft penalty term only reduces arbitrage on average—during out-of-sample stress shocks, unconstrained neural networks still produce negative densities and broken Greeks.

Instead, [`HardSSVISurfaceHead`](../src/fin_jepa/surface/no_arbitrage.py) maps any latent vector $`z`$ directly into **Gatheral & Jacquier's (2014) SSVI surface**:

```math
w(k, \tau) \;=\; \frac{\theta(\tau)}{2}\left(1 + \rho\,\varphi(\theta(\tau))\,k + \sqrt{\big(\varphi(\theta(\tau))\,k + \rho\big)^2 + (1 - \rho^2)}\right)
```

with power-law skew function:

```math
\varphi(\theta) \;=\; \frac{\eta}{\theta^{\gamma}\,(1 + \theta)^{1 - \gamma}}
```

### Enforced Parameter Constraints (0.00% Arbitrage by Construction)

| Parameter | Economic Meaning | Hard Architectural Constraint | Admissible Range |
|---|---|---|---|
| $`\theta(\tau_j)`$ | ATM total variance curve | Cumulative `softplus` increments + $`10^{-4}`$ | Strictly positive & increasing in $`\tau`$ |
| $`\rho`$ | Spot–vol correlation (skew) | $`0.95\,\tanh(u_\rho)`$ | $`(-0.95,\; +0.95)`$ |
| $`\gamma`$ | Term-structure skew decay | $`0.02 + 0.48\,\sigma(u_\gamma)`$ | $`(0.02,\; 0.50)`$ |
| $`\eta`$ | Volatility-of-volatility | $`\frac{1.96}{1 + |\rho|}\,\sigma(u_\eta)`$ | $`(0,\; \frac{1.96}{1 + |\rho|}]`$ |

**Numerical & real-quote safeguards:** `HardSSVISurfaceHead` and its log-variance Huber loss always run in **FP32** (even under BF16 autocast) so 7-bit mantissa rounding never causes Durrleman violations. On sparse real-market grids, the loss is masked strictly to observed cells ($`w_{\mathrm{raw}} > 10^{-6}`$).

<details>
<summary><strong>Proof Sketch: Why These Four Bounds Guarantee 0.00% Static Arbitrage (Gatheral &amp; Jacquier, Theorems 4.1 &amp; 4.2)</strong></summary>

1. **Calendar Monotonicity (Theorem 4.1):** Holds whenever $`\partial_\tau \theta(\tau) \ge 0`$ and $`0 \le \partial_\theta(\theta \varphi(\theta)) \le \frac{1}{\rho^2}(1 + \sqrt{1 - \rho^2})\varphi(\theta)`$. Writing:

```math
\theta\,\varphi(\theta) \;=\; \eta\left(\frac{\theta}{1 + \theta}\right)^{1 - \gamma}
```

shows $`\theta\varphi(\theta)`$ is strictly increasing in $`\theta > 0`$ for all $`\gamma \in (0, 1/2]`$, and its derivative is strictly bounded above by $`\varphi(\theta)`$, satisfying Theorem 4.1 everywhere.

2. **Butterfly Convexity (Theorem 4.2):** Sufficient conditions are $`\theta\varphi(\theta)(1 + |\rho|) < 4`$ and $`\theta\varphi(\theta)^2(1 + |\rho|) \le 4`$. Because $`\frac{\theta}{1+\theta} < 1`$ and $`\gamma \in (0, 1/2]`$:

```math
\theta\,\varphi(\theta) \;<\; \eta \;\le\; \frac{1.96}{1 + |\rho|} \;<\; \frac{4}{1 + |\rho|}
```

and similarly:

```math
\theta\,\varphi(\theta)^2 \;=\; \eta^2\,\frac{\theta^{1 - 2\gamma}}{(1 + \theta)^{2 - 2\gamma}} \;\le\; \eta^2 \;\le\; \frac{1.96^2}{(1 + |\rho|)^2} \;<\; \frac{4}{1 + |\rho|}
```

Therefore both calendar monotonicity and Durrleman convexity hold analytically for every $`\theta > 0`$ and every $`k \in \mathbb{R}`$.

</details>

### 5.1 Per-Tenor Extended SSVI & Causal ATM Anchor (v2)

Global 3-parameter SSVI forces a single spot–vol correlation $`\rho`$ across all 12 maturities, limiting accuracy when short-dated (`1d–7d`) and long-dated (`90d–180d`) smiles decouple. In v2, [`HardESSVISurfaceHead`](../src/fin_jepa/surface/no_arbitrage.py) implements the **Extended SSVI (eSSVI)** per-tenor parameterization of Hendriks & Martini (2019) and Corbetta, Cohort, Laachir, & Martini (2019), assigning each tenor $`j \in \{1,\dots,12\}`$ its own $`(\theta_j, \rho_j, \psi_j)`$ via strictly nested box-cone variables:

```math
u_j = \psi_j(1 + \rho_j) \ge 0, \qquad v_j = \psi_j(1 - \rho_j) \ge 0, \qquad \theta_j \ge \theta_{j-1}
```

Constraining increments $`\Delta u_j \ge 0`$, $`\Delta v_j \ge 0`$ along maturity $`\tau_j`$ with $`\max(u_j, v_j) \le \min(4,\, 4\theta_j / \psi_j)`$ (and an explicit masked strictly-causal ATM anchor [`extract_causal_anchor_theta`](../src/fin_jepa/surface/no_arbitrage.py) computed solely from visible context cells) unlocks per-tenor skew flexibility while preserving **0.00%** calendar and Durrleman butterfly arbitrage across all 12 tenors.

---

## 6. Joint Objective & Post-Hoc Sparse Interpretability

### 6.1 End-to-End World-Model Loss

All components train jointly with an exponential-moving-average target encoder ($`\tau_{\mathrm{EMA}} = 0.996`$, stop-gradient):

```math
\mathcal{L}_{\mathrm{total}} \;=\; 1.0\,\mathcal{L}_{\mathrm{trans}} \;+\; \lambda_{\mathrm{reg}}\,\mathcal{L}_{\mathrm{PolarReg}} \;+\; 0.25\,\mathcal{L}_{\mathrm{eSSVI}}^{\mathrm{obs}} \;+\; 0.25\,\mathcal{L}_{\mathrm{liq}} \;+\; 0.01\,\mathcal{L}_{\mathrm{MoE}}
```

where $`\lambda_{\mathrm{reg}} = 0.05`$ in v2 (`0.50` in legacy v1) and $`\mathcal{L}_{\mathrm{liq}}`$ supervises future realized-vol and spread log-ratios $`\big(\ln(\mathrm{RV}_{t+h}/\mathrm{RV}_t),\;\ln(\mathrm{spread}_{t+h}/\mathrm{spread}_t)\big)`$ conditioned on strictly causal 7-day multi-scale HAR features (Corsi, 2009).

### 6.2 Post-Hoc 16x JumpReLU Temporal Sparse Transcoder

**Intuition:** Forcing heavy sparsity directly *inside* a JEPA bottleneck (as in intrinsic `RDMReg`) distorts smooth latent dynamics and reduces forecast accuracy. Instead, we decouple the two goals:
1. Train `NAVL-AW-JEPA` with continuous `PolarReg` latents for maximum predictive accuracy.
2. **Freeze** the world model and train an overcomplete ($`16 \times d_{\mathrm{lat}}`$) **JumpReLU Temporal Transcoder** ([`transcoder.py`](../src/fin_jepa/models/transcoder.py)) with unit-norm decoder columns to map $`z_t \mapsto \hat{z}_{t+h}`$ through only a handful of active features:

```math
f(z_t) \;=\; \mathrm{JumpReLU}_{\boldsymbol{\theta}}(W_{\mathrm{enc}} z_t + b_{\mathrm{enc}}), \qquad \hat{z}_{t+h}^{\mathrm{trans}} \;=\; \widehat{W}_{\mathrm{dec}}\,f(z_t) + b_{\mathrm{dec}}
```

```math
\mathcal{L}_{\mathrm{trans}} \;=\; \|\hat{z}_{t+h}^{\mathrm{pred}} - \hat{z}_{t+h}^{\mathrm{trans}}\|_2^2 \;+\; \lambda_{\mathrm{emp}}\|z_{t+h} - \hat{z}_{t+h}^{\mathrm{trans}}\|_2^2 \;+\; \lambda_0\,\|f(z_t)\|_0
```

Using rectangular-kernel Straight-Through Estimators (STEs) for the $`L_0`$ step function, each active dictionary neuron isolates a human-readable causal transition circuit (e.g., *short-gamma + sell OFI → ATM vol kink + spread widening*) with **zero penalty** to world-model performance.

---

## 7. Real-World Economic Evaluation & Statistical Testing

Lower latent loss only matters if it improves real risk management. [`evaluate_delta_vega_hedging`](../src/fin_jepa/eval/hedging.py) marks option values strictly to **realized market implied volatility**, computes hedge ratios $`\Delta_t(\hat{\sigma}_t)`$ causally from the model's forecasted surface before observing $`t+1`$, and charges realistic half-spread rebalancing costs:

```math
\mathrm{PnL}_{\mathrm{net}} \;=\; \sum_{t=0}^{T-2}\Big(-\Delta C_{t+1}^{\mathrm{mkt}} + \Delta_t(\hat{\sigma}_t)\,\Delta S_{t+1}\Big) \;-\; \mathrm{SpreadCost}(\Delta_{0:T-2})
```

Across purged out-of-sample folds, we report **hedged PnL RMSE**, **95% Conditional Value-at-Risk (`CVaR-95`)**, and **mean spread cost**, tested for significance with our C++20 **10,000-replicate fold-stratified moving-block bootstrap** and **Holm–Bonferroni** multiple-testing correction.

---

## Appendix: Quick Symbol Lookup & References

<details>
<summary><strong>Complete Symbol Reference Table</strong></summary>

| Symbol | Meaning | Code Reference |
|---|---|---|
| $`k = \ln(K / F_\tau)`$ | Log-moneyness (`16` bins in $`[-0.35, +0.25]`$) | [`SurfaceGrid`](../src/fin_jepa/surface/no_arbitrage.py) |
| $`\tau`$ | Maturity in years (`12` tenors, 1d to 180d) | [`SurfaceGrid`](../src/fin_jepa/surface/no_arbitrage.py) |
| $`w(k, \tau, t)`$ | Total implied variance $`\sigma_{\mathrm{IV}}^2\,\tau`$ | [`no_arbitrage.py`](../src/fin_jepa/surface/no_arbitrage.py) |
| $`\mathrm{GEX}_t`$ | Signed dollar Dealer Gamma Exposure per 1% spot move | [`compute_dealer_gex`](../src/fin_jepa/surface/no_arbitrage.py) |
| $`\lambda_t,\; W_t`$ | Kyle illiquidity & Kyle–Obizhaeva trading activity $`\sigma_t P_t V_t`$ | [`crypto_etl.py`](../src/fin_jepa/data/crypto_etl.py) |
| $`A_{ab}`$ | Depth-2 antisymmetric Lévy area (lead–lag flow) | [`WaveletScatteringLogSig`](../src/fin_jepa/models/encoders.py) |
| $`z_t = \rho_t \hat{u}_t`$ | 64-D multimodal latent state in polar coordinates | [`PolarRegLoss`](../src/fin_jepa/losses/polar_reg.py) |
| $`\alpha_k, w_k, \kappa_{\min}`$ | Laplace-lift decay poles, weights & critical slowing rate | [`predictor.py`](../src/fin_jepa/models/predictor.py) |
| $`\mathcal{AW}_{2,\varepsilon}, S_\varepsilon`$ | Bicausal Adapted-Wasserstein & debiased Sinkhorn divergence | [`adapted_sinkhorn.py`](../src/fin_jepa/losses/adapted_sinkhorn.py) |
| $`g(k, \tau)`$ | Durrleman butterfly convexity factor ($`\ge 0`$) | [`durrleman_butterfly_function`](../src/fin_jepa/surface/no_arbitrage.py) |

</details>

### References

1. **Corsi, F. (2009).** A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
2. **Gatheral, J., & Jacquier, A. (2014).** Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59–71.
3. **Kyle, A. S., & Obizhaeva, A. A. (2016).** Market microstructure invariance: Empirical hypotheses. *Econometrica*, 84(4), 1345–1404.
4. **Backhoff-Veraguas, J., Beiglböck, M., Lin, Y., & Zalashko, A. (2016).** Causal transport in discrete time and applications. *arXiv:1606.04062*.
5. **Hendriks, S., & Martini, C. (2019).** The extended SSVI volatility surface. *SSRN 2971502*.
6. **Corbetta, J., Cohort, P., Laachir, I., & Martini, C. (2019).** Robust calibration and arbitrage-free interpolation of SSVI slices. *arXiv:1804.04924*.
7. **Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A., & Peyré, G. (2019).** Interpolating between optimal transport and MMD using Sinkhorn divergences. *AISTATS 2019*.
8. **Backhoff-Veraguas, J., Bartl, D., Beiglböck, M., & Eder, M. (2020).** Adapted Wasserstein distances and stability in mathematical finance. *Finance and Stochastics*, 24, 601–632.
9. **Gunasingam, M., & Wong, T.-K. L. (2024).** Adapted optimal transport between Gaussian processes in discrete time. *arXiv:2404.06625*.
10. **Eckstein, S., & Pammer, G. (2024).** Computational methods for adapted optimal transport. *Annals of Applied Probability*.
11. **Balestriero, R., & LeCun, Y. (2025).** LeJEPA: Provable and scalable self-supervised learning without the heuristics. *arXiv:2511.08544*.
12. **Feng, Y., Liao, B., Ng, S. K., & Liang, Y. (2026).** Does Joint-Embedding Predictive Architecture pretraining help time series forecasting? *arXiv:2609.31680*.
13. **Merchant, et al. (2026).** Towards financial world modeling (`Market-1T`). *arXiv:2610.09048*.
14. **Das, R., & Chaudhari, P. (2026).** LeJEPA features are not isotropic, and should not be. *arXiv:2611.31216*.
