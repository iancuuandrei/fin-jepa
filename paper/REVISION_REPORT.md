# Fin-JEPA Pre-Publication Revision Report

**Manuscript:** *When Anti-Collapse Regularization Backfires: Path Dependence, Learned Covariance, and Scale Calibration in Probabilistic JEPA*  
**Revision Date:** 17 December 2026  
**Hard Constraint Compliance:** Zero models retrained; zero new training runs launched; zero fabricated numbers, statistical tests, or citations. All mathematical and numerical verifications were executed directly against existing codebase modules (`src/fin_jepa/`) and archived JSON artifacts (`results/`).

---

## 1. Executive Summary of Substantive Corrections (Review Points 1–14)

Every substantive defect identified across the 14 technical, statistical, methodological, bibliographic, and editorial audit items—plus major additional factual discrepancies uncovered by directly auditing the repository code and archived logs—has been corrected consistently across `paper/main.tex`, `paper/references.bib`, `paper/generate_figures.py`, all 5 vector figures (`paper/figures/fig1..5.pdf`, `results/figures/fig1..5.png`), `paper/main.pdf`, `paper/arxiv_source.tar.gz`, and `README.md`.

### Major Codebase-Audit Catch (Beyond the Initial Review Brief)
- **U.S. Equities batch size was `B = 512`, NOT `B = 256`:** Direct inspection of `experiments/equity_liquidity.py` (line 439, `bs = 512`), `notebooks/04_equity_liquidity_from_archive.ipynb` (line 75), and the Colab run log confirmed that all 9 U.S. equities (`SPY+QQQ`) models were trained at **`B = 512`** (`9,656` train / `1,824` val / `1,306` test origins, `micro_only`, 6 non-gamma channels, `surface_recon_weight = 0`, `1,000` steps, validation-MSE `best.pt`). All claims of a `4×` batch-size reduction (`B = 256`) and extrapolated `γ₀ = 4.0` were removed and replaced with the exact `B = 512` (`2×` smaller batch size) and full disclosure of simultaneous cross-market confounds (`Abstract`, `Section 5`, `Table 4`, `Section 6.4`, `Figure 4c`, `Section 7`, `Appendix C`, `README.md`).
- **Exact architecture & protocol corrections from `configs/navl_aw_jepa_8m.yaml` and `src/fin_jepa/models/navl_aw_jepa.py`:**
  - Context length corrected from `16` bars to **`8` bars** (`40` minutes), so each contiguous sample window spans `8 + 60 = 68` bars (`5.67` hours), well inside the `96`-bar (`8`-hour) chronological purge.
  - Options surface grid corrected to **`16` log-moneyness `k ∈ [-0.35, 0.25]` × `12` tenors `τ ∈ {1, 2, 4, 7, 14, 21, 30, 45, 60, 90, 120, 180}` days** (`4` channels, `55%` random masking).
  - Microstructure input corrected to **`32` sub-steps × `8` strictly causally EMA-normalized channels** (not `16×6`).
  - Training protocol corrected from "pretraining" to **joint end-to-end multi-task optimization** (`1.0 L_trans + λ_t L_reg + 0.25 L_surf + 0.25 L_liq + 0.01 L_bal`).
  - Frozen-$z_t$ probe corrected to **closed-form FP64 Ridge regression only** (no logistic regression head; no val/test hyperparameter search; fixed $\alpha = 10^{-2}\max(\mathrm{mean}(X_{\mathrm{tr},c}^2), 10^{-6}) N_{\mathrm{tr}}$ on up to `4,096` strided train origins).

---

## 2. Itemized Corrections and Justifications

### Item 1 — Proposition 2: Exact `PolarReg` Radial Derivative & Linear Restoring Lower Bound
- **Previous error:** Claimed $\frac{\partial \mathcal{L}_{\mathrm{Polar}}}{\partial r_i} = \frac{2\eta_r}{Bd}(r_i - r_i^*)$, omitting the angular cosine factor $c_i = \langle u_i, \hat{u}_i \rangle$.
- **Correction (`Section 3.3, Proposition 2, Eqs. (9)–(11)`):**
  - Derived exact $c_i = (1 + \eta_a^2 \alpha^2 \|g_i\|_2^2)^{-1/2} \in (0, 1]$ (using $g_i \perp u_i$) and exact radial derivative under stop-gradient:
    $$\frac{\partial \mathcal{L}_{\mathrm{Polar}}}{\partial r_i} = \frac{2}{Bd}\big[r_i - \hat{r}_i c_i\big] = \frac{2}{Bd}\big[(1 + (\eta_r - 1)c_i)r_i - \eta_r c_i r_i^*\big].$$
  - Established universal bounds $\frac{2}{Bd}(r_i - \eta_r r_i^*) \le \frac{\partial \mathcal{L}_{\mathrm{Polar}}}{\partial r_i} \le \frac{2\eta_r}{Bd} r_i$ for every $\eta_r \ge 1, \eta_a \ge 0$.
  - Explicitly analyzed negative extrapolated radius $\hat{r}_i < 0$ for $\eta_r > 1$ whenever $r_i > \frac{\eta_r}{\eta_r - 1} r_i^*$ (for $\eta_r = 3$, whenever $r_i > \frac{3}{2} r_i^*$), proving that reflection to the opposite hemisphere gives $-\hat{r}_i c_i = |\hat{r}_i| c_i > 0$ and strengthens inward pull strictly above $\frac{2}{Bd} r_i$.
  - Derived the large mean-shift limit $\langle \hat{\mu}, \nabla_\mu \mathcal{L}_{\mathrm{Polar}}\rangle \ge \frac{2}{d}(\|\mu\|_2 - \eta_r \bar{r}^* - O(\eta_r M))$ with explicit justification of the tangential cross-term bound $|\langle \hat{\mu} - u_i, \nabla_{z_i}\mathcal{L}_{\mathrm{Polar}}\rangle| = O(\eta_r M / (Bd))$.
  - Added an explicit **Optimizer caveat** distinguishing raw pre-AdamW embedding gradients from second-moment-normalized AdamW parameter steps.

### Item 2 — Theorem 1: Four-Regime `SIGReg` Analysis (Continuous vs. Implemented 17-Knot Quadrature)
- **Previous error:** Transferred the continuous infinite-domain derivative $\sqrt{\pi} s e^{-s^2/4}$ directly to the implemented 17-knot trapezoidal quadrature on $[-5, 5]$ (`Delta_t = 0.625`) and claimed it proved the Seed-47 runaway mechanism.
- **Correction (`Section 3.3, Theorem 1, Eqs. (12)–(15)`, `Figure 4a–b`, `Section 6.4`):**
  - Strictly separated all four mathematical regimes:
    1. **Ideal continuous infinite domain ($t \in \mathbb{R}$):** $F_\infty(s) = \sqrt{\pi} s e^{-s^2/4} \to 0$.
    2. **Truncated continuous domain ($t \in [-t_{\max}, t_{\max}]$):** $F_{[-t_{\max}, t_{\max}]}(s) = -\frac{4 t_{\max} e^{-t_{\max}^2}\cos(t_{\max} s)}{s} + O(s^{-2})$ via integration by parts ($e^{-25} \approx 1.39 \times 10^{-11}$ at $t_{\max} = 5$).
    3. **Implemented 17-knot uniform trapezoidal quadrature ($\Delta t = 0.625$):** Derived exact discrete gradient Eq. (13), proving:
       - **(a) Periodicity and sign-reversing aliasing on any fixed slice:** Strictly periodic with period $T_s = 2\pi/\Delta t = 16\pi/5 \approx 10.0531$, vanishing at $5.0265n$, and **reversing sign (repulsive)** on $(5.027, 10.053)$, $(15.080, 20.106)$, etc.
       - **(b) Uniform global bound:** $\frac{1}{B}\|\nabla_\mu \mathcal{L}_{\mathrm{SIG}}^{\mathrm{quad}}\|_2 \le C_{\mathrm{quad}} := 2\sum_{k=0}^{16} a_k |t_k| e^{-t_k^2} \approx 1.8642$ for all $\tilde{Z}, \mu, \{v_s\}$.
    4. **Isotropic random-slice spherical expectation in $\mathbb{R}^d$:** Derived exact closed-form Bessel identity Eq. (15) scaling as $O(R^{-(d-1)/2})$ ($O(R^{-31.5})$ in $d = 64$: peak $+0.122$ near $R = 8.1$, $+2.4 \times 10^{-3}$ at $R = 40$ below exact 256-slice $\pm 6.7 \times 10^{-3}$ SE, $< 2.1 \times 10^{-7}$ for $R \ge 60$).
  - Reframed Seed-47 runaway (`||z|| = 1,011.14`, 1 of 3 seeds) strictly as **empirical evidence consistent with** the boundedness and high-dimensional phase cancellation of implemented 17-knot `SIGReg`, not a proof of the trigger mechanism.
  - Rebuilt `Figure 4a–b` directly from exact analytical/quadrature computations (zero training) comparing $F_\infty(s)$ vs. $F_{\mathrm{quad}}(s)$ and exact $d=64$ Bessel expectation + 256-slice $\pm 1\,\mathrm{SE}$ band vs. `PolarReg` linear lower bounds with explicit $B$-independent normalizations.

### Item 3 — Proposition 1: Subspace Invariance Assumptions & Parameter-Space Caveat
- **Previous error:** Omitted regularity/stabilization assumptions (`eps_norm = 1e-6`, `eps_gn = 1e-12`, sorting ties, degenerate denominator $\sum c_{ij}^2 = 0$), overstated linear scaling of orthogonal gradients near a collapsed cone without local Lipschitz conditions, and implied late regularization mathematically cannot reopen collapsed dimensions.
- **Correction (`Section 3.3, Proposition 1`):**
  - Explicitly stated $\|z_i\|_2 > \epsilon_{\mathrm{norm}} = 10^{-6}$, proved $\|u_i + \eta_a \alpha g_i\|_2 \ge 1 > \epsilon_{\mathrm{norm}}$ (so norm clamping never triggers), explicitly handled $\sum_{i<j} c_{ij}^2 = 0 \implies \alpha = 0 \implies \hat{u}_i = u_i \in V$, and extended exact embedding-space invariance to `polar_naive` (away from sorting ties or for any subgradient tie-breaking selection).
  - Formulated Part 3 (**Conditional local scaling**) under explicit non-degeneracy hypotheses (strictly distinct norms, strictly distinct pairwise cosines, $\sum_{i<j} c_{ij}^2 > \epsilon_{\mathrm{gn}}$), proving local Lipschitzness and $\|P_{V^\perp}\nabla_Z\mathcal{L}_{\mathrm{Polar}}(Z(\epsilon))\|_F = O(\epsilon)$.
  - Added a dedicated **Parameter-space caveat** showing via the NTK operator $\Delta Z \approx -\eta J_\theta J_\theta^\top \nabla_Z \mathcal{L}$ (and a zero-training 2-layer MLP verification giving $\|P_{V^\perp} Z_1\| = 0.062$ from $\|P_{V^\perp} Z_0\| < 10^{-5}$ in 1 SGD step) that embedding-space invariance does *not* forbid parameter-space reopening of collapsed dimensions.

### Item 4 — Proposition 3 & Section 6.4: Batch-Size Scaling vs. Cross-Market Evidence
- **Previous error:** Treated `SIGReg`'s explicit factor $B$ as proving linear $\gamma_0 \propto B$ across markets, misstated equities batch size as `B = 256`, and presented an extrapolated $\gamma_0 \approx 4.0$ as if measured.
- **Correction (`Section 3.3, Proposition 3`, `Section 6.4`, `Table 4`, `Figure 4c`):**
  - Derived exact fixed-distribution batch-size scaling: $\gamma_0(\lambda; B) = \Theta_p(B)$ under non-null population discrepancy ($|\phi_s(t_k) - \phi^*(t_k)| = \Omega(1)$) versus $O_p(\sqrt{B})$ under the isotropic Gaussian null (where CLT residual $O_p(B^{-1/2})$ cancels one factor of $\sqrt{B}$), while `PolarReg` is $O_p(1)$.
  - Replaced *"Cross-Market Batch-Size Law"* with *"Batch-Size Sensitivity and Cross-Market Evidence"*.
  - Corrected equities batch size to **`B = 512`**, removed all extrapolated equities $\gamma_0$ values, explicitly stated that neither $\gamma_0$ nor a frozen-$z_t$ probe was computed in `experiments/equity_liquidity.py`, and enumerated all simultaneous cross-market confounds (asset class, modality, dataset size, step budget, checkpoint rule, surface loss weight).

### Item 5 — Reframing "Three-Regime Law" & $\gamma_0$ Non-Sufficiency
- **Correction (`Abstract`, `Section 1`, `Figure 1`, `Section 6.1`, `Section 7`, `README.md`):**
  - Replaced all occurrences of *"three-regime law"*, *"exact scale-calibration law"*, and *"both asset classes obey the exact same law"* with *"observed regularization regimes"*, *"empirical regime structure"*, and *"non-monotonic scale sensitivity"*.
  - Added an explicit paragraph in `Section 6.1` (*"Why $\gamma_0$ alone is not a sufficient statistic across regularizer families"*) contrasting `polar_naive` ($\gamma_0 \approx 10.04$, strong frozen probe $+0.321$) with `SIGReg` ($\gamma_0 \approx 15.97$, weak frozen probe $+0.105$), grounded in target geometry AND direct trajectory-log evidence (`results/crypto_v3_trajectories.json`) showing `polar_naive`'s realized $\gamma_t$ self-attenuating from `8.67–11.22` (step 0) to `1.02–1.41` (step 24), `0.54–0.58` (step 100), and `0.065–0.090` (step 3,749).

### Item 6 — Strengthening & Precisely Scoping Finite-Time Path Dependence
- **Correction (`Abstract`, `Section 1`, `Section 4`, `Section 6.2`, `Figure 2`, `Appendix B`):**
  - Standardized terminology to **"finite-time path dependence under matched nominal and learning-rate-weighted exposure"** (removing claims of asymptotic irreversibility, bistability, or hysteresis).
  - Explicitly clarified that matching initial weights, initial optimizer/EMA state, minibatch stream, $\sum_t \lambda_t$, and $\sum_t \eta_t \lambda_t$ does **not** keep realized gradients, gradient directions, AdamW second-moment trajectories, EMA states, or cumulative representation-space pressures identical once the schedules diverge at step 0.
  - Updated `Figure 2` annotations and prose to exact 3-seed ranges from `results/crypto_v3_trajectories.json` (`min λ_min = 0.0018–0.0076` across steps `75–300` on `Low→High` vs. `≥ 0.105–0.123` on `High→Low`; late dip min val rank `2.15–2.19` vs. `≥ 21.07`), while retaining all exact held-out headline results (`48.3 vs. 18.1` rank, `+0.281 vs. +0.139` frozen Spread $R^2$, `+0.267 vs. +0.182` frozen RV $R^2$).

### Item 7 — Scoping Learned-Covariance Intervention Causality
- **Correction (`Section 4`, `Table 1`, `Section 6.3`, `Figure 3`, `Section 7`):**
  - Explicitly stated that freezing $\Sigma_{i,e} \equiv \bar{\Sigma}$ (`ou_fixed_cov`) simultaneously removes covariance adaptation, state dependence, covariance-side pole gradients, and expert-specific covariance variation—and changes the calibrated nominal $\lambda$ at $\gamma_0 = 0.05$ (`0.01838` vs. `0.00118`, a `15.6×` step-0 transition gradient ratio).
  - Removed claims that $\lambda_{\min}(\Sigma_{\mathrm{OU}})$ contraction is proven to be the unique causal mediator; retained temporal precedence + intervention evidence as a strong mechanistic hypothesis with finer sub-term mediation explicitly left for future ablations.
  - Filled in all previously missing `moderate` (`γ₀ = 0.30`) Identity, Fixed-OU, and `Learned − Fixed` cells in `Table 1` directly from `results/synthetic_stability/objective_controls_cpu/{runs.json,paired.csv,summary.csv}`, accurately noted `4/5` negative series for 1-expert `PolarReg 3/2` vs. `NoReg` (while `Learned − Fixed` is negative on `5/5` series across both variants and expert counts), and reported exact step-300 `posterior_logdet_h` differences (`+0.069 ± 0.037` for `PolarReg 1/1`, `+0.090 ± 0.105` for `3/2`).

### Item 8 — Refining High-Rank "Noise-Washing" & Skip-Connection Claims
- **Correction (`Abstract`, `Section 6.1`, `Figure 1`, `Section 7`):**
  - Replaced *"pure washed-out isotropic noise"* / *"obliterating"* with **"high effective rank accompanied by reduced linear accessibility of the evaluated predictive targets"** (explicitly defining *"noise-washing"* strictly as an operational label and acknowledging that linear Ridge probes do not exclude nonlinearly encoded or non-liquidity information).
  - Scoped the `−0.12` to `−0.14` gap between full-head Spread $R^2$ and frozen-probe Spread $R^2$ as *consistent with* compensation by the causal HAR skip connection, explicitly noting that isolating the skip connection's unique causal share requires a matched no-HAR-skip architectural ablation.

### Item 9 — Statistical Reporting, Bootstrap Protocol, & Confirmatory Terminology
- **Correction (`Section 5`, `Section 6`, `Table 5`, `Section 7`, `Appendix C`):**
  - **Three-seed comparisons:** Explicitly framed 3-seed non-overlapping comparisons as *descriptive evidence of consistent separation* (reporting individual seed values in `Appendix B, Table 7` and `mean ± sample SD`), removing *"statistically proven"* and *"zero-overlap causal wins"*.
  - **Bootstrap documentation (`Appendix C`):** Documented exact implementation in `native/fin_jepa_native.cpp`: $N = 4{,}096$ chronologically ordered paired per-window loss differences pooled across BTC and ETH interleaved by UTC timestamp (spacing $31{,}480 / 4{,}096 \approx 7.69$ pooled asset-windows $\approx 3.84$ five-minute bars), partitioned into `4` contiguous folds of `1,024` windows; $R = 10{,}000$ replicates resampling overlapping contiguous blocks of length $b = 15$ sampled windows ($\approx 57.6$ bars $\approx 4.8$ hours, closely matching the `60`-bar / `5`-hour max forecast horizon) via `splitmix64`; two-sided null p-values $p_{\mathrm{raw}} = (1 + \#\{|\bar{d}^*_{\mathrm{centered}}| \ge |\bar{d}_{\mathrm{obs}}|\})/(R+1)$; separate Holm–Bonferroni correction within each of `7` metric families (`48` comparators each $\implies \min \pH = 48/10{,}001 \approx 0.0048$).
  - **Seed-29 attribution:** Explicitly attributed all bootstrap p-values to the single pre-specified primary checkpoint `High→Low Seed 29` (`9.970%` IV RMSE), verified via git history (`commit 4dbfcc4`, Dec 16 23:13 in `configs/v3_stability_crypto_multiseed_8m.yaml`) to have been designated prior to running the multi-seed replication and prior to test evaluation, without falsely attributing Seed-29 p-values to 3-seed means or `polar_naive`.
  - **Confirmatory terminology:** Replaced inflated *"confirmatory"* claims with accurate descriptions of exploratory validation (`--validation-only`, `--eval-split val`), checkpoint locking, SHA-256 artifact-integrity verification (explicitly noting that SHA-256 verifies artifact integrity rather than independently guaranteeing absence of leakage or prior access), and held-out test evaluation.

### Item 10 — Reproducibility Documentation (`Appendix C`)
- Added a dedicated, code-verified `Appendix C` covering exact date ranges, split sizes, purge geometry, window selection (`torch.linspace(0, n_total - 1, steps=4096).round()`, eval RNG seed `202607`), causal EMA normalization half-lives (`144/288` crypto, `78/156` equities), missing-data and post-April-2024 `bookTicker` fallback rules, closed-form FP64 Ridge probe details, AdamW/LR/EMA/BF16/clipping specs, auxiliary loss weights, baseline fitting budgets (`8,192` classical, `16,384` LightGBM 85/15 purged), and zero-training numerical verification metrics.

### Item 11 — Financial Benchmark Interpretation & Arbitrage Rigor (`Section 5`, `Section 6.5`, `Table 5`, `Figure 5`)
- Explicitly distinguished: (1) lowest overall unconstrained IV RMSE (`Sup. Transformer+MLP`, `9.567%`, $\pH = 0.0222$ favoring comparator over `High→Low Seed 29`, at `5.45%` calendar / `17.69%` butterfly grid violations); (2) lowest arbitrage-free single-modality IV RMSE (`Surface-Only JEPA`, `9.945%`, near-zero liquidity RV $R^2 = +0.003$); (3) joint arbitrage-free multimodal surface + liquidity models (`polar_naive` `9.977%`, `High→Low` `9.979%`); (4) small descriptive IV difference vs. `Sup. Same-Backbone` (`-0.050` IV pts, Seed-29 $\pH = 1.0$) vs. large liquidity improvement (`+10.3` to `+10.8` pp RV $R^2$, Seed-29 `liq_sq_err` $\pH = 0.0048$ against all three supervised DL baselines); and (5) transparent boundaries vs. 1D `LightGBM` (`+0.342` RV $R^2$, $\pH = 0.0048$ favoring `LightGBM` on `liq_sq_err`) and single-step hedging (`0.316–0.320` vs. `0.334–0.335`).
- **Removed invalid `Cal + Bfly` sum everywhere** (`Table 5`, `Figure 5a`, `README.md`), noting that calendar (`176` adjacent tenor pairs) and butterfly (`168` interior strike–tenor nodes) rates have different denominators and non-disjoint cells; plotted `max(Cal., Bfly.)` with exact `(Cal/Bfly)` pairs annotated in `Figure 5a`.
- Precisely distinguished the continuous box-cone `eSSVI` sufficiency constraints of Hendriks & Martini (2019) and Corbetta et al. (2019) (building on Gatheral & Jacquier 2014, Thms. 4.1–4.2) on linearly interpolated tenor slices $[\tau_1, \tau_{12}]$ from the discrete finite-difference `static_arbitrage_diagnostics` grid checks (`0.00% / 0.00%` observed violations at tolerance `-10^-6`).

### Item 12 — Internal Numerical Consistency & Notation Audit
Every number in `main.tex` was programmatically cross-checked against raw JSON files and training logs:
- Fixed `7.3×` $\to$ **`7.2×`** (`21.76 / 3.02 = 7.21`) for Fixed-OU rank rescue.
- Fixed `15.5×` $\to$ **`15.6×`** (`0.00698 / 0.000447 = 15.61`) for step-0 `ou_gmm / ou_fixed_cov` transition gradient ratio.
- Fixed `Table 2` `ou_fixed_cov` and `mse` $\gamma_0(\lambda=0.05)$ digits to exact logged `2.1263` and `1.6507`.
- Verified **unsquared** singular-value Shannon effective rank $p_k = \sigma_k / \sum_j \sigma_j$ (Roy & Vetterli, 2007) across all 4 codebase scripts and corrected Eq. (7) accordingly.
- Fixed Eq. (2) individual covariance entry jitter to use Kronecker delta $+\epsilon_{\mathrm{jit}}\delta_{ab}$ (replacing $+\epsilon_{\mathrm{jit}} I_H$).
- Fixed section-level proposition numbering (now cleanly 3 Propositions + 1 Theorem, all cross-referenced accurately).
- Verified `1,265` unique synthetic CPU runs = `485` diagnostic (deduplicated from `535` sub-experiment specs in `study_results.json`) + `240` confirmation + `20` matched-radius + `520` covariance/order control runs.
- Verified `49` crypto models (`44` neural checkpoints + `5` classical/tabular baselines) and explicitly clarified that the `9` equities models are **additional** to the 49-model crypto benchmark.
- Verified exact per-asset 3-seed means: BTC `8.50%` (AUROC `0.879`), ETH `12.78%` (`-5.88` IV pts vs. SSVI `18.66%`).
- Distinguished `γ₀`-calibrated static schedule weights from realized mid-training gradient ratios `γ_t` throughout.

### Item 13 — Editorial Tone & Abstract Length
- Removed all promotional/absolute phrasing (*"resolves that paradox completely"*, *"crushing identical supervised backbones"*, *"exact physical mechanism"*, *"deceptive rank"*, *"zero-overlap causal wins"*, *"obliterates"*, *"proved analytically to explain"*, *"three-regime law"*).
- Tightened Abstract to **241 words** (within the 200–250 target), foregrounding the five prioritized findings.

### Item 14 — Literature & Citation Audit (`paper/references.bib`)
- Removed `3` unused legacy entries (`dunefsky2024transcoders`, `feydy2019interpolating`, `rajamanoharan2024jumprelu`).
- Added `3` verified foundational references (`jing2022dimensional` on SSL dimensional collapse, `achille2019critical` on critical early learning periods, `hafner2019planet` on probabilistic latent RSSMs) and cited previously unused `ke2017lightgbm` and `cont2002dynamics`.
- Verified all `46/46` entries in `references.bib` are cited in `main.tex` (`0` unused, `0` missing), including web verification of all 2025–2026 arXiv/SSRN citations (`balestriero2025lejepa`, `das2026polarreg`, `kuang2026rectified`, `kuang2026lpwm`, `ennadir2025tsjepa`, `feng2026jepa_ts`, `merchant2026market1t`, `wang2026finjepa`).

---

## 3. Additional Analytical & Numerical Analyses Performed Without Retraining (Deliverable 15.6)

All computations below were executed exclusively on existing code modules (`src/fin_jepa/losses/polar_reg.py`) and archived JSON/log artifacts (zero model training):

1. **Proposition 1 PyTorch Autograd & Parameter-Space Verification:**
   - Verified $\|P_{V^\perp}\nabla_Z\mathcal{L}_{\mathrm{Polar}}\| / \|\nabla_Z\mathcal{L}_{\mathrm{Polar}}\| \le 10^{-6}$ (FP32 precision floor) on rank-4 collapsed batches ($B=128, d=64$) for both `PolarReg` and `polar_naive`.
   - Verified conditional local $O(\epsilon)$ orthogonal gradient scaling across $\epsilon \in \{10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}\}$ (constant ratio $\|P_{V^\perp}\nabla_Z\mathcal{L}_{\mathrm{Polar}}(Z(\epsilon))\|_F / \epsilon = 6.839 \times 10^{-2}$).
   - Verified the parameter-space Jacobian caveat on a 2-layer MLP (`64 -> 128 -> 64`) with rank-4 collapsed hidden activations and full-rank final weight matrix $W_{\mathrm{last}}$: a single SGD step produced $\|P_{V^\perp} Z_1\| = 0.062$ from $\|P_{V^\perp} Z_0\| = 1.2 \times 10^{-6}$.
2. **Proposition 2 Exact Radial Derivative Verification:**
   - Verified Eq. (10) (retaining $c_i$) against PyTorch autograd on `PolarRegLoss` across $\|\mu\|_2 \in [1, 1000]$ for both `PolarReg 1/1` and `PolarReg 3/2`, matching within $4.5 \times 10^{-8}$ max absolute error—including batches where 100% of samples exhibit negative $\hat{r}_i$ at $\eta_r = 3$ ($\|\mu\|_2 \ge 20$).
   - Verified the lower/upper bounds Eq. (11) across all tested configurations.
3. **Theorem 1 Four-Regime `SIGReg` Verification & Figure 4a–b Generation:**
   - Verified exact discrete 17-knot gradient Eq. (13) against PyTorch autograd on `SIGRegLoss` within $2 \times 10^{-4}$ (FP32) across fixed and random slices.
   - Computed exact uniform bound $C_{\mathrm{quad}} = 1.8642$, exact period $T_s = 16\pi/5 = 10.0531$, and exact sign-reversed repulsive lobe on $(5.0265, 10.0531)$.
   - Verified closed-form $d = 64$ Bessel spherical expectation Eq. (15) against $50{,}000$-slice Monte Carlo to 4 significant digits (peak $+0.122$ near $R = 8.1$, $+2.4 \times 10^{-3}$ at $R = 40$ vs. exact 256-slice $\pm 6.7 \times 10^{-3}$ SE, $2.0 \times 10^{-7}$ at $R = 60$).
4. **Proposition 3 Fixed-Distribution Batch-Size Gradient Audit:**
   - Evaluated $\|\nabla_Z\mathcal{L}_{\mathrm{SIG}}^{\mathrm{quad}}\|_F / \|\nabla_Z\mathcal{L}_{\mathrm{MSE}}\|_F$ across $B \in \{64, 128, 256, 512, 1024\}$ on fixed distributions: exact linear doubling on non-null collapsed batches (`86.2 -> 171.8 -> 343.5 -> 688.0 -> 1368.6`), $\sqrt{B}$ growth on isotropic Gaussian null (`6.27 -> 8.92 -> 11.06 -> 16.03 -> 20.43`), and $B$-invariance for `PolarReg` (`9.14–9.24`).
5. **Archived Trajectory, Split, & Provenance Audits:**
   - Audited `results/crypto_v3_trajectories.json` to extract exact realized $\gamma_t$ decay for `polar_naive` (`8.67–11.22 -> 1.02–1.41 -> 0.54–0.58 -> 0.065–0.090`), exact 3-seed $\lambda_{\min}(\Sigma_{\mathrm{OU}})$ and late-dip rank bounds (`0.0018–0.0076`, `2.15–2.19`), and exact Seed-13/29/47 equal-exposure sums.
   - Audited `results/synthetic_stability/objective_controls_cpu/{runs.json,paired.csv,summary.csv}` to verify all `moderate` (`γ₀ = 0.30`) cells and step-300 `posterior_logdet_h` differences.
   - Audited git history (`commit 4dbfcc4`) to verify exact pre-specification timing of `primary_name: v3_stab_polar32_high_low_seed29`.

---

## 4. Reproducibility Details Flagged as Unverified / Unarchived (Review Point 10)

In accordance with Review Point 10, the following items could not be verified solely from archived files in the repository without re-running evaluation or accessing external raw shards:

1. **Per-window test prediction arrays:** `results/confirmatory_test/paper_results.json` stores aggregate metrics and bootstrap CIs/p-values but does **not** archive the raw $N = 4{,}096$ per-window loss vectors for each model. Consequently, post-hoc moving-block bootstrap block-length sensitivity checks ($b \in \{15, 30, 60\}$) and multi-seed bootstrap aggregations cannot be executed without re-evaluating the saved checkpoints on the crypto shards.
2. **Exact minute-level crypto split timestamps and per-shard outage windows:** Split boundaries in `Appendix C` (`Jan 1, 2024–Feb 13, 2025`, `Feb 14–May 6, 2025`, `May 7–Jun 30, 2025`) are inferred to within ~1 day from the exact 36 monthly shard calendar range and archived origin counts (`235,910 / 47,030 / 31,480` with `96`-bar purge); exact minute-level cutoffs depend on the exact `valid_bar_mask` gap distribution inside the external Drive memmap shards.
3. **Equities step-0 $\gamma_0$, frozen-$z_t$ probes, and per-seed equities JSONs:** `experiments/equity_liquidity.py` did not measure step-0 $\gamma_0$ or fit a separate frozen-$z_t$ Ridge probe, and `results/equities_liquidity_v1.json` archives only the 3-seed summary statistics (not individual per-seed dicts or `har_ols` reference metrics).
4. **Standalone exploratory validation summary JSON:** The left half of `Table 6` (`Appendix A`, `--eval-split val`, `2,048` windows) was recorded during pre-test validation runs; while its rank column is closely corroborated by final-step `val_repr_rank` in `results/crypto_v3_trajectories.json`, the standalone pre-test validation `paper_results.json` is not archived separately in `results/`.

---

## 5. Independent Adversarial Audit (Post-Revision Verification)

Before final compilation, an independent read-only adversarial referee audited every equation, proof step, causal claim, number, figure, and citation in `paper/main.tex` and `paper/references.bib` directly against `src/fin_jepa/`, `native/`, and `results/`. Every mathematical proof (Propositions 1–3, Theorem 1 core derivations) and causal/statistical boundary passed, while 9 concrete numerical/citation discrepancies and 6 minor polish items were uncovered and fixed prior to finalizing:

1. **Val-to-test leak fixed (`Sec. 6.1`):** Weak `SIGReg` ($\gamma_0 = 0.05$) Seeds 13 and 29 updated from leftover validation values (`2.89`, `4.01`, `η_μ ≤ 0.029`) to exact held-out test values (`2.96`, `4.02`, `η_μ ≤ 0.017`).
2. **Table 1 series count precision:** Clarified that 1-expert `PolarReg 3/2` vs. `NoReg` was negative on `4/5` series (while `Learned − Fixed` was negative on `5/5` series for both variants and expert counts), and explicitly defined `(k/5)` in Table 1's caption.
3. **Seed-13 norm-scaling comparison (`Sec. 6.3`):** Matched Seed-13 `||z_0|| = 8.0` probes (`+0.259 / +0.247`, AUROC `0.854`) against matched Seed-13 `PolarReg 1/1` (`+0.131 / +0.100`, AUROC `0.711`) rather than the 3-seed mean (`+0.158 / +0.140`).
4. **Exact $d = 64$ Bessel peak & SE (`Thm. 1`):** Corrected Eq. (15) peak from `+0.118 near R = 10` to exact `+0.122 near R = 8.1` and exact $S = 256$ SE at $R = 40$ from `±6.6e-3` to `±6.7e-3`.
5. **Citation pinpoint & author spelling (`Sec. 5`, `references.bib`):** Removed nonexistent `[Prop. 4.1]` pinpoint on Corbetta et al. (2019) (citing `Hendriks & Martini 2019; Corbetta et al. 2019; Gatheral & Jacquier 2014, Thms. 4.1–4.2`) and corrected `Hendriks, Sebastien` to `Hendriks, Sebas`.
6. **Table 3 IV RMSE range:** Clarified row means `9.95%–9.99%` and individual seeds `9.92%–10.03%`.
7. **`polar_naive` step-3,749 realized $\gamma_t$ (`Sec. 6.1`):** Corrected from `0.055–0.090` to exact `0.065–0.090`.
8. **`SIGReg` 3-seed calibrated $\lambda$ (`Table 2`, `Table 3`, `Sec. 6.4`):** Updated to actual 3-seed means/ranges (`λ ≈ 0.00015` and `λ ≈ 0.00091`, spanning `0.00079–0.00098`) and noted 1–2% random-slice variance in Table 2.
9. **Exact rounding & minor protocol precision:** Fixed 6 rounding discrepancies (`Table 5` HAR-RV `11.74/13.89` & SSVI `13.82`, `Sec. 6.5` ETH LightGBM `16.68%`, `Sec. 4` `posterior_logdet_h` `+0.069 ± 0.037`, `Sec. 6.4` Seed-47 innovation rank `3.54`, `Fig. 5` LightGBM `(5.3/0.8%)`), added `polar_naive` smoothing/clamping note, completed Table 5 $\star$ caption scope, refined Appendix C causal forward-fill / return-gap wording, documented Table 6 val-JSON provenance, and fixed the synthetic artifact path in companion docs.

---

## 6. Unresolved Issues Genuinely Requiring Additional Experiments (Deliverable 15.5)

The following scientific questions cannot be resolved through analysis of existing artifacts alone and are explicitly documented in `Section 7 (Limitations and Future Work)`:

1. **Controlled within-market batch-size sweep & direct equities $\gamma_0$ measurement:** Running $B \in \{256, 512, 1024\}$ on identical crypto (and equities) shards with direct step-0 $\gamma_0$ logging is required to causally isolate `SIGReg`'s batch-size scaling from market, modality, step-budget, and checkpoint-selection differences.
2. **Fine-grained learned-covariance mediation ablations:** Separating the effect of freezing $\Sigma_{i,e}$ into individual sub-terms (e.g., detaching only $\log\det \Sigma_{i,e}$, using a state-independent learned global $\Sigma$, or detaching covariance-side pole gradients while keeping mean-side pole modulation active) is required to determine which exact component drives weak-`PolarReg` collapse amplification.
3. **Matched no-HAR-skip architectural ablation & nonlinear/surface probes:** Training a matched `NAVL-AW-JEPA` variant without the causal HAR skip connection—and evaluating nonlinear MLP probes alongside frozen surface probes—is needed to (a) isolate the HAR skip's exact causal contribution to the `−0.12` to `−0.14` full-head vs. frozen-probe gap, and (b) distinguish nonlinearly encoded information from irrecoverable information loss in `SIGReg`'s high-rank regime.
4. **Larger GPU seed counts ($N \ge 10$):** Estimating across-seed statistical significance and rare-event rates (such as the Seed-47 `SIGReg γ₀ = 0.30` mean-shift runaway, currently `1/3` seeds) requires larger multi-seed ensembles.
5. **Post-hoc checkpoint re-evaluation for bootstrap sensitivity ($b \in \{15, 30, 60\}$) and multi-seed bootstrap:** Re-running inference on the locked checkpoints to dump per-window loss vectors would allow testing sensitivity to longer block lengths and pooling bootstrap comparisons across all 3 seeds rather than conditioning on Seed 29 alone.
6. **Long-horizon asymptotic training ($> 10{,}000$ steps):** Extending `High→Low` vs. `Low→High` far past $3{,}750$ updates is required to test whether the observed finite-time path dependence eventually converges or persists asymptotically.
7. **Quote-filtered U.S. equity options 2D surface benchmark:** Extending the equities replication beyond `micro_only` to full OPRA 2D options surfaces with quote-level bid–ask arbitrage filtering remains future work.
