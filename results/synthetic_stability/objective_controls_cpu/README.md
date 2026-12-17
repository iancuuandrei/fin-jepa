# CPU controls for conditional likelihood and early regularization

The [frozen manifest](protocol.json) records the inputs and code hashes. This is a local
analysis plan, not an external preregistration. The two smoke checks before the full run
exercised the identity four-expert PolarReg 3/2 and fixed single-expert SIGReg weak
conditions on the first seed pair. Those checks did not change the design.

## Comparisons and criteria

The unit of replication is one of five new independent simulated series. Average
the two paired optimizer seeds within each series. Use paired means, across-series
sample SD, direction counts and individual series. Seed pairs and repeated measurements
are not independent observations. Use all series, with no tuning on evaluation targets.

1. **Relative strength.** At 300 updates, calculate the change in centered
   representation rank from the corresponding no-penalty model under each objective.
   The teacher still follows an exponential moving average (EMA) in that control.
   A sign reversal requires a negative change with learned OU covariance and a
   positive change with MSE. Also report the paired difference of these changes.
   Repeat for the original fixed coefficients and for 0.05 and 0.30 initial
   gradient ratios. Check innovation rank and probe R² separately. Compare the
   measured ratios over time. Matching at step zero does not constrain later training.
2. **Equal exposure.** With learned OU and four experts, compare low then high
   against high then low, 300 updates each. Both arms then hold the same central
   coefficient for 1,200 more updates. The low/high/central values are
   0.005/2/0.2 for both polar variants and 0.0001/0.05/0.005 for SIGReg.
   Compare high-first minus low-first at step 600 and at each subsequent
   300-step visit. Primary endpoint is step 1,800. Do not reset the model, EMA,
   AdamW, sampling or projection RNG. The sum of λ and the multiset of λ are
   identical from step 600 onwards. Time-integrated gradient norms can still
   differ. Persistence is evidence for a finite history effect. No claim of
   asymptotic stability or classical hysteresis follows.
3. **Objective decomposition.** At the matched weak ratio compare changes from
   the objective-specific control for mixture-mean MSE, identity-covariance
   Gaussian mixture, fixed temporal Gaussian mixture and learned OU mixture.
   Also compare absolute ranks. Repeat the three likelihood arms with the
   same first expert alone, no routing or balance penalty. One-expert identity
   NLL is half the MSE plus a constant. These are controlled interventions,
   not an additive partition of the loss into causal contributions.

## Implementation

* The rotated 64-dimensional AR(1) data have four slow and 60 fast coordinates.
  Same architecture, data sizes, split, 96-step purge, 128-sample batches,
  optimizer and probe as the previous [CPU study](../confirmation_cpu/README.md).
  Fresh process seeds 6101, 7207, 8311, 9403, 10501 and training seeds 331, 449.
  The probe uses a frozen encoder and predicts the slow coordinates at horizon 60.
  R² is relative to the training mean. It can be negative.
* Both PolarReg variants use a single context view and detached targets.
  Polar11 uses unit steps. Polar32 uses the radial and angular steps 3 and 2
  from [Das and Chaudhari, Sec. 2.4](https://arxiv.org/html/2611.31216).
  This transfers their steps to a different architecture, rather than reproducing
  their multi-view vision task. SIGReg uses the local 256-slice implementation.
* Nominal λ is 0.05 for both polar variants and 0.002 for SIGReg. For matched
  runs set λ to the target ratio times the sum of prediction gradient norms
  divided by the sum of unweighted penalty gradient norms on eight separate
  train batches at initialization. Gradients are with respect to the context z.
  Subsequent estimates are snapshots on the actual training stream before the
  indicated update. They exclude the router balance term. The encoder update
  norm includes the effects of clipping and AdamW.
* All objectives use the same mean architecture. Four-expert runs use top-2
  routing. The three likelihoods score full horizon blocks using the same
  normalization by horizons × dimensions and the same sparse mixture rule.
  The fixed covariance is the router-weighted mean initial OU covariance
  across all training contexts, then frozen and shared. The learned covariance
  depends on state and expert. Poles and mixture weights also affect the means.
  Diagnostic log determinants and quadratic terms use posterior responsibilities
  conditional on the target. No covariance diagnostics are imputed for MSE.
  Effective expert count is exp(entropy of mean responsibility).
* 60 order runs × 1,800 updates and 460 constant runs × 300 total 246,000.
  No GPU, market data, or model selection on the evaluation block.

## Reproduction

From the repository root, use the CPU environment recorded in the manifest.
The runner validates source hashes and resumes from completed JSON files in
`partial/`. For a clean replication use a new output directory via `--out`
and pass the same directory to the analysis via `--root`. The figure script
uses the standard output directory. Matplotlib is required only for figures.

```powershell
.\.venv\Scripts\python.exe -m pytest experiments/test_objective_controls.py -q
.\.venv\Scripts\python.exe experiments/objective_controls.py --workers 14
.\.venv\Scripts\python.exe experiments/analyze_objective_controls.py
.\.venv\Scripts\python.exe experiments/plot_objective_controls.py
```

In `summary.csv` the key is expert count / objective / regularizer / arm / step.
In `paired.csv`, effect is the treatment minus its same-objective null, interaction
is the difference of those effects in the order shown, order is high-first minus
low-first and steps is Polar32 minus Polar11. The `data_*` columns average over
training seeds. Raw observations are in `measurements.csv` and `gradients.csv`.
The latter uses zero-based steps immediately before the optimizer update.
The effective rank uses centered singular values. `dz_rank` uses the last EMA
target minus the online context. `mean_kl` is the implied average divergence of
posterior expert responsibilities from router weights in nats per example.
