# CPU stability replication

The discovery data (seed 2026) are excluded. The frozen run list, environment and source
hashes are in [protocol.json](protocol.json). The original experiment and data remain separate.
Run from the root with the repository's CPU environment.

```powershell
.\.venv\Scripts\python.exe experiments/confirm_stability.py --workers 7
.\.venv\Scripts\python.exe experiments/matched_radius.py
.\.venv\Scripts\python.exe experiments/analyze_stability.py
.\.venv\Scripts\python.exe experiments/plot_stability.py
```

The simulator writes one small JSON file per complete run to `partial/` and can resume
with the same protocol. Use a new output directory for a fresh experiment. The analysis
uses the combined [runs.json](runs.json). The two training seeds are averaged within
each of the five data seeds before comparing conditions. They are not ten independent
datasets. Report paired differences and cross-series variation, not window-level p-values.

The optional plot step needs Matplotlib. The separate `experiments/check_stability.py`
checks two archived seed-13 runs at 300 updates and verifies the last-layer intervention.
Those discovery-data checks are excluded from all contrasts.

## Comparisons fixed before inspecting outcomes

1. **Path dependence.** For each model run both low → high → low and high → low → high.
   The initial endpoint gets 300 updates, then 100 or 300 at each of eight successive
   plateaus. Do not reset the model, EMA, optimizer, RNG or sampler at a turn. At the middle
   λ (PolarReg 0.20, SIGReg 0.005), compare descending minus ascending effective rank on
   the outward and return legs separately. Each comparison matches the total update count
   and minibatch stream. Persistent positive differences on *both* legs at the slower
   speed are stronger evidence for a finite-rate loop than an outward difference alone.
   Track log-det per horizon and use −2 as a descriptive separator between the two
   previously observed covariance regimes. Also check if both endpoints are recovered.
   Two finite speeds cannot establish asymptotic bistability.
2. **Replication.** Retain 4 slow and 60 fast factors, 2,048 training origins, a 96-step
   purge, 512 evaluation origins and the previous 60-step linear probe. R² uses the
   training-target mean as its reference. At 300 updates compare weak λ (0.05, 0.002)
   to unregularized runs under OU and MSE, then compare the prespecified middle
   settings (0.35, 0.005), high endpoints (2.0, 0.05), and fixed calibration against
   NoReg under OU. Use the high-start cycle at update 300 for the high endpoint.
   Calibration targets 0.30 by the ratio of sums of gradient norms with respect to z
   over eight independent training minibatches at initialization. No tuning on evaluation
   data. This tests that single rule, not optimality of the entire proposed interval.
3. **Initialization.** At weak λ, compare scaling the last linear layer (weight and bias)
   by 0.25, 1 or 2.5 at initialization only. Also repeat scaling all parameters by 2.5
   as a positive control for the original intervention. Check both 300 and 600 steps.
   Scaling every layer by 2.5 need not scale the output by 2.5. This control is not
   matched for starting radius. Check initial radii and ranks directly.

Only the synthetic MLP is trained. The four-horizon predictor, OU loss and regularizers
are imported from Fin-JEPA. Ranks use centered singular values, not squared singular
values. Covariance diagnostics refer to the predictor's horizon covariance, not the
64-dimensional embedding covariance. MSE does not fit that covariance by likelihood.

## Exploratory control added after the first scale comparisons

Twenty extra runs in `matched_radius.json` match the mean training radius at step 0
of each all-layer ×2.5 model by scaling only the last layer. The keys reference
the original run indices. Only step-0 train norms determine these multipliers.
This matches a scalar mean, not the distribution, hidden features or optimization
geometry. These results have separate labels in the analysis and are not part of
the original 240-run protocol.
