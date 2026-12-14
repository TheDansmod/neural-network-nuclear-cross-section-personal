# reports/: what each file is, and how to read it

Every file here is generated from the training runs in `runs/` by a command (below); none is
edited by hand. `tests/integration/test_reports_real.py` regenerates the Phase 5 selection
and gate sections and the Phase 4 k-fold calibration rows, and compares them with these files.
This page explains rows, columns and model names. What the numbers *mean* for the project is
in the README ("Results at a glance") and the report (`docs/report/`, chapters 7, 8 and 10).

For the full definitions, read report chapter 2, sections "Energy windows", "Metrics and
statistics" and "Cross-validation schemes" (about 1.5 pages; the same text in short is
"Conventions used throughout" in `docs/llm-plan.md`). The essentials follow.

## Shared conventions

**Held-out only.** Every score is on nuclei the model did not train on. Three schemes
(`scheme` column, or the table section):

| scheme | held out per fold | folds |
|---|---|---|
| `nucleus_kfold` ("Nucleus 5-fold") | one fifth of the 107 nuclei, lanthanides spread evenly | 5 |
| `element_out` | all isotopes of one lanthanide element | 14 |
| `experiment_out` | every nucleus measured by one multi-isotope experiment (EXFOR entry); a nucleus held out by several folds counts once, with the mean of its fold metrics | 69 (overlapping) |

**Energy windows** (`window`), defined from AME2020 thresholds and SMLO-systematics GDR
parameters, never from the data, assigned in this order:
`W4_above_s2n` E ≥ S₂ₙ; `W1_threshold` Sₙ ≤ E < Sₙ + 3 MeV; `W3_peak` the GDR peak region;
`W2_flank` everything else; `all` all points.

**Per-nucleus metrics** (`metric`), computed per nucleus and window:

| metric | definition | better |
|---|---|---|
| `ln_rms` (headline) | RMS of ln(σ_pred / σ_exp) over points with σ_exp > 2 δσ | lower |
| `chi2_per_point` | mean of ((σ_pred − σ_exp) / δσ)², δσ the total uncertainty incl. facility normalisation | lower |
| `ln_bias` | mean of ln(σ_pred / σ_exp); positive = over-prediction | near 0 |
| `cov_68`, `cov_95` | fraction of a nucleus's points inside the 68 % / 95 % predictive interval, averaged over nuclei | 0.68 / 0.95 |
| `nll` | nucleus-balanced Gaussian negative log-likelihood of a measurement | lower |

**From per-nucleus numbers to a table row.** A model is trained with 5 seeds. Per nucleus,
the metric is averaged over seeds; the row reports the **median over nuclei** with a 95 %
bootstrap interval obtained by resampling *nuclei* (not points).

**Paired comparisons (Δ).** Δ = model − reference, per nucleus, over the nuclei both have;
the row gives the **mean** of these differences with its bootstrap interval, the median
difference where shown, and a Wilcoxon signed-rank p. For ln-RMS, negative Δ = model better.
`verdict`: `better` / `worse` when the interval excludes 0 (for ln_rms and chi2_per_point),
`lower` / `higher` for ln_bias, `n.s.` when the interval includes 0.

**Cell format in the Markdown tables:** `median [lo, hi]<br>seed_mean ± seed_std<br>Δ mean
[lo, hi] verdict`; the second line (shown only for runs with several seeds) is the spread over
seeds of the per-seed medians; the reference row has no Δ line.

## Model names (row labels)

Each name is a configuration in `configs/` (ablations in `configs/ablations/`); the first
comment line of that file is the authoritative description.

**Physics baselines (no training)**

| name | what it is | report |
|---|---|---|
| `talys_global` | TALYS-2.2 with `psfglobal y` (photon strength from global systematics, data-independent). **The reference for "against TALYS".** | ch. 5 |
| `talys_default` | TALYS-2.2 default (`psfglobal n`): uses experimental GDR fits of measured nuclei, so it is **leaky**; shown only as the thesis-style comparison | ch. 5 |
| `talys_global_lanthanides` | `talys_global` restricted to the 55 lanthanides: reference of the LD study | ch. 10 (LD) |
| `talys_global_ld2` … `_ld7`, `_ld3_col`, `_ld1_egsmcol`, `_ld2_egsmcol`, `_egsm` | `talys_global` with another level-density model (`ldmodel N`), with or without explicit collective enhancement (`col`, EGSM-like); lanthanides only | ch. 7, 10 (LD) |
| `baseline_smlo_sys` | σ(γ,n) = SMLO-systematics photoabsorption | ch. 6 |
| `baseline_d1m` | σ(γ,n) = D1M+QRPA microscopic photoabsorption | ch. 7 |
| `analytic_global` | SMLO-systematics photoabsorption × neutron branching P_n (1 below S₂ₙ, TALYS `global` above) | ch. 7 |

**Black-box models (learn σ directly from nuclear properties and energy)**

| name | what it is | report |
|---|---|---|
| `gbt_core` | gradient-boosted trees on the core features (the non-network baseline) | ch. 7 |
| `bbnn_core` | the corrected point-wise neural network (Phase 3), hyper-parameters from nested tuning | ch. 7 |
| `bbnn_core_tuned`, `bbnn_core_untuned` | the tuning run itself, and the untuned reference | ch. 7 |
| `bbnn_drop_*`, `bbnn_core+*`, `bbnn_train_*`, `bbnn_loss_log_mse`, `bbnn_core_fitted_subset` | ablations of `bbnn_core`: a feature group removed (`drop_`), added (`+`), training data changed (`train_no_brems`, `train_no_flagged`, `train_raw` = no facility normalisation) or the loss changed | ch. 7 |
| `thesis_mlp_core`, `thesis_mlp_leaky` | replica of the original thesis set-up; **diagnostic only**, never a reported model | ch. 7 |
| `bbnn_ensemble` | Phase 4 deep ensemble (10 networks on bootstraps of training nuclei) with a per-data-set normalisation random effect: the black box with uncertainties | ch. 8 |
| `bbnn_ensemble_no_re` | the same without the random effect | ch. 8 |
| `bbnn_mcdropout`, `bbnn_laplace`, `bnn_nuts` | alternative uncertainty methods (MC dropout, last-layer Laplace, full Bayesian NUTS on a small net), compared against the ensemble | ch. 8 |

**Physics-anchored models (Phase 5)**

| name | what it is | report |
|---|---|---|
| `residual_talys_global` | **the reported model**: σ = σ_TALYS,global × exp(g), where g is a small learned correction (an ensemble with the Phase 4 likelihood) on a 15-feature "residual" set; no explicit penalty on g (λ = 0, chosen in `model_comparison.md` §1a) | §10.1 |
| `residual_talys_global_nopen`, `_lam01`, `_lam1` | the prior-strength candidates: penalty on g of λ = 0, 0.1, 1 (`_nopen` is the λ = 0 candidate as run for the selection) | §10.4.1 |
| `residual_talys_global_core`, `_ncp`, `_beta05`, `_w4free` | ablations: full core feature set; noise-contrastive prior; β-NLL loss; above S₂ₙ trained on sorting-free data only | §10.4, §10.7 |
| `residual_analytic`, `residual_gbt`, `residual_ensemble` | the same correction on another base: `analytic_global`, `gbt_core` (cross-fitted), `bbnn_ensemble` (out-of-bag stacked). Base candidates of §1b | §10.4.1 |
| `parametric_smlo` | per-nucleus SMLO GDR parameters predicted as offsets from systematics, × TALYS P_n, soft TRK constraint | §10.2 |

## Files

### Phase 5: final comparison (start here)

**`model_comparison_tables.md` / `.csv`**: every model on held-out nuclei, all three
metrics, Δ against `talys_global`. Command: `uv run nnxs report configs/reports/model_comparison.toml`.
Sections: Nucleus 5-fold, Element-out, Experiment-out, Residual ablations. CSV columns:

| column | meaning |
|---|---|
| `model`, `metric`, `window`, `section` | row identity |
| `n_seeds`, `n_nuclei` | seeds averaged; nuclei with points in the window |
| `median`, `median_lo`, `median_hi` | median over nuclei and its 95 % interval |
| `seed_mean`, `seed_std` | mean and std of the 5 per-seed medians |
| `diff_vs_ref`, `diff_lo`, `diff_hi` | mean paired Δ vs `talys_global` and its interval (empty for the reference) |
| `wilcoxon_p`, `n_paired`, `verdict` | test p-value, nuclei in the pair, verdict as above |

**`model_comparison.md` / `.csv`**: the Phase 5 analysis, sections 1a–8. Command:
`uv run nnxs phase5-report`. The CSV stacks all sections in one wide table; the `kind`
column says which section a row belongs to, and only that section's columns are filled:

| `kind` | section | filled columns |
|---|---|---|
| `penalty_selection` | 1a: choice of λ on out-of-bag (OOB) predictions of training nuclei | `oob_nll`, `oob_ln_rms_median`, `d_nll` [`_lo`, `_hi`] vs the next stronger penalty, `chosen` |
| `base_selection` | 1b: choice of the base | as above, Δ vs the TALYS base |
| `nested_choice`, `nested_vs_talys` | 1c: the same choice made inside each outer fold (`seed`, `fold`, chosen `lambda`), and the resulting model vs TALYS | `median_model`, `d_mean`, `d_lo`, `d_hi` |
| `vs_talys` | 2: the gate, Phase 5 models vs `talys_global` | `scheme`, `reference`, `seeds`, `median_model`, `median_reference`, `d_mean` [`d_lo`, `d_hi`], `d_median`, `p` |
| `vs_bbnn_ensemble`, `vs_gbt_core` | 3: the same against the black boxes | as `vs_talys` |
| `calibration` | 4: coverage of the intervals, raw / temperature-scaled / quantile-recalibrated | `nll`, `raw_68`, `raw_95`, `temp_68`, `temp_95`, `quant_68`, `quant_95` |
| `correction` | 5: size of the learned correction g | `median_rms_g`, `median_mean_g`, `median_base_ln_rms` |
| `gdr_validation` | 6: parametric model's GDR parameters vs RIPL experimental fits | `parameter`, `unit`, `model_mean`/`_rms`, `sys_mean`/`_rms` (deviation from the fits) |
| `ld_summary`, `ld_paired` | 7: TALYS level-density variants, summary and paired vs the default | `variant`, `metric`, `mean`, `median`; `d_mean` [`d_lo`, `d_hi`], `p` |
| `noise_floor` | 8: disagreement of two data sets of one nucleus (`pair_*`), one set's own error (`one_set_floor` = pair ÷ √2), and an "oracle" predicting each set from the nucleus's other sets | `pair_nuclei`, `pair_median` [`_lo`, `_hi`], `one_set_floor`, `oracle_*` |
| `noise_floor_facility` | 8: the pair floor by facility combination | `facilities`, `ln_rms`, `mean_ln` (signed offset ln(second / first)) |
| `vs_oracle`, `lcs_only_vs_talys` | 8: models vs the oracle; models vs TALYS on laser-Compton (LCS) data only | `median_model`, `d_mean` [`d_lo`, `d_hi`] |

The Markdown file states each section's selection rule in its own header; read it alongside.

### Phase 3: black-box network

**`bbnn_cv.md` / `.csv`**: black-box models against the baselines (Δ vs `bbnn_core`), the
ablations, the TALYS level-density variants and the thesis replica. Command:
`uv run nnxs report configs/reports/bbnn_cv.toml`. Same columns as
`model_comparison_tables.csv`. The reference for Δ differs by section (`bbnn_core` for most;
`talys_global_lanthanides` or `talys_global_ld3` for the LD sections; `thesis_mlp_core` for the
thesis replica): it is named under each section heading in the `.md`, and in the CSV it is the
row of the section with an empty `diff_vs_ref`.

**`bbnn_tuning_folds.csv`**: the hyper-parameters chosen by nested tuning in each outer fold
(`best_inner_score` = inner-CV loss; `n_trials`, `n_pruned` = Optuna trials). `bbnn_core`
uses the fold winner with the best inner score.

### Phase 4: uncertainties

**`uq_calibration.md` / `.csv`**: are the predictive intervals honest? Command:
`uv run nnxs uq-report`. CSV `kind`:

| `kind` | content |
|---|---|
| `raw` | coverage and NLL per `method`, `scheme`, `window`, before recalibration |
| `oob`, `OOB shortcut`, `true nested` | recalibration factors (`temperature`, `conformal`, `quantile`) fitted on out-of-bag predictions, and the check of that shortcut against true nested CV |
| `budget` | variance split: `var_model` (aleatoric), `var_epistemic` (between members), `var_norm` (data-set normalisation), `var_noise` |
| `c_d_check` | fitted data-set normalisation factors against their prior width, per normalisation `status` |
| `decision` | ΔNLL and Δ coverage error of each method vs the ensemble (the rule for choosing the method) |

**`uq_accuracy_vs_bbnn_core.csv`**: do the uncertainty models lose accuracy? ln-RMS of each
`model` vs `bbnn_core`, paired (`d_mean` [`d_lo`, `d_hi`], `d_median`, `p`).

**`uq/reliability_*.png`**: reliability diagrams (nominal vs observed coverage) per scheme.

### Predictions for all lanthanides

**`bbnn_predict_checks.csv`**, **`bbnn_ensemble_predict_checks.csv`**: physics checks of the
final models' predictions for the 55 lanthanide targets (copies of `checks.csv` in
`predictions/<model>_<time>/`). One row per nucleus: `has_data` (measured or not),
`integral_mb_mev` and `integral_over_trk` (fail above 1.5 × TRK), `peak_mev` inside
`peak_window_lo`–`_hi`, `threshold_fraction` (σ at Sₙ + 0.05 MeV ÷ peak σ; fail at ≥ 0.10),
`ok_smooth` (unmeasured nuclei only: integral, or integral ÷ TALYS, within the range of the
measured neighbouring isotopes ± 3 sd). The `ok_*` columns are the pass flags.

### Review

**`review/checksums.json`**: SHA-256 of the processed data tables, for byte-identical rebuilds.
**`review/kfold_seed1_reference.csv`**: per (nucleus, window) metrics of seed 1, k-fold, for
`talys_global` and the reported model: what the independent reviewer reproduced. Columns:
`n_points`, `chi2_per_point`, `n_ratio_points` (points used for ln-RMS), `ln_rms`, `ln_bias`,
`n_folds`, `model`, `run`.

## Related folders (not in git)

- `predictions/<model>_<UTC time>/`: the final models trained on **all** data, evaluated on
  a grid for the 55 lanthanides: `predictions.parquet` (per-seed and mean σ with sd),
  `plots/<Z>-<A>.png` (model ± 1 sd, TALYS `global`, data), `checks.csv`. For measured nuclei
  the plotted data were in training, so these plots are not a held-out test. The final model
  is `residual_talys_global_20261210T094533Z` (the `054234Z` run is identical, a
  reproducibility re-run).
- `runs/<UTC time>_<model>[_s<seed>]/`: one training run (one model, seed and scheme):
  `config.toml`, `provenance.json`, `run.log`, out-of-fold `predictions.parquet`,
  `metrics_per_nucleus.csv`, `metrics_summary.csv`, plots. These are the inputs of every
  report above.
