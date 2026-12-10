# Phase 6 audits: leakage and physics (plan Phase 6, items 4 and 5)

Author's audit, 2026-12-10, by reading the code at the state of `main` after the Phase 5C
close-out. Each item: verdict, evidence (file:line, test, or command). The independent reviewer
repeats the leakage items without this file (`docs/review/reviewer-brief.md`, task D).

Reported models: `residual_talys_global` (Phase 5, reported model), `bbnn_ensemble` (Phase 4,
black-box reference), `parametric_smlo` (secondary), the TALYS `global` baseline.

## Leakage (item 4)

| # | Statement | Verdict | Evidence |
|---|---|---|---|
| L1 | No experimental GDR fit enters any reported model | **pass** | The only feature built from the RIPL experimental fits is `LEAKY_COLUMN = "sigma_abs_exp_fit"` (`models/data.py:54`, built at :315–328), present only in feature set `leaky_expgdr` (`:135`, `leaky=True`); `build_training_table` raises unless `allow_leaky` (`:385–386`); only `configs/thesis_mlp_leaky.toml` sets `allow_leaky = true` (a diagnostic of the thesis leak). Reported configs: `feature_set = "residual"` / `"core"` / `"parametric"`, `allow_leaky = false`. Test: `test_metrics.py:183–190` (no other set is leaky). The parametric model uses the RIPL fits only after training, for validation (`phase5_report.gdr_validation`). |
| L2 | No `psfglobal n` TALYS output is a model input, base or P_n | **pass** | `LEAKY_VARIANTS = {"default", "ld2", …, "ld7"}` (`models/talys_baseline.py:53`); the residual base raises on them (`models/residual.py:221–223`), the parametric P_n likewise (`models/parametric.py:239–241`); reported configs use `base = "talys:global"` and `p_n_variant = "global"`; the `global*` decks set `psfglobal y` (`sources/talys.py`, documented at :32–64). Test: `test_residual.py::test_leaky_talys_base_is_refused`. |
| L3 | Scalers and facility normalisation are fitted without the fold's test nuclei | **pass** | Normalisation refitted per fold: `models/training.py:268–272` (`_fold_table` → `fold_normalised_points`), used when `fold_normalisation = true` (`:313`), which every reported config sets. Feature scaler fitted on fitting rows only: `models/nn.py:239–245`. Test: `tests/integration/test_models_real.py` (normalisation without the test nuclei reproduces the build when nothing is held out). |
| L4 | Tuning and selection never saw outer-test nuclei | **pass** | HPO is nested inside each outer fold (`models/hpo.py:16–31`). Phase 5 Steps A and B use `oob_comparison` on the out-of-bag predictions of the nucleus k-fold runs (`evaluation/phase5_report.py:181`, `:248`, `:277`); OOB rows are training nuclei of each outer fold left out of a member's bootstrap (`models/uq.py:504–526`, `:587`). Flexible bases are cross-fitted on inner folds (`models/residual.py:46–47`, `:246–270`); test `test_stacked_base_is_cross_fitted`. The close-out's shell-closure hypothesis (C4) was found on held-out residuals and is therefore **not** applied (report, close-out). |
| L5 | Energy windows are data-independent | **pass** | `evaluation/windows.assign_windows` takes only S_n, S_2n and SMLO-systematics GDR parameters (module doc and signature, `windows.py:57–67`). Test T2.5: `test_metrics.py:85`. |

## Physics (item 5)

| # | Statement | Verdict | Evidence |
|---|---|---|---|
| P1 | Every plotted σ(E) has a photon-energy axis | **pass** | `evaluation/plots.py:92`, `:153` (`"photon energy E_γ (MeV)"`). |
| P2 | Predictions are 0 below S_n | **pass** | Residual model: base 0 below S_n and `mu = 0` there (`models/residual.py:60`, `:152`, `:412`); test T5.1 (`test_residual.py`). |
| P3 | Integrals within TRK bounds | **pass** | Final predictions (`predictions/residual_talys_global_*/checks.csv`): 55/55 finite, non-negative, ≤ 1.5 TRK (max 0.93), peak in window. |
| P4 | Threshold continuity | 52/55 | 3 nuclei at a threshold fraction of 0.100–0.103 against the 0.10 sanity bound (Gd-154, Dy-156, Er-162; report, Phase 5 predictions); ensemble: 13. Recorded, not a failure of physics. |
| P5 | Thesis errata corrected in the write-up | **pass** | Report chapter 3 (thesis review). |
| P6 | p-process framing corrected | **pass** | Report §1.1 and chapter 2: a ground-state σ(γ,n) constrains the PSF and LD inputs; stellar rates come from detailed balance (Rauscher et al. 2013, cited as unverified in appendix B). |
