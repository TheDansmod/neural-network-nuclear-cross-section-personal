# Independent review: phase6-review

- **Repository:** https://github.com/TheDansmod/neural-network-nuclear-cross-section-personal
- **Tag:** `phase6-review`, commit `c2e10ffad9a2bf4e1967e383d2e2a15f0e5510c3075f7ed011a9a61c674c4002`
- **Other inputs:** `report.pdf` (version 0.3, 10 December 2026) and the release asset `talys-results.zip`
- **Review date:** 10 December 2026
- **Repository changes:** none. `git status` shows no changes to tracked files. Everything written inside the clone is git-ignored output (`data/`, `runs/`, `logs/`, `.venv/`) or the unpacked `talys_runs/`.

## Environment

- Linux 7.3.7 (Arch), x86_64, 16 cores, Python 3.12.14, uv 0.13.13, no GPU.
- The clone is on an NTFS mount owned by root, so git refuses to work there ("dubious ownership"). I ran every git command as `git -c safe.directory='*' …` and did not change the global git config. As a result, the code could not read the git revision. `provenance.json` records `git_commit: null`, the build manifest records `'unknown'`, and one test fails (see A).
- **The reviewer platform is not independent of the author's.** The asset's `run.json` files name `/home/danish/manual_installs/talys/...`, and this review ran under the same user home. So this is a fresh-clone reproduction on what is probably the author's machine, not a cross-platform check. I did not open or use that TALYS install, any `runs/` of the authors, or any file outside the repository, the report, the asset and the brief.
- Logs of my commands are in `review_logs/` next to this file.

---

## A. Set up and test

**Commands**

```
git clone https://github.com/TheDansmod/neural-network-nuclear-cross-section-personal repo
cd repo && git -c safe.directory='*' checkout phase6-review
uv sync
uv run pytest -q                      # 1st run: fresh clone, no data
uv run ruff check src tests main.py
uv run ty check
uv run nnxs all
sha256sum data/processed/{bbnn_points,targets,gamma_n_points}.parquet
uv run pytest -q tests/unit           # unit tests only
uv run pytest -q                      # 2nd run: after nnxs all and unpacking the TALYS asset
```

**Results**

| Check | Result |
|---|---|
| `uv sync` | OK (locked environment, 2 s) |
| `pytest -q`, fresh clone | **353 passed, 7 failed, 2 errors, 32 skipped** (70 s). Every failure and error is an integration test that needs data or runs that are not present: `FileNotFoundError` for `bbnn_points.parquet`, `targets.parquet`, `nuclides.parquet` and the RIPL raw file, and an empty report regeneration without `runs/`. |
| `pytest -q tests/unit` | **348 passed, 0 failed** |
| `pytest -q` after `nnxs all` and the asset | **388 passed, 3 failed, 3 skipped** (131 s). The failures are `test_build_logging::test_no_unexpected_warnings` (only warning: "Could not determine the git revision", caused by my environment, see above), and `test_reports_real::test_phase5_selection_and_kfold_gate_regenerate` and `::test_uq_report_kfold_rows_regenerate` (both need the authors' full `runs/`, which reviewers are not given). |
| `ruff check src tests main.py` | All checks passed |
| `ty check` | All checks passed |
| `nnxs all` | Exit 0, **2 min 35 s** (the brief expects 0.5–1 h). The validate step reports "all 143 data sets shared with exfortables_py agree". |

**Checksums against `reports/review/checksums.json`**

| File | SHA-256 (mine) | Match |
|---|---|---|
| `data/processed/bbnn_points.parquet` | `8cdec63b…6f13f` | **match** |
| `data/processed/targets.parquet` | `9678b728…225e6f` | **match** |
| `data/processed/gamma_n_points.parquet` (also listed) | `c9a76bc2…88e3ff` | **match** |

**Verdict: reproduced.** The data tables are byte-identical. Unit tests, lint and type checks pass. The remaining test failures come from missing inputs (authors' runs) or from my environment (git revision), not from wrong results.

---

## B. TALYS results

**Commands**

```
gh release download phase6-review -p talys-results.zip --repo TheDansmod/neural-network-nuclear-cross-section-personal
unzip -qn talys-results.zip -x README_talys_results.txt      # in the repository root
sha256sum data/processed/talys/talys_xs.parquet
python spot_talys.py <root> Nd-150 Au-197                     # my script: xs100000.tot vs global rows of talys_xs.parquet
```

**B1. Checksum.** `talys_xs.parquet` = `bdc94a08…078f78`: **match**.

**B2. Parsing spot-check** (`global` run, `xs100000.tot` against the rows with `variant == "global"`, columns `energy_mev` and `xs_gn_mb`):

| Nucleus | Rows (raw / table) | Unmatched energies | Max abs. difference | Range |
|---|---|---|---|---|
| Nd-150 (Z = 60) | 146 / 146 | 0 | 0 mb | 4–30 MeV, peak 195.3 mb |
| Au-197 (Z = 79) | 146 / 146 | 0 | 0 mb | 4–30 MeV, peak 444.7 mb |

All 178 `talys_runs/global/*/talys.inp` decks contain `psfglobal y`. In `talys_runs.parquet`, `setting_psfglobal` is `y` for every `global*` variant and `n` for `default` and `ld2`–`ld7`. All runs report the version `TALYS-2.2 (Version: December 18, 2025)`.

**B3. TALYS re-run (optional): done.**

- **Source:** the frozen IAEA tarball (`https://nds.iaea.org/talys/codes/talys.tar`) returned HTTP 403 to a scripted download, and GitHub has no tags. I therefore cloned `github.com/arjankoning1/talys` and checked out commit `0d0f7acc9` (2025-12-18). Its `mainout.f90` prints exactly `TALYS-2.2 (Version: December 18, 2025)`, the same version string as the authors' runs.
- **Build:** compiled with gfortran through the repository's own `install_talys.bash` / `code_build.bash`. Because TALYS limits its path to 132 characters, the build ran through a short symlink at `/tmp/claude-1000/tly`.
- **Runs:** Nd-150 and Au-197, from the asset's `talys.inp` and `energies`.
- **Result:** the data lines (everything except `#` header lines) of `xs100000.tot`, `xs200000.tot` and `nonelastic.tot` are **identical** to the asset for both nuclei. The only header differences are `user` and `date`.

**Verdict: reproduced.** That includes the independent TALYS re-run of two nuclei.

---

## C. Headline comparison, seed 1

**Commands**

```
uv run nnxs train configs/talys_global.toml --seeds 1                       # 14 s  -> runs/20261210T104356Z_talys_global_s1
uv run nnxs train configs/residual_talys_global.toml --seeds 1 --jobs 2     # 2 min 23 s -> runs/20261210T104418Z_residual_talys_global_s1
python c3.py <talys metrics_per_nucleus.csv> <residual metrics_per_nucleus.csv>   # my own summary
```

**Procedural note (my error).** A shell glob in my first summary command (`runs/*_talys_global_s1/...`) also matched the residual run directory. As a result, my summary CSV overwrote `runs/…_residual_talys_global_s1/metrics_per_nucleus.csv`. The numbers it printed were correct (the inputs were read before the write). I then regenerated the file from the run's `predictions.parquet` with the project's own `uv run nnxs evaluate runs/20261210T104418Z_residual_talys_global_s1`, re-ran the summary with explicit paths, and got the same numbers. The comparison below uses the regenerated file.

**C3. My numbers** (per-nucleus `ln_rms`; median over nuclei; mean of per-nucleus residual − TALYS over nuclei present in both). I computed these before opening the reference:

| Window | Nuclei | Median TALYS | Median residual | Mean diff (residual − TALYS) |
|---|---|---|---|---|
| W1_threshold | 107 | 0.2773 | 0.2677 | −0.0198 |
| W2_flank | 64 | 0.1542 | 0.1700 | +0.0020 |
| W3_peak | 103 | 0.1799 | 0.1539 | −0.0177 |
| W4_above_s2n | 68 | 0.8679 | 0.4587 | −0.3183 |
| all | 107 | 0.3958 | 0.3014 | −0.1094 |

**C4. Against `reports/review/kfold_seed1_reference.csv`** (opened only after the table above):

- **TALYS:** 449/449 (nucleus, window) rows match exactly in `n_points`, `n_ratio_points`, `ln_rms`, `ln_bias` and `chi2_per_point`. The largest difference is 0.
- **Residual model:** 449/449 rows match **exactly** (bit-identical) in all the same columns. The largest per-nucleus `ln_rms` difference is **0**, against the expected ~1e-3.
- **Medians and signs:** every window's median for both models and every window's mean difference agree to all printed digits, so the signs agree too (W1 −, W2 +, W3 −, W4 −, all −).
- **Relation to the report:** these seed-1 numbers differ from the report's 5-seed values (for example TALYS W1 0.277 here vs 0.282 in the report). This is expected: the fold assignment, and with it the fold-wise renormalised targets, depend on the seed, so even TALYS's scores change between seeds. The size of the effect and every sign agree with Table 10.2 (W1 −0.022, W2 +0.007, W3 −0.015, W4 −0.336, all −0.117).

**Verdict: reproduced, bit-identical.** The caveat from "Environment" applies: this was almost certainly the same platform as the authors', so it does not test cross-CPU or cross-BLAS reproducibility.

---

## D. Leakage audit

**D1. No input feature of a reported model is derived from the photonuclear data of the nucleus being predicted, and the RIPL "exp" GDR fits enter only through a feature set marked leaky that the code refuses unless explicitly allowed. YES.**

- **Residual model inputs:** 15 features, `src/nn_nuclear_xs/models/data.py:83-99` (`RESIDUAL_FEATURES`):
  - energies relative to AME2020 separation energies;
  - A and Z;
  - `beta2_deflib`;
  - the SMLO-systematics GDR parameters `target_gdr_*`;
  - microscopic level densities.
- **Parametric model inputs:** `data.py:103-122`, built from the same kinds of quantities. The Phase 4 ensemble uses `core` (`data.py:126`, `features/bbnn.py:180-197`), which includes only feature groups whose `complete_coverage` is true. All of them are flagged `data_independent=True` (`features/nuclides.py:51-115`, `features/bbnn.py:52-77`).
- **Where the GDR parameters come from:**
  - They are a formula (`physics/gdr.py:139-172`) of Z, A and β₂ (`features/nuclides.py:236-240`).
  - β₂ "deflib" is read from the headers of the RIPL SMLO tables (`sources/ripl.py:208-232`). The docstring says it comes from measured quadrupole moments or a mass model, not from photonuclear data.
- **The only route of the experimental table into a feature:**
  - `ripl.load_gdr_experimental` (`sources/ripl.py:200-205`) is called by `add_experimental_gdr_feature` (`data.py:302-335`).
  - That function runs only for a `leaky` feature set (`data.py:408-409`). The only such set is `leaky_expgdr` (`data.py:135`).
  - `build_training_table` raises `ValueError` for a leaky set unless `allow_leaky` is set (`data.py:385-387`). The default is `allow_leaky = False` (`models/run_record.py:75`).
- **Configs:** only `configs/thesis_mlp_leaky.toml:11-13` (the diagnostic thesis replica) sets `allow_leaky = true`. Both reported configs set `allow_leaky = false`.
- **Other uses of the experimental fits:** `evaluation/phase5_report.py:476-478` (post-hoc comparison of the parametric model's parameters) and `exploration/gdr_source_comparison.py:60` (exploration, labelled "leaky reference"). `ripl.load_gdr_exp_systematics` (`ripl.py:181`) is used only in a test (`tests/integration/test_processed_data.py:121`).
- **Note, not a finding:** "data-independent" here means "no per-nucleus fit". The global SMLO systematics coefficients and TALYS's global defaults were themselves calibrated by their authors on photonuclear data that include these nuclei. This is the usual convention, and the report uses it consistently.

**D2. The TALYS base of the residual model comes from `psfglobal y` runs, and the leaky `default` variants are refused as a base. YES.**

- **Config:** `configs/residual_talys_global.toml:39` sets `base = "talys:global"`.
- **Variant definition:** `global` = `(("psfglobal","y"),)` (`sources/talys.py:186-193`).
- **Refusal:** `PhysicsBase.__init__` raises `ValueError` for any variant in `LEAKY_VARIANTS` (`models/residual.py:221-223`), defined as `{"default","ld2",…,"ld7"}` (`models/talys_baseline.py:53`). The analytic base and the parametric model's P_n do the same (`talys_baseline.py:183-185`, `models/parametric.py:239-241`).
- **Empirical check on the asset:** all 178 global decks contain `psfglobal y`. The parsed `setting_psfglobal` is `y` for every `global*` variant and `n` for exactly the `LEAKY_VARIANTS` (see B2). The denylist and the runs agree.
- See issue 3 for how the guard is implemented.

**D3. Facility normalisation factors are refitted inside each cross-validation fold on training nuclei only. YES (for the reported models).**

- `_run_fold` replaces the table with `_fold_table(...)` when `config.data.fold_normalisation` is set (`models/training.py:312-314`, `268-272`).
- `fold_normalised_points` recomputes the factors on `points[~nucleus.isin(fold.test_nuclei)]` and applies them to all rows (`models/normalisation_check.py:139-146`).
- The default is `True` (`run_record.py:80`). Both reported configs set it explicitly (`configs/talys_global.toml`, `configs/residual_talys_global.toml:12`).
- Exception (issue 7): the inner cross-fitting of the stacked GBT base candidate does not renormalise per inner fold.

**D4. The choice of prior strength and base (Decision 10.3) uses out-of-bag predictions of training nuclei only, never the outer test nuclei. YES within each outer fold; NO for the decision as a whole (issue 1).**

What holds:
- `fit` is called with the fold's training rows only (`training.py:315-320`).
- OOB rows are a subset of those rows, predicted by the members whose bootstrap left the nucleus out (`models/uq.py:569-590`, `503-520`), and are written per fold to `model/<fold>/oob_predictions.parquet` (`uq.py:625-626`).
- Steps A and B read only those files (`evaluation/phase5_report.py:136-145`) and compare them on common rows, per-nucleus means, paired bootstrap (`phase5_report.py:169-214`, `238-298`).

The caveat:
- `oob_comparison` pools the OOB rows of all five outer folds into one table and makes one global choice.
- Every nucleus is an outer test nucleus in one fold and appears as an OOB training nucleus in the other four. So the selected λ and base depend on the data of the very nuclei on which the gate is then scored. The selection is not nested per outer fold.
- In addition, the OOB nuclei are the same nuclei that early-stop each member (`uq.py:57`, `68`, `358`, `370`, `395-405`), so OOB NLL is somewhat optimistic. This is documented in the code.

**D5. Energy windows are computed from data-independent quantities only. YES.**

- `assign_windows` (`evaluation/windows.py:57-86`) uses only E, S_n, S_2n and the SMLO-systematics `gdr_e1/w1/e2/w2/s2`.
- Its only caller is `prepare_points` (`models/data.py:338-355`), which passes `s_n`, `s_2n` (AME2020, `features/nuclides.py:216`, `228-229`) and `target_gdr_*` (systematics, `nuclides.py:236-240`).
- No measured cross section enters. The noise floor and every report use this same `window` column.

---

## E. Claims check (Phase 5 chapter)

In each case the generated report file is the committed `reports/model_comparison.md`, produced by `uv run nnxs phase5-report`. I cannot regenerate these numbers without all runs. The exception is claim 5, which I regenerated.

| # | Claim in report.pdf | Source (file / command) | Source identified | Code definition matches text |
|---|---|---|---|---|
| 1 | Table 10.2: residual vs TALYS, k-fold, W1 **−0.022**, and "Gate: PASS" | `reports/model_comparison.md:36`; `phase5_report.paired_rows` (`phase5_report.py:306-343`), seed averaging `evaluation/report.py:159-170`, gate rule `phase5_report.py:375-381` | Yes | **Yes.** Mean over nuclei of the seed-averaged per-nucleus ln-RMS difference, with a 95 % bootstrap interval over nuclei. The gate is "upper bound < 0 in W1 or W3". This matches the caption and Plan 5. My seed-1 value is −0.0198. |
| 2 | Median ln-RMS of the residual model on k-fold, W1 **0.269** (TALYS 0.282) | `model_comparison.md:36` (`median_model` / `median_reference`, `phase5_report.py:334-335`) | Yes | **Yes.** Median over nuclei of the seed-averaged per-nucleus ln-RMS on points with σ > 2 dσ (`evaluation/metrics.py:70-112`). My seed 1: 0.268 / 0.277. |
| 3 | Step A: OOB NLL **4.517 / 4.501 / 4.494**, ΔNLL **−0.023 [−0.034, −0.013]** | `model_comparison.md:11-13`; `phase5_report.penalty_selection` / `oob_comparison` (`phase5_report.py:136-269`) | Yes | **Yes** for "nucleus-balanced NLL of a measurement, paired bootstrap over nuclei, rows common to all candidates". But "on training nuclei only" holds only per fold (D4, issue 1). |
| 4 | Calibration after per-fold quantile recalibration, k-fold coverage **0.688 / 0.953** | `model_comparison.md:256`; `phase5_report.calibration_rows` (`phase5_report.py:389-429`) | Yes | **Yes.** Recalibration is fitted per outer fold on that fold's OOB predictions (`oob_recalibration`), and coverage is nucleus-level on the "all" window, pooled over seeds. |
| 5 | C6: fitted facility factors **Saclay ×0.917, Livermore ×1.037** | `data/processed/reports/normalisation_groups.csv` from `uv run nnxs all` | Yes, **regenerated** | **Yes.** `(2FR SAC)|ARAD` factor 0.91728 and `(1USALRL)|ARAD` factor 1.03678 in my build. These are the full-data build factors; training uses the fold-wise refits (D3). |

Additional checks:
- `uv run python scripts/verify_claims.py`: 11 README claims print `ok`, then the script stops with `ValueError: max() iterable argument is empty` (issue 5).
- The noise-floor number in C1, W1 0.275 [0.237, 0.315] for 60 nuclei, is at `model_comparison.md:335` (`evaluation/noise_floor.py:93-140`). Its definition matches the text (median over pairs per nucleus, then over nuclei).

---

## Issues

1. **Important.** The selection of λ and the base (Decision 10.3, gate item "Base and prior chosen on training nuclei only") is not nested in the outer cross-validation.
   - `phase5_report.oob_comparison` (`evaluation/phase5_report.py:177-214`) pools the OOB predictions of all outer folds (`oob_frame`, `:136-145`) into one decision.
   - Each nucleus is an outer test nucleus in exactly one fold and contributes OOB rows in the other four.
   - So the chosen λ = 0 and the chosen base depend on the data of the nuclei on which Table 10.2 is scored. The statement "never the outer test nuclei" holds per fold, but not for the decision.

2. **Minor.** OOB predictions used for selection and recalibration are made on the same nuclei that early-stop each member.
   - Evidence: `models/uq.py:57`, `:68` ("its OOB error is slightly optimistic"), `:358`, `:370`, `:395-405`, `:587-588`.
   - The report's Decision 10.2/10.3 records only the ~M/e member approximation, not this one.

3. **Minor.** The leaky-base guard is a hard-coded name denylist, `LEAKY_VARIANTS = {"default","ld2",…,"ld7"}` (`models/talys_baseline.py:53`).
   - It is not derived from `TalysVariant.psf_data_independent` (`sources/talys.py:151`) or from the parsed `setting_psfglobal`.
   - Today it agrees exactly with the runs (B2/D2). A future `psfglobal n` variant (for example `ld8` if `MAX_LDMODEL`, `sources/talys.py:104`, is raised) would not be refused.

4. **Minor.** Integration tests fail instead of skipping when their inputs are missing. README step 7 says data tests are "skipped automatically when the data has not been built".
   - On the fresh clone: 7 failures and 2 errors (`test_models_real.py`, `test_processed_data.py`, `test_talys_runs.py` fixtures, `test_reports_real.py`), all with `FileNotFoundError` or empty regenerated reports.
   - After the build, `test_reports_real.py::test_phase5_selection_and_kfold_gate_regenerate` and `::test_uq_report_kfold_rows_regenerate` still fail without the authors' `runs/`.

5. **Minor.** `scripts/verify_claims.py` crashes on a clone without `predictions/`. The traceback ends at `scripts/verify_claims.py:174`: `max((ROOT / "predictions").glob(...))` raises `ValueError: max() iterable argument is empty`. It does not report the claim as unverifiable, so the remaining claims are never checked.

6. **Minor.** The Phase 5 gate table (report Table 10.5) says "329 unit tests pass … (337 after the close-out)". At the tag, `pytest tests/unit` gives 348 passed.

7. **Minor.** The stacked (GBT) base candidate is cross-fitted on inner folds (`models/residual.py:269-286`) on the outer fold's table, without renormalising facility factors per inner fold. Inner-test nuclei's targets therefore use factors that include them. This affects only the GBT candidate in Step B, not the reported model.

8. **Minor.** The README "Results at a glance" table places "One data set against another … 0.275" (W1) next to model scores (TALYS 0.282), and the next bullet reads it as TALYS being "already close to the measurements' own disagreement". By the report's own C1 definition, one data set's error is that value ÷ √2, about 0.19 (`reports/model_comparison.md:335`, column "one-set floor" 0.194). Read that way, the room above TALYS at threshold is about 0.09.

9. **Minor (environment, not a code defect).** On a filesystem where git reports "dubious ownership", the build logs "Could not determine the git revision" (`pipeline.py:101`), `provenance.json` records `git_commit: null`, and `test_build_logging::test_no_unexpected_warnings` fails.

## Overall

| Task | Verdict |
|---|---|
| A | Reproduced (byte-identical tables) |
| B | Reproduced (checksum, parsing, and an independent TALYS-2.2 re-run of two nuclei, identical) |
| C | Reproduced, bit-identical to the reference (same platform) |
| D | D1, D2, D3, D5 yes. D4 yes per fold, not as a nested procedure (issue 1). |
| E | All five sources identified, definitions match. One claim (5) regenerated. |
