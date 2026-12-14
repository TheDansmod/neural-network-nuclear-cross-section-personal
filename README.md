# Nuclear Cross-Section Modelling

Predicting the photoneutron cross section σ(γ,n) of lanthanides, with calibrated uncertainties,
and comparing it honestly with the TALYS reaction code on nuclei the models have not seen. The
sections after "Setup and Running" are a dated log of the work (Data phase, Phases 0–6); the
full record is the LaTeX report in `docs/report/` (local), the plan is `docs/llm-plan.md` and
every source and check is in `docs/references.md`.

## Results at a glance

Median per-nucleus ln-RMS on held-out nuclei (nucleus 5-fold, 5 seeds; 107 targets, Z = 40–83).
W1 = threshold (Sₙ to Sₙ + 3 MeV), W2 = flank, W3 = GDR peak, W4 = above S₂ₙ.
Source: `reports/model_comparison.md` (`uv run nnxs phase5-report`).

| Model | W1 | W2 | W3 | W4 | all |
|---|---|---|---|---|---|
| TALYS-2.2 `global` (data-independent photon strength) | 0.282 | 0.138 | 0.187 | 0.887 | 0.396 |
| Phase 4 deep ensemble (black box) | 0.298 | 0.146 | 0.159 | 0.467 | 0.304 |
| **TALYS + learned correction (reported model)** | **0.269** | 0.165 | **0.149** | 0.476 | 0.309 |
| One data set's own error (data-set pairs ÷ √2; the floor any model faces) | ≈ 0.19 | ≈ 0.11 | ≈ 0.11 | ≈ 0.45 | — |

- The reported model beats TALYS at threshold on held-out nuclei, elements and experiments
  (about 2 %), and at the peak on two of the three; it ties the black box in accuracy, keeps
  TALYS's threshold behaviour and gives intervals that stay calibrated on held-out elements.
- The room above TALYS is limited by the data: two data sets of the same nucleus differ by
  0.275 (threshold) and 0.159 (peak), so one data set's own error is about 0.19 and 0.11. TALYS
  is about 0.09 above that floor at threshold and 0.08 at the peak; the reported model takes
  little of the first and half of the second. Against modern laser-Compton data only, the black
  box is worse than TALYS at threshold and the reported model is not.
- The choice of the model's prior strength and base, repeated inside every outer fold (nested),
  gives the same gain over TALYS below S₂ₙ (threshold −0.022, peak −0.015) and a smaller one
  above S₂ₙ (−0.25 instead of −0.34).
- Above S₂ₙ TALYS puts too little strength into (γ,n); the deficit is also seen in
  sorting-free data, so it is a TALYS physics issue rather than a data artefact.
- No TALYS level-density model is better than the default at threshold on reference-quality
  data.

## Reproducing the results

In order (each step's outputs are inputs of the next; long steps can run on GitHub Actions,
see "Phase 4 runs" and "Phase 5 runs" below):

1. `uv sync`, `uv run nnxs all` (data; byte-identical tables).
2. TALYS: `uv run nnxs talys-inputs`, `NNXS_TALYS=… uv run nnxs talys-run` (≈ 13 h on 8 cores),
   `uv run nnxs talys-check`, `uv run nnxs talys-parse`.
3. Phase 3 baselines and networks: `bash scripts/phase3_runs.sh`.
4. Phase 4 ensembles: `bash scripts/phase4_runs.sh`, then `uv run nnxs uq-report`.
5. Phase 5 models: `bash scripts/phase5_runs.sh`, then `uv run nnxs phase5-report` and
   `uv run nnxs report configs/reports/model_comparison.toml`.
6. Checks: `uv run pytest` (unit + integration; `tests/integration/test_reports_real.py`
   regenerates the reports from `runs/` and compares them with the committed ones), and
   `uv run python scripts/verify_claims.py` (the numbers quoted in this README).

Keep `scripts/thermal_guard.sh` running during long local runs.

## Known limitations

- 8 % of the points come from data sets that could not be normalised to a reference facility.
- One normalisation factor per facility cannot follow laboratory scales that depend on
  energy (Livermore is about 19 % low at the GDR peak but about 8 % at threshold).
- The TALYS grid is 0.25 MeV outside the threshold window.
- The D₀-fitted level-density parameters cover about half of the points.
- Results above S₂ₙ are affected by the TALYS 1n/2n sharing deficit (D19).
- Bremsstrahlung data are weighted like other data sets (their unfolding uncertainty is not
  modelled separately).
- The prospective test on new data (¹⁶⁹Tm, ¹⁴¹Pr, 2026) covers two nuclei only.

## Setup and Running

1. Clone the repository and install [`uv`](https://docs.astral.sh/uv/).
2. `uv sync`: installs the locked environment (`uv.lock`). `riplpy` comes from PyPI, so no
   local RIPL-4 clone is needed.
3. `uv run nnxs fetch`: downloads every external input at its pinned version into
   `data/raw/` (~400 MB, a few minutes). Each file is checked against
   `data/sources.lock.json`.
4. `uv run nnxs build`: builds `data/interim/`, `data/processed/` and the reports
   in `data/processed/reports/` (~10 s). The output is byte-identical on every run.
5. `uv run nnxs validate`: an independent cross-check of the extracted EXFOR data
   against IAEA `exfortables_py`.
6. `uv run nnxs all`: steps 3–5 in one go.
7. Checks: `uv run pytest` runs the unit tests, plus integration tests on the built data
   (marker `data`, skipped automatically when the data has not been built; marker `slow`
   for the full rebuild test, deselect with `-m "not slow"`). Also run
   `uv run ruff check src tests main.py`, `uv run ruff format --check src tests main.py` and
   `uv run ty check` (type checker; version pinned in `uv.lock`, strict rules in
   `pyproject.toml`: every warning fails).
8. Logging: every command reports its progress at INFO. Use `-v` (DEBUG), `-vv` (TRACE),
   `-q` (warnings only), `--log-filter module=LEVEL` or the `NNXS_LOG_*` variables. The full
   DEBUG log is always written to `logs/nn_nuclear_xs.log`. See `docs/logging.md`.
9. TALYS baselines (needs a TALYS-2.2 install; see "TALYS" below): `uv run nnxs talys-inputs`,
   then `NNXS_TALYS=/path/to/talys uv run nnxs talys-run` (parallel, resumable; about
   13 h on an 8-core laptop), `uv run nnxs talys-check` and `uv run nnxs talys-parse`.
10. Models (Phase 2 infrastructure): `uv run nnxs normalisation-check` (fold-wise
   normalisation leakage report), `uv run nnxs train configs/<name>.toml` (cross-validated
   run into `runs/<timestamp>_<name>/`) and `uv run nnxs evaluate runs/<dir>` (metrics and
   plots again).
11. Exploration: `uv run nnxs misc`, or
   `uv run python -m nn_nuclear_xs.exploration.<module>`.

`uv run main.py <command>` is equivalent to `uv run nnxs <command>`. A failing
command exits with status 1.

## Files/Folders and their intents

- **src/nn_nuclear_xs/**: the package.
  - `cli.py`: command-line interface. `pipeline.py`: the fetch → build → validate steps.
  - `config/`: typed, immutable configuration with no side effects at import.
    - `data.py`: source pins (commits), paths, the Z range, selection rules, quality
      thresholds and normalisation settings. Every data decision is a named setting here.
    - `logs.py`: logging levels, per-module filters, environment variables.
    - `app_config.py`: collects everything into `cfg`.
  - `sources/`: getting external data, and reading it.
    - `download.py`: pinned downloads with SHA-256 lock, and sparse git checkout.
    - `exfor_json.py`: EXFOR reader. It classifies reactions (total vs partial, sums, ratios,
      modifiers) and extracts points with units, uncertainties and BIB metadata.
    - `ripl.py`: fetches the RIPL-4 subset and reads it (via `riplpy`; the PSF zip tables are
      parsed directly).
    - `talys.py`: TALYS input decks.
  - `physics/`: pure functions, unit-tested against published values:
    - `thresholds.py`: separation energies
    - `gdr.py`: GDR systematics, SLO/SMLO photoabsorption, PSF→σ, TRK
    - `level_density.py`: tabulated ρ(U) and N(U)
    - `nuclide.py`, `constants.py`
  - `datasets/`:
    - `photoneutron.py`: selection, physical-consistency checks, source normalisation
    - `schemas.py`: pandera invariants enforced on every output
    - `validation.py`: the cross-check against exfortables_py
  - `features/`:
    - `nuclides.py`: per-nuclide properties, with feature groups recording provenance and
      data-independence
    - `bbnn.py`: per-point table with `target_*`/`residual_*` roles and energy-dependent
      physics features
  - `exploration/`: scratchpad.
    - `misc.py`
    - `gdr_source_comparison.py`: which photoabsorption source matches the data
    - `exfor_master_crosscheck.py`: completeness check against a full EXFOR master file
  - `utils/`: `logger_setup.py` (loguru sinks: rich console, text and JSON files; no side
    effects at import), `logging_helpers.py` (`log_stage`, table summaries),
    `seeding.py` (reproducible random state for random/NumPy/PyTorch).
- **tests/**: `unit/` (no network, no data needed) and `integration/` (built data).
- **reports/**: the generated result tables (Markdown + CSV) and plots. How to read every file,
  column and model name: `reports/README.md`.
- **data/**: git-ignored except `sources.lock.json` and `vendored/` (see Data Provenance).
  - `raw/`: fetched, immutable. `interim/`: parsed tables. `processed/`: model-ready
    tables, `manifest.json` (config, code revision, source checksums, counts) and
    `reports/`.
- **.github/workflows/ci.yml**: ruff, ty and pytest; manual trigger only (`workflow_dispatch`:
  Actions tab → ci → Run workflow, or `gh workflow run ci.yml --ref <branch>`) to save the
  private repository's Actions minutes.

- **docs/**: plan, verification register, logging conventions; the report and third-party
  sources are local only. Index: `docs/README.md`.

## Data Provenance

Every input is pinned to an immutable version. `nnxs fetch` reproduces `data/raw/`
exactly, and the SHA-256 of every file is recorded in `data/sources.lock.json` (committed).
Any change in a source fails the fetch instead of silently changing the data.

| Source | Version / pin | What is used | How it is obtained | Size | Licence / citation |
|---|---|---|---|---|---|
| **EXFOR** (experimental nuclear reaction data), as JSON: [IAEA-NDS/exfor_json](https://github.com/IAEA-NDS/exfor_json) | commit `36b3877` (2026-09-08) | photonuclear EXFOR areas G, K, L, M (1,734 entries): all (γ,n), (γ,n)+(γ,n+p), (γ,2n), neutron-yield (γ,xn)/(γ,sn) data, with BIB metadata | sparse git checkout of `json/G*`, `json/K*`, `json/L*`, `json/M*` | 52 MB | EXFOR: Otsuka et al., Nucl. Data Sheets 120, 272 (2014); IAEA NDS (CC BY-SA 4.0) |
| **RIPL-4**: [IAEA-NDS/RIPL-4](https://github.com/IAEA-NDS/RIPL-4) | commit `9fab0be` (2026-11-13) | `masses/mass-ame20.dat` (AME2020), `masses/mass-frdm12.dat` (FRDM2012 β₂, β₄, E_mic), `masses/abundance.dat`, `gamma/gdr-parameters_exp&systematics_smlo.dat` and `gamma/gdr_parameters_recommended_exp_smlo.dat` (validation and evaluation only), `gamma/smlo_E1.zip` (deflib deformations, formula validation), `gamma/d1m.zip` (D1M+QRPA E1 strength), `densities/total/level-densities-egsm.dat`, `densities/total/bskg3-comb/z040…z083.tab` | individual files from `raw.githubusercontent.com` at the pinned commit (not the 4 GB repository) | 348 MB, of which the level-density tables are 219 MB | Capote et al., Nucl. Data Sheets 110, 3107 (2009) and the RIPL-4 release; AME2020: Wang et al., Chin. Phys. C 45, 030003 (2021); FRDM2012: Möller et al., ADNDT 109–110, 1 (2016); GDR: Plujko et al., ADNDT 123–124, 1 (2018); PSF/D1M+QRPA: Goriely et al., EPJA 55, 172 (2019); BSkG3 level densities: Goriely, Ryssens, Hilaire & Koning, "Improved microscopic nuclear level densities within the triaxial HFB plus combinatorial method", arXiv:2601.03804 (2026), Phys. Rev. C, doi:10.1103/r6pn-xjnv (BSkG3 mass model: Grams et al., EPJA 59, 270 (2023)) |
| **RIPL-3 BSFG and CT level-density parameters** | RIPL-3 files `level-densities-bfmeff.dat`, `level-densities-ctmeff.dat` | optional D0-fitted LD parameters (thesis-style inputs) | **vendored** in `data/vendored/ripl3/`, because the IAEA web server answers HTTP 403 to automated downloads; checksums in the lock file | 79 kB | RIPL-3 (Capote et al. 2009), from https://www-nds.iaea.org/RIPL-3/densities/ |
| **exfortables_py**: [IAEA-NDS/exfortables_py](https://github.com/IAEA-NDS/exfortables_py) | commit `f9c2d73` (2026-09-11) | validation only: the IAEA's own tabulation of the same EXFOR data | the matching files only, fetched by `nnxs validate` | ~1 MB | Okumura, Schnabel, Koning (exforparser); CC BY-SA |

**Not needed any more (can be deleted locally):**
- the local `RIPL-4/` clone (~4 GB);
- `data/other_data/`:
  - the 2.2 GB EXFOR master file and its zip (it was used once to verify completeness; see
    below);
  - the AMDC `*.mas20.txt` files (AME2020 now comes via RIPL-4; the AMDC separation
    energies were used as reference values in the unit tests);
  - the GDR files.

**Deliberately not used:**
- **IAEA Photonuclear Data Library 2019 and Varlamov-type evaluations:** where no
  measurement exists they are model calculations, so training on them would teach the
  network the model. They are suitable as a comparison baseline later.
- **The experimental GDR fits:** fitted to the very data being predicted (leakage); used only
  as a reference in the evaluation.
- **RIPL `smlo_E1` tables as features:** they use experimental GDR parameters where
  available.

**Release archive of the git-ignored results.** The data, the TALYS runs (~14 h), the CV
runs and the predictions are git-ignored but slow to regenerate.
`uv run python scripts/make_release_archive.py` zips them into
`dist/nnxs-artifacts-<date>-<commit>.zip`, with a manifest of SHA-256 checksums and the
git commit inside. Upload it as a GitHub release asset (each asset must be < 2 GiB; use
`--per-group` otherwise), and restore it with `unzip -o <file> -d .` at the repository
root.
- **Groups:** `data`, `talys`, `runs` (without plots; `--with-plots` adds them),
  `predictions` and `logs`. `legacy` (the pre-Phase-1 `talys_inputs/`) is opt-in.
- **Never included:** `docs/*.pdf`, personal notes, `.venv` and caches.
- `--list` prints the sizes. On 2026-12-08 they were 2.4 GiB uncompressed for the default
  groups.

## Project Review and Plan (2026-11-23)

This section records a review of `data/thesis.pdf`, the code and data on the `main` branch, and
this branch. It then sets out what to change so the project is sound physically and
statistically. Where possible, each claim was checked against the files themselves.

> **Note on "main":** the local `main` branch ref is stale (`f0cbab6`). The thesis work (training
> data, training script, TALYS runs, `exfortables/`) is on **`origin/main`** (`b5e1ffe`). All
> statements below about "main" refer to `origin/main`.

### 1. What we are trying to do

**Stated goal (thesis):** predict photoneutron cross sections σ(γ,n)(E<sub>γ</sub>) for
lanthanide isotopes (57 ≤ Z ≤ 71, 138 ≤ A ≤ 176), including isotopes that have not been
measured. The model is a feed-forward neural network (NN) trained on EXFOR data. Its inputs are
nuclear-reaction model parameters from RIPL:
- GDR / photon strength function (PSF) parameters from SMLO.
- Level-density (LD) parameters from one of three LD models: EGSM, BSFG or CT. Each LD model
  gets its own NN.

The secondary aims are:
1. Show that the NN "learns" LD and PSF physics (argued from SHAP importances).
2. Decide which LD model is best (by comparing the RMSE of the three NNs on the held-out
   nucleus ¹⁴⁹Sm).
3. Motivate the work through the astrophysical p-process.

**Concrete restatement (recommended as the project target):**
> Build a reproducible, validated model that predicts the ground-state σ(γ,n)(E<sub>γ</sub>) from
> threshold (S<sub>n</sub>) through the GDR region for medium-heavy and heavy nuclei, with
> lanthanides as the evaluation focus. It should give calibrated uncertainties and beat
> default-TALYS predictions on nuclei that were held out during training. As a separate,
> properly controlled study, quantify how much the choice of LD/PSF model explains the
> data-versus-model residuals.

### 2. Is the approach correct? (Physics assessment)

**2.1 What actually determines σ(γ,n).** For a heavy nucleus, the photon is absorbed by the
target nucleus A, which then decays statistically:

    σ(γ,n)(E) ≈ σ_abs(E) · Γ_n(E) / [Γ_n(E) + Γ_γ(E) + Γ_p + Γ_α + Γ_2n(E) + ...]

- σ<sub>abs</sub> is dominated by the E1 GDR, described by the PSF (SMLO/SLO, with **two**
  components for deformed nuclei).
- Below S<sub>n</sub>, σ(γ,n) = 0 exactly.
- From about 1–2 MeV above S<sub>n</sub> up to S<sub>2n</sub>, Γ<sub>n</sub> dominates. In that
  range σ(γ,n) ≈ σ<sub>abs</sub>, so the PSF/GDR controls it.
- Above S<sub>2n</sub>, (γ,2n) takes flux away from (γ,n).
- Level densities enter in two places:
  - LD of the **residual** nucleus (A−1) governs neutron emission.
  - LD of the **target/compound** nucleus (A) governs γ-decay competition.
- LD therefore matters mostly in the near-threshold region. That is the region that matters for
  astrophysics, but it is also where the data are sparsest and most uncertain.

**Empirical check:** the TALYS runs committed on main for ¹⁴⁴Nd show that switching `ldmodel 1`
(CT+FG) to `ldmodel 2` (BSFG) changes σ(γ,n) by about 30–35% at 8–11 MeV and about 12% at
12.65 MeV. So LD sensitivity is real inside TALYS. Two caveats:
- The `ldmodel 3` input also sets `legacy y`, which changes other TALYS defaults (e.g. the PSF).
  The ld3 run is therefore not a clean LD-only comparison.
- The exact mechanism (γ/n competition, or normalisation of the γ-strength to ⟨Γ<sub>γ</sub>⟩,
  which depends on LD) should be confirmed from the full TALYS output.

> **Correction (2026-12-07, Phase 1; checked in the TALYS-2.2 source code and by test runs,
> see "TALYS" below):**
> - `legacy y` changes no default; it only lifts TALYS's refusal to run "legacy" models.
> - The PSF is *not* normalised to ⟨Γ<sub>γ</sub>⟩ (`gnorm n`).
> - With the default `psfglobal n`, however, TALYS stretches the photon strength by a
>   factor that **depends on `ldmodel`**. Switching ld1 → ld2 changes the photoabsorption
>   cross section itself, by up to 39 %. The ld1/ld2 differences quoted above are
>   therefore partly a PSF change, not a level-density effect. A clean level-density
>   comparison needs `psfglobal y` (the `global_ldN` runs).

**2.2 Problems with the physics as implemented:**

1. **LD parameters are taken for the wrong nucleus.**
   - Each RIPL LD table row is keyed by the *compound* nucleus of n + (A−1), with its D₀
     measured at its own B<sub>n</sub>.
   - The training tables use the row for the *target* A₁. For example, ¹⁴⁹Sm uses
     B<sub>n</sub> = 5.871 MeV, a = 13.53, D₀ = 100 eV.
   - The neutron-emission channel depends on the **residual** (A₁−1 = ¹⁴⁸Sm) level density,
     which was not used.
   - Both nuclei are relevant, but the more important one is missing.
2. **The GDR for deformed nuclei is truncated.**
   - Only the first component (Er1, Wr1, S1, CSp1) is used.
   - For deformed nuclei (¹⁵²Sm, ¹⁶²,¹⁶³Dy, and ¹⁴⁹Sm in the systematics), this discards
     about 60–65% of the E1 strength. Examples: ¹⁵²Sm S1 = 0.511 of S = 1.215; ¹⁴⁹Sm S1 = 0.40
     of S = 1.20.
3. **Mixed GDR sources, which causes leakage and a train/test shift.**
   - Most training nuclei use **experimental** GDR fits. These were fitted to the very
     photoneutron data being predicted (Carlos 1971/1974, Berman, Varlamov). This is target
     leakage.
   - The held-out ¹⁴⁹Sm, and ¹⁶²,¹⁶³Dy, use **systematics**. An unmeasured nucleus can only
     ever have systematics.
   - So the test condition differs from the training condition. For prediction, every nucleus
     should use one consistent, data-independent source: systematics or microscopic
     D1M+QRPA.
4. **Input data contain physically impossible values.**
   - Eight ¹³⁹La points lie below threshold (E < S<sub>n</sub> = 8.778 MeV), and some are
     non-zero.
   - There are duplicate energies with different cross sections, from several experiments
     merged without a dataset ID.
   - The I₀ column encodes parity as a sign (−3.5) and is used as a plain number.
   - The bookkeeping fields Nlow/Ntop/Ulow/Utop describe how the LD fit was done. They are not
     physics (as already noted in `data/danish_thoughts.md`).
5. **Different experiments are mixed without normalisation.**
   - Long-standing Livermore-vs-Saclay discrepancies in (γ,n)/(γ,2n) neutron-multiplicity
     sorting are well documented (Varlamov et al.). Both bremsstrahlung and quasi-monoenergetic
     (LCS, NewSUBARU) data appear.
   - In `exfortables/` on main, several lanthanide files are **partial (isomer- or
     level-specific)** cross sections, not total (γ,n): ¹⁵³Eu→¹⁵²Eu-M2, ¹⁶⁵Ho→¹⁶⁴Ho-G,
     ¹⁴²Nd→¹⁴¹Nd-M, ¹⁴⁴Sm→¹⁴³Sm-M, ¹⁵⁹Tb (γ,n-L0). These must never be mixed with total (γ,n).
6. **The p-process motivation is overstated.**
   - Stellar photodisintegration rates for heavy nuclei at p-process temperatures are dominated
     by thermally excited states. They are usually computed from the reverse (n,γ) rate via
     detailed balance (Rauscher et al., Rep. Prog. Phys. 76, 066201 (2013)).
   - Laboratory ground-state σ(γ,n) near threshold mainly constrains the E1 PSF (and LD),
     which then feeds those rates. It is not itself the stellar rate.
   - The framing should be "constrain PSF/LD inputs used for p-process rates", with the most
     weight on the threshold region.

**2.3 Errors and inaccuracies in the thesis text:**
- **BSFG formula (Eq. 1):** the exponent is wrong. It should be exp(2√(aU)), not
  exp(2√(2aU)). The prefactor √π/(12√(2π)σ) = 1/(12√2 σ) is fine.
- **CT formula (Eq. 2):** it should be ρ = (1/T)·exp((E<sub>x</sub> − E₀)/T). E₀ is missing.
- **CT description:** level density grows with *excitation* energy, not "projectile energy".
- **"Linear activation at the output layer ensures positive cross sections":** false. A
  linear output is unbounded. Positivity comes only indirectly, from the `log1p` target
  transform.
- **Learning-rate range:** the thesis says 0.1–0.3. The code uses 1e-4–1e-2.
- **Dropout:** it drops *units/activations*, not "connections".
- **The "Bayesian optimisation with early stopping" setup** monitors *training* loss (see
  §3). That is not model selection.
- **Figure 1 table:** "Thallium" should be Thulium (Tm). Nd-144 and Gd-154 appear twice.
  Radioactive isotopes (¹⁵⁹Gd, ¹⁶⁶,¹⁶⁷Ho, ¹⁷⁵Yb, ¹⁷⁷Lu) are listed as targets with (γ,n) data,
  which is implausible; they are probably product nuclei. The caption refers to red colouring
  that the table does not have.
- **Figure 7:** the x-axis ("Energy (MeV)", 0–17) appears to be the *point index*, not the
  energy. ¹⁴⁹Sm has exactly 17 points, with the maximum of 154.4 mb at index 17. This is why
  the NN seems to give non-zero σ at 1–5 MeV, below threshold.
- **Table 2 "Q<sub>n</sub> threshold" comparison:** it is not meaningful. The threshold is
  S<sub>n</sub> from mass tables, and Q<sub>n</sub> is itself an *input* feature.
- **"s-wave resonance spacing" and "average resonance spacing":** these are the same quantity
  (D₀), listed as two features.
- **TALYS comparison:** the TALYS-vs-NN comparison for ¹⁴⁹Sm cannot be reproduced. There is no
  Sm TALYS output on main.
- **Title mismatch:** the page header and title page carry different titles.

### 3. Is the deep-learning approach correct?

**Implementation bugs and flaws in `Training_Codes/train_ld_egsm.py`** (identical copy in
`src/nn_nuclear_xs/exploration/train_ld_egsm.py`):
1. **Hyper-parameters are tuned on training loss.**
   `kt.BayesianOptimization(objective="loss")` and `EarlyStopping(monitor="loss")` are used, and
   there is no validation split. The tuner therefore selects the most over-fitted model, and
   early stopping has no regularising effect.
2. **There is a single test nucleus and a single seed, with no uncertainty estimate.**
   - The RMSE differences in Table 1 (11.2 / 16.0 / 16.9 mb) have no error bars, so they are
     not statistically supported.
   - ¹⁴⁸Sm, ¹⁵⁰Sm and ¹⁵²Sm, from the *same experiment* (Filipescu 2014), are in training. The
     test is therefore an easy interpolation.
3. **The LD-model comparison is confounded.**
   - The EGSM network was trained on 10 nuclei (La, Ce, Nd, Sm). The BSFG and CT networks were
     trained on a *different* set of 8 nuclei (La, Ce, Sm, Dy) with different feature counts.
   - RMSE differences therefore cannot be attributed to the LD model.
4. **The effective sample size is the number of nuclei, not the number of points.**
   - EGSM: 343 points but only 10 nuclei, with 13 per-nucleus-constant features.
   - BSFG/CT: 128 points, 8 nuclei, 22 per-nucleus-constant features.
   - With more nucleus-level features than nuclei, those features act as a nucleus ID and the
     problem is under-determined. The network cannot separate "LD physics" from "which nucleus
     this is".
5. **The SHAP-based physics claims are not supported.**
   - The features are strongly collinear: Z, N, A, Z₂, N₂, Er, S, a and δW are all smooth
     functions of (Z,A). SHAP attributions spread arbitrarily among correlated features.
   - Ranking "residual proton number" above GDR energy shows identity encoding, not physics.
   - Group ablation or permutation under grouped CV is needed for any physics claim.
6. **There is no physical structure in the output.**
   - Nothing forces σ = 0 below S<sub>n</sub>, and nothing guarantees positivity.
   - The MSE on `log1p(σ)` treats a 1 mb error at threshold the same as near the peak. It also
     ignores the experimental uncertainties (dy).
7. **Training data cover mostly 6–13 MeV**, below the GDR peak (except ¹³⁹La). The model has
   never seen the GDR peak or the (γ,2n) region for most nuclei, so predictions there are
   extrapolation.
8. **Smaller issues:**
   - `beta2` is not scaled.
   - The results export builds a DataFrame from unsorted energies plus sorted predictions. This
     happens to be harmless only because the ¹⁴⁹Sm rows were already sorted (checked).
   - Absolute paths are hard-coded.
   - The `TkAgg` backend is hard-coded.
   - No seeds are set.
   - The xlsx/csv training tables were built by hand, with no generating script.

**Verdict:** the core idea of using physics-model parameters as NN inputs is reasonable and
publishable *if done correctly*. As implemented, the results do not support either headline
claim: that the NN learned LD physics, or that EGSM is the best LD model. The pure point-wise
black-box NN on about 10 nuclei is not the right tool for either question.

### 4. Recommended approach (correct and better)

**4.1 Model formulation, in order of preference:**
1. **Physics-baseline + learned residual (primary).**
   - Predict σ(E) = σ<sub>TALYS</sub>(E; model choice) · exp(g<sub>θ</sub>(x, E)). The network
     g learns the log-ratio of data to TALYS.
   - Advantages:
     - Positivity and the S<sub>n</sub> threshold are automatic.
     - Extrapolation falls back to physics.
     - The residuals are directly interpretable as model deficiencies.
   - Run TALYS (open source, already compiled on main) for every training and target nucleus.
     TENDL photonuclear sub-library data is a fallback baseline.
2. **Parametric-output network (secondary or alternative).**
   - The network predicts per-nucleus physics parameters: two-component SMLO
     (E<sub>r</sub>, Γ, σ<sub>r</sub>) and, optionally, a near-threshold branching correction.
   - σ(E) is then assembled analytically: σ<sub>abs</sub>·P<sub>n</sub>(E), with
     P<sub>n</sub> = 0 below S<sub>n</sub>.
   - The TRK sum rule can be added as a soft constraint.
   - This turns the problem into about 6 outputs per nucleus rather than a free curve, and
     gives physically meaningful outputs.
3. **The point-wise black-box NN (the thesis approach)** should be kept only as a baseline for
   comparison.

**4.2 Answering "which LD model is best" correctly:**
- Run TALYS for each lanthanide with `ldmodel 1–6`, holding everything else fixed (same PSF;
  no `legacy` switch on only one run).
- Compute χ²/N against EXFOR, separately in a near-threshold window (S<sub>n</sub> to
  S<sub>n</sub>+3 MeV) and a GDR window.
- Optionally, train the residual model above on each baseline and compare out-of-sample error
  across the *same* nuclei, *same* folds and multiple seeds, with error bars.

**4.3 Data and feature design:**
- **Training set.** Train globally (for example A ≳ 90, or all nuclei with reliable data) and
  evaluate on lanthanides. Lanthanides alone are too few. Local EXFOR has photoneutron-type
  datasets for about 35 lanthanide targets, against the 10 used.
- **Prefer evaluated, reaction-separated data:**
  - IAEA Photonuclear Data Library 2019 (Kawano et al., NDS 163, 109 (2020)).
  - Varlamov et al. evaluations.
  - Otherwise, include a per-dataset normalisation nuisance parameter and the experimental
    uncertainties in the loss.
- **Keep the quantities separate.** Distinguish (G,N), (G,N)+(G,N+P), (G,SN), (G,ABS), and
  yields versus cross sections. Exclude partial (-M/-G/-L0) cross sections from total-(γ,n)
  targets.
- **Clean the data:**
  - Drop E < S<sub>n</sub> points (or force them to 0).
  - Keep the EXFOR subentry ID, dy, and measurement type for every point.
- **Features per nucleus**, with explicit roles for the **target (A)** and **residual (A−1)**:
  - Z, N, A, odd/even flags.
  - S<sub>n</sub>, S<sub>2n</sub>, S<sub>p</sub> (from AME2020).
  - Energy features: E, E−S<sub>n</sub>, E−S<sub>2n</sub>.
  - β₂ (experimental, else FRDM2012).
  - Shell correction and pairing.
  - GDR from a **consistent systematics/microscopic source with both components**.
  - LD as *energy-dependent physics quantities*, e.g. log ρ<sub>A−1</sub>(E−S<sub>n</sub>) and
    log ρ<sub>A</sub>(E) from each model, rather than raw fit parameters.
- **Features to drop:** Nlow, Ntop, Ulow, Utop, and raw I₀. If D₀ is used, take log D₀.
- **Model size.** Keep models small and strongly regularised. Gaussian processes or deep
  ensembles also give uncertainty.

**4.4 Validation protocol:**
- **Cross-validation.** Use GroupKFold / leave-one-nucleus-out. Additionally use
  leave-one-element-out (the honest test for "unmeasured isotopes") and leave-one-experiment-out.
- **Hyper-parameter optimisation.** Use nested CV, with the objective being *validation* loss.
  Set seeds and run at least 5 seeds or an ensemble.
- **Baselines to compare against:**
  - Default TALYS.
  - TALYS with each `ldmodel`.
  - Analytic SMLO × threshold step.
  - The thesis-style black-box NN.
- **Metrics:**
  - χ²/N using dy.
  - RMS of log(σ<sub>pred</sub>/σ<sub>exp</sub>).
  - Report each metric per energy window (threshold, rising flank, peak, above S<sub>2n</sub>)
    and per nucleus.
  - Check that the uncertainty coverage is calibrated.
- **Interpretation.** Use grouped feature ablation or permutation importance under CV instead of
  raw SHAP on correlated features.

### 5. Data availability

| Need | Status | Best / standard source |
|---|---|---|
| Experimental σ(γ,n) | **Available locally:** full EXFOR master file `data/other_data/exfor-2025.txt` (26 821 entries, 2.2 GB). Parsed subset on main in `exfortables/` (incomplete for lanthanides: about 55 files vs about 35 targets in EXFOR). | EXFOR via IAEA-NDS `exfor_json` / `exfortables_py` (pre-parsed, so we avoid writing our own EXFOR parser) |
| Evaluated photoneutron data (consistent, reaction-separated) | **Missing** | IAEA Photonuclear Data Library 2019 (https://www-nds.iaea.org/photonuclear/); Varlamov et al. evaluations (CDFE, MSU) |
| Masses, S<sub>n</sub>, S<sub>2n</sub>, S<sub>p</sub> | **Available**: AME2020 (`data/other_data/*.mas20.txt`, `RIPL-4/masses/mass-ame20.dat`), NUBASE2020 (spins, parities, half-lives, abundances) | AME2020 (Wang et al., CPC 45, 030003 (2021)); NUBASE2020 |
| GDR / PSF parameters | **Available**: RIPL-4 `gamma/` (experimental fits, exp+systematics SLO/SMLO, D1M+QRPA tables) and the PSF-atlas zip in `data/` | Plujko et al., ADNDT 123–124 (2018); Goriely et al., EPJA 55, 172 (2019) |
| LD parameters: BSFG, CT | **Available** only as RIPL-3 files in `data/` (not part of the RIPL-4 GitHub release) | RIPL-3 densities segment |
| LD parameters: EGSM | **Available** in `data/` (RIPL-3) and RIPL-4 `densities/total/level-densities-egsm*.dat` (RIPL-4 version adds a_sys and ratio) | RIPL-4 |
| Microscopic LD tables (HFB+combinatorial) | **Available**: RIPL-4 `densities/total/` (bskg3-comb, bsk14-comb, …) | RIPL-4 |
| Deformation β₂, shell corrections | **Available**: RIPL-4 `masses/gs-deformations-exp.dat`, `masses/mass-frdm12.dat`, `densities/shellcor-ms.dat` | Raman/Pritychenko (experimental); FRDM2012 (Möller et al., ADNDT 109–110 (2016)) |
| Discrete levels | **Available**: RIPL-4 `levels/` | RIPL-4 (ENSDF 2025) |
| Neutron resonance D₀, ⟨Γ<sub>γ</sub>⟩ | **Available**: RIPL-4 `resonances/` | RIPL-4 |
| Physics baseline σ<sub>TALYS</sub> | **Partial**: TALYS runs on main for some La/Ce/Nd and other nuclei, with hard-coded paths; **no Sm, Eu, Gd, Dy, Ho, Er, Tm, Yb, Lu** | TALYS 2.x (run ourselves, scripted); TENDL-2023 photonuclear sub-library as a fallback |

Summary: apart from the evaluated IAEA-2019 photonuclear library (recommended) and systematic
TALYS baselines (to be generated), **all required data is available locally**.

### 6. What needs doing in `feature/danish-setup-01`

**State of this branch today:**
- Logging and config scaffolding are in place.
- There are two overlapping Fortran-to-CSV converters.
- GDR extraction exists.
- `exploration/` holds a verbatim copy of the thesis training script.
- `uv run pytest` **fails at collection**: `test_fortran_dat_to_csv.py` imports
  `fortran_dat_to_csv` as a top-level module.
- `ruff check` reports 210 findings.

**6.1 Packaging and reproducibility (do first):**
- [ ] `riplpy` is a uv *workspace member* at `RIPL-4/RIPLpy`, but `RIPL-4/` is git-ignored, so
      `uv sync` fails on a fresh clone. Pin it as a git dependency at a fixed commit, or add
      RIPL-4 as a git submodule.
- [ ] Move `pytest-cov` to dev dependencies.
- [ ] Add numpy, pandas (or polars) + pyarrow, scipy, scikit-learn, torch, matplotlib, and
      pandera (schema checks). Add optuna if HPO is needed.
- [ ] Fix the console script `nn_nuclear_xs:main`. The package `__init__` defines no `main`.
- [ ] Data provenance: write `data/README.md` (source URL, version or date, licence) and a
      `data/manifest.sha256` of every raw input. Treat the `data/raw → data/interim →
      data/processed` stages as immutable and regenerable from code. Large files (EXFOR 2.2 GB)
      stay out of git; optionally use DVC.
- [ ] Each run writes `runs/<timestamp>/` containing the resolved config, git hash, data
      checksums, seed(s), metrics and plots.

**6.2 Code structure** (suggested layout under `src/nn_nuclear_xs/`):
- `sources/`: one loader per source returning typed DataFrames.
  - `ripl.py`: via riplpy where possible; RIPL-3 BSFG/CT via the generic Fortran parser.
  - `ame.py`: AME2020/NUBASE.
  - `exfor.py`: from `exfor_json`/`exfortables_py`, keeping subentry ID, dy and quantity code.
  - `talys.py`: generate inputs, run, and parse outputs, with no absolute paths.
- `physics/`: pure, unit-tested functions.
  - Separation energies and thresholds.
  - SLO/SMLO σ<sub>abs</sub> (one and two components).
  - TRK sum rule.
  - BSFG/CT/EGSM ρ(E) evaluators.
  - Helpers for target (A) vs residual (A−1) roles.
- `features/`: builds the nucleus-level feature table keyed by (Z, A), with explicit `target_*`
  and `residual_*` columns, and joins it to the point-wise data.
- `datasets/`: cleaning and assembly.
  - Threshold filter, de-duplication, and partial-cross-section exclusion.
  - Quantity separation.
  - Output: a single versioned Parquet table.
- `models/`: the baselines (TALYS, analytic SMLO), the residual-on-TALYS model, the
  parametric-output model, and the black-box NN baseline. Use deep ensembles for uncertainty.
- `training/` and `evaluation/`:
  - Grouped and nested CV splitters (by nucleus, element, experiment).
  - Seeded training loop.
  - Metrics per energy window.
  - Standard plots: σ vs E with data error bars and a TALYS overlay, plus residual maps.
- `config/`: replace the plain classes with typed, validated configs (pydantic or frozen
  dataclasses) loaded from per-experiment TOML/YAML. Avoid side effects at import time
  (`cfg = AppConfig()` currently creates `logs/` on import; `misc.py` calls `riplpy.set_path`
  on import).
- `main.py`/CLI: use sub-commands (`data`, `talys`, `features`, `train`, `evaluate`). Do not
  swallow exceptions: the current `except Exception` makes failures exit with status 0.
- Delete `data_handler/fortran_to_csv.py`. It duplicates the more general and better-tested
  `fortran_dat_to_csv.py`, which also handles the BSFG/CT/EGSM formats in config.

**6.3 Tests and quality gates:**
- [ ] Fix the test import paths so the suite runs.
- [ ] Physics tests:
  - S<sub>n</sub> from AME matches RIPL B<sub>n</sub>.
  - The SMLO implementation reproduces the RIPL-4 tabulated `smlo_E1` values.
  - TRK integral sanity check.
  - Two-component GDR handled for deformed nuclei.
- [ ] Data-integrity tests:
  - No non-zero σ below S<sub>n</sub>.
  - No partial cross sections in the total-(γ,n) target.
  - Units are consistent (D₀ is in eV in RIPL-3 BSFG/CT but keV in EGSM).
  - Every point has a dataset ID.
- [ ] Golden-file tests for each RIPL/AME parser, plus a smoke test that trains on a tiny
      fixture.
- [ ] CI (ruff + pytest) on push. Clean up the ruff findings, or scope ruff's `ALL` sensibly
      for `exploration/`.

**6.4 Scientific work items (in order):**
1. Build the clean EXFOR photoneutron table for A ≳ 90, with lanthanides flagged. Audit the
   lanthanide coverage against `data/other_data/exfor-2025.txt`.
2. Obtain IAEA Photonuclear 2019 and compare it with the raw EXFOR data. Decide on the training
   target (evaluated data vs raw data with normalisation nuisance parameters).
3. Script TALYS 2.x runs for all target nuclei × `ldmodel 1–6`, with a consistent PSF setting.
   Store the parsed outputs. This also answers the LD-model question directly (§4.2).
4. Build the feature table (§4.3) with target/residual roles and consistent GDR systematics.
5. Implement the baselines and the residual model. Run grouped CV, then the leave-one-element-out
   test on lanthanides.
6. Run ablations (with vs without LD features, PSF features, and each LD model) with multiple
   seeds and error bars. Only then make physics claims.
7. Write up, correcting the thesis errors listed in §2.3 and §3.

## BB-NN Data Phase (2026-11-24)

This phase rebuilds the data for the point-wise black-box network of the thesis ("BB-NN"),
correcting the physics, data and leakage problems found in the review above. The deep
learning itself comes later. All numbers below come from `data/processed/reports/` and can
be regenerated with `nnxs all`.

### What the BB-NN learns, and from what

- **Target:** σ(γ,n)(E_γ) of a target nucleus (Z, A), in mb. Use the source-normalised
  `sigma_norm_mb`, and `d_sigma_norm_mb` for weighting.
- **One row per measured point:** `data/processed/bbnn_points.parquet`.
- **Prediction set:** `data/processed/targets.parquet` lists every stable or measured target
  in scope. 16 stable lanthanides have no usable (γ,n) cross section:
  La-138, Ce-138, Gd-155, Gd-157, Dy-156, Dy-158, Dy-160, Dy-161, Dy-164, Er-162, Er-164,
  Er-167, Er-168, Er-170, Yb-168, Lu-176. Some of these have only bremsstrahlung
  *flux-averaged* activation values (Vagena, Bholane), which are not σ(E).

**Input features** (`features.bbnn.feature_columns()`, 67 columns; provenance is recorded in
`NUCLIDE_FEATURE_GROUPS` / `POINT_FEATURE_GROUPS`):

| Group | Columns (each `target_*` and `residual_*` unless noted) | Source | Independent of the nucleus' photonuclear data |
|---|---|---|---|
| identity | Z, N, A, odd-Z, odd-N | – | yes |
| thresholds | S_n, S_2n, S_p | AME2020 | yes |
| deformation | β₂, β₄, E_mic (FRDM2012); β₂ (deflib) | FRDM2012, RIPL deflib | yes |
| GDR, **both components** | E₁, Γ₁, S₁, σ₁, E₂, Γ₂, S₂, σ₂ (spherical nuclei: S₂ = 0); deflib-β and FRDM-β variants | SMLO systematics (Plujko 2018) | yes, for every nucleus, including those with experimental fits |
| level density, per nucleus | log ρ(S_n), log ρ(5 MeV), log N(2 MeV) | BSkG3 + combinatorial (microscopic) | yes |
| kinematics (point) | E, E−S_n, E−S_2n, E−S_p | – | yes |
| photoabsorption (point) | σ_abs(E): SMLO-sys (deflib), SMLO-sys (FRDM), D1M+QRPA | RIPL-4 | yes |
| level density (point) | log ρ_A(E) (γ competition); log ρ_{A−1}(E−S_n) and log N_{A−1}(E−S_n) (open neutron phase space) | BSkG3 + combinatorial | yes |
| *opt-in:* fitted LD | EGSM a, a_sys, δW; BSFG ã, δW, Δ; CT T, E₀, E_match; log D₀ | RIPL-4 EGSM, RIPL-3 BSFG/CT | not fitted to photonuclear data, but available for only ~50% of points (target 46%, residual 51%); `feature_columns(include_fitted_ld=True)` |

**Corrections relative to the thesis:**
- LD properties of the **residual** (A−1) nucleus are now included next to the target's.
- Both GDR components are used.
- GDR parameters come from one data-independent source for every nucleus, so there is no
  leakage and no train/test mismatch.
- Fit bookkeeping (Nlow, Ntop, Ulow, Utop) and the parity-signed I₀ are gone.

### Which GDR source: systematics or microscopic D1M+QRPA?

`exploration/gdr_source_comparison.py` compares each candidate σ_abs(E) with the
source-normalised data in the window S_n + 1 MeV ≤ E ≤ S_2n − 0.5 MeV, where
σ(γ,n) ≈ σ_abs. The statistic is the per-nucleus RMS of ln(model/data), summarised over
nuclei:

| σ_abs source | 27 lanthanides: median RMS / bias | 84 nuclei: median RMS / bias |
|---|---|---|
| **SMLO systematics + deflib β** | **0.213 / −1%** | **0.205 / −5%** |
| SMLO systematics + FRDM2012 β | 0.219 / −5% | 0.208 / −3% |
| D1M+QRPA (microscopic) | 0.255 / +10% | 0.222 / +14% |
| *experimental fits (leaky, reference only)* | 0.164 / +4% | 0.194 / +4% |

**Decision:** SMLO systematics with deflib deformation is the primary GDR description. It is
the most accurate data-independent option, nearly unbiased, and its formulas are
cross-checked against all 8,845 RIPL systematics rows.

D1M+QRPA is kept as a complementary feature: its scatter is comparable, its +10–14% bias is
global (learnable), and its errors differ in kind.

The leaky experimental fits are only modestly better (0.16–0.19). So a data-independent GDR
costs little accuracy, while making predictions for unmeasured nuclei consistent with
training. The final choice of feature set should be made by ablation under
leave-nucleus-out cross-validation in the deep-learning phase.

### Experimental data: what is kept and why

The source is EXFOR via `exfor_json`, not `exfortables_py`. `exfortables_py` omits the summed
`((G,N)+(G,N+P))` subentries, which hold the Saclay/Livermore (γ,1n) data, and it misses
~19% of the relevant entries. It is still used, as an independent validation.

From 63,643 extracted photoneutron points for 40 ≤ Z ≤ 83, **14,561 points in 333 data sets
(119 experiments) on 107 targets, 39 of them lanthanides**, are kept (the thesis had 10
lanthanides):

| Rule (`DropReason`) | Points | Why |
|---|---|---|
| neutron-yield (γ,xn)/(γ,sn) above S_2n − 1 MeV | 18,090 | yields equal σ(γ,n) only where (γ,2n) is closed |
| evaluated (SF9=EVAL, or DERIV described as evaluation) | 14,078 | model-dependent (e.g. Varlamov evaluations) |
| (γ,2n) | 9,066 | only used for the multiplicity checks |
| same measurement in another quantity | 6,662 | below S_2n an experiment's (γ,1n)/(γ,sn)/(γ,xn) tables repeat the same data; kept once |
| below S_n | 555 | σ(γ,n) = 0 below threshold |
| above 30 MeV | 292 | out of scope |
| flux-averaged (SF8 = BRA, AV, SPA) or end-point energy only | 178 | not σ(E) |
| missing value | 41 | – |
| physically impossible | 120 | significantly negative σ (35); F1 = σ₁ₙ/σₓₙ > 1 (4); F2 = σ₂ₙ/σₓₙ > ½ (1); data set integral > 1.5 × TRK (9); data sets with > 10% impossible points (71) |
| *rejected before extraction* (`interim/exfor_reaction_census.parquet`) | – | partial cross sections (isomer/level-specific residual, SF5 branch), natural targets, ratios to other nuclides, non-SIG quantities |

**What counts as a total (γ,n) cross section:**
- (G,N) with no branch and no isomer/level-specific residual.
- The sum (G,N)+(G,N+P); (γ,np) is negligible for Z ≥ 40 below ~20 MeV.
- (G,X)0-NN-1 and (G,X)0-NN-1,UNW (i.e. (γ,xn)/(γ,sn)) below S_2n − 1 MeV.

`SF8=BRS` data given versus photon energy are cross sections *unfolded* from bremsstrahlung
yields (e.g. Penfold–Leiss). They are kept, with `source_class = BREMS`. This corrects the
review above: these unfolded data are what give Gd-152…158, Eu-151, Er-166 and Yb-170/176
any data at all.

**Flags** (kept, for the modelling phase to decide on):
- `flag_subthreshold_signal`: 67 data sets with significant σ below S_n, which suggests an
  energy-scale problem. Mostly old positron-annihilation data.
- `flag_nonpositive`
- `flag_uncertainty`: statistical-only or missing uncertainties.

**Source normalisation:** data-driven, at facility level, relative to laser-Compton (LCS)
data (quasi-monochromatic, absolute flux). For each overlap, the median ratio to the
interpolated LCS curve is taken. These are combined per experiment (EXFOR entry), then the
median over experiments gives the group factor. A group factor is applied only with
≥ 2 experiments and ≤ 15% standard error; otherwise the data stay `unnormalised` (8% of
points).

| Group | Experiments | Ratio to LCS | Factor applied |
|---|---|---|---|
| Livermore, positron annihilation | 9 | 0.965 | 1.037 ± 0.056 |
| Saclay, positron annihilation | 11 | 1.090 | 0.917 ± 0.073 |
| Moscow State Univ., bremsstrahlung (unfolded) | 10 | 1.255 | 0.797 ± 0.084 |
| Moscow (SGU), bremsstrahlung | 8 | 0.982 | 1.018 ± 0.068 |
| Illinois, tagged photons | 3 | 0.851 | 1.175 ± 0.007 |
| 3 further bremsstrahlung groups | 2–3 each | 0.92–1.18 | `normalisation_groups.csv` |

Livermore/Saclay ≈ 0.89 reproduces the long-known ~10% discrepancy between the two
laboratories.

### Verification

- **Independent cross-check:** every kept data set that also exists in IAEA `exfortables_py`
  (143 data sets) agrees point by point; the largest relative difference is 3.5 × 10⁻⁵
  (rounding). Command: `nnxs validate`.
- **Completeness against the full EXFOR master file:** all 1,073 relevant photoneutron
  subentries are either extracted or rejected with a reason. Command:
  `exploration/exfor_master_crosscheck.py`. The 2.2 GB master file is therefore not needed.
- **Physics checks:**
  - AME2020 separation energies are reproduced to < 3 keV (unit tests).
  - The SMLO systematics reproduce all 8,845 RIPL systematics rows.
  - The SMLO line shape reproduces the RIPL `smlo_E1` tables to 0.6%.
  - The SLO integral obeys the TRK sum rule.
  - S_n agrees with RIPL's B_n for > 90% of nuclei within 5 keV. The one large outlier,
    Ru-103 (RIPL 6.332 vs AME2020 6.232 MeV), is an outdated RIPL value.
- **Invariants enforced by pandera on every build:**
  - no point below S_n
  - neutron-yield data only below S_2n
  - no exact duplicates
  - every data-independent feature finite
- **Reproducibility:** pinned commits plus a SHA-256 lock; `uv.lock` with `exclude-newer`;
  rebuilds are byte-identical; `processed/manifest.json` records the configuration, code
  revision and source checksums.
- **Tests:** 72 (unit: physics, EXFOR parsing, selection rules, normalisation, features,
  schemas, lock file; integration: invariants of the built data). CI (started manually)
  runs them together with ruff and ty; see `.github/workflows/ci.yml`.

### TALYS

TALYS is **not needed** to build the BB-NN data: all physics inputs are precomputed from
RIPL. It provides:
- the comparison baseline (default TALYS, as in the thesis);
- the physics prior of the residual model (Phase 5);
- the level-density (LD) sensitivity study.

The decks and their checks were verified against the TALYS-2.2 manual **and** the source
code of the installed build ("December 18, 2025"); details are in
`src/nn_nuclear_xs/sources/talys.py` and `docs/references.md`.

**Workflow:**
1. `uv run nnxs talys-inputs` writes 1,071 decks to `talys_runs/<variant>/<Sym-A>/`, plus
   `variants.json` and `targets.csv`. The energy grid is 4–30 MeV in 0.25 MeV steps,
   plus 0.05 MeV steps from Sₙ to Sₙ + 2 MeV (where σ(γ,n) rises steeply).
2. `NNXS_TALYS=/path/to/talys uv run nnxs talys-run [--jobs 6] [--variants ...]`.
   - Each run uses ~1.2 GB of memory, so memory limits the number of parallel jobs.
   - Runs already complete for the current deck are skipped, so the command can be
     restarted.
   - Each run directory gets a `run.json` (exit status, time, deck checksum).
3. `uv run nnxs talys-check` checks every run and writes `talys_runs/run_status.csv`.
   This is needed because **TALYS exits with status 0 even when it stops with an error**.
   A run is ok only with the expected version line, no `TALYS-error` or range error, the
   "successful calculation" line, and one cross section per requested energy.
4. `uv run nnxs talys-parse` writes `data/processed/talys/`:
   - `talys_xs.parquet`: σ(γ,n), σ(γ,2n), σ(γ,np), σ(γ,γ′) and σ_abs per energy;
   - `talys_runs.parquet`: Q-values and the settings TALYS actually used;
   - `talys_defaults.parquet` and `talys_manifest.json` (file checksums).

   It also runs the physics checks (thresholds, Q = −Sₙ, channel sums, TRK, GDR peak) and
   writes `reports/talys_ld_sensitivity.csv`.

**Running the batch overnight (outside an interactive session):**
- **Before starting:** plug the laptop in and close memory-hungry programs. 6 parallel
  jobs need about 7.5 GB of free memory (check with `free -g`); use `--jobs 4` if less
  is free.
- **Start it** detached, so closing the terminal does not stop it, and keep the machine
  awake (`systemd-inhibit` works without root here; tested):

  ```bash
  cd /path/to/Neural_Network_Nuclear_CrossSection
  export NNXS_TALYS=$HOME/manual_installs/talys/talys/bin/talys
  nohup systemd-inhibit --what=sleep:idle --why="TALYS runs" \
    uv run nnxs talys-run --jobs 6 > talys_runs/run.log 2>&1 &
  ```

  The lid switch is not covered by `--what=sleep`. Keep the lid open, or set the lid
  action to "ignore" for the night. (With tmux installed, `tmux new -s talys "<command>"`
  works too.)
- **Progress:** `grep "TALYS progress" talys_runs/run.log | tail -1` shows the runs done
  and an estimate of the time left. Runs go in the order `default`, `global`,
  `global_ld*`, `ld*`.
- **Interrupted?** Run the same command again. Complete runs (with a `run.json` matching
  the deck) are skipped; interrupted ones are redone.
- **Afterwards:**

  ```bash
  uv run nnxs talys-check            # every run must be ok (exit status 0)
  uv run nnxs talys-parse            # data/processed/talys/ + physics checks + LD report
  uv run pytest tests/integration/test_talys_runs.py   # the Phase 1 data tests
  ```

**Variants:**

| Variant | Keywords | Targets | Purpose |
|---|---|---|---|
| `default` | – | all 178 | TALYS defaults; the thesis-style baseline. **Leaky** for measured nuclei (see below) |
| `global` | `psfglobal y` | all 178 | data-independent photon strength; the prior for the residual model |
| `ld2` … `ld7` | `ldmodel N` (+ `legacy y` for 3, 4, 6) | 55 lanthanides | each LD model with the default PSF. Not LD-only: the PSF width changes with `ldmodel` |
| `global_ld2` … `global_ld7` | `psfglobal y`, `ldmodel N` (+ `legacy y`) | 55 lanthanides | **clean LD-only comparison** against `global` |
| `global_ldglobal` | `psfglobal y`, `ldglobal y` | 55 lanthanides | LD parameters not tuned to D₀ or discrete levels |

`ld1` and `global_ld1` are not run because they are identical to `default` and `global`
(tested).

**What the documentation check found** (plan §R.2; each item has a test):
- **The 2026-11-29 ld3/ld4/ld6 runs never ran.** TALYS-2.2 stops without `legacy y` for
  `ldmodel` 3, 4 and 6 and still exits with status 0; all 165 outputs held only the error.
  `legacy y` changes nothing else (tested: identical cross sections).
- **Default TALYS is leaky.** With `psfglobal n` it uses experimental GDR parameters and the
  tuned `smlo2019` E1 tables. These differ from the global tables **exactly for the 85
  targets that have an experimental GDR fit in RIPL**, and only for them.
- **The default PSF also depends on `ldmodel`.** `psfglobal n` stretches the tabulated E1
  strength by a factor that depends on `ldmodel` (and `colenhance`).
- **`psfglobal y` is data-independent.** It uses `smlo2019global`, which equals our own
  SMLO-systematics σ_abs (deflib deformation) for all 178 targets, to within 0.5 %.
- **The manual is wrong in places for this build:**
  - the default is `strength 9`, not 8;
  - `ldmodelCN 7` is accepted;
  - `ldmodel 8` is rejected (range 1–7).
- **`ldmodel 3` + `colenhance n` is consistent, but it is not the EGSM** (revised
  2026-12-08). Its default is `n` without fission, and TALYS keeps separate GSM parameter
  sets fitted with and without explicit collective enhancement, so the `global_ld3` runs
  stand. The RIPL/EMPIRE EGSM used by the thesis features, however, has *explicit*
  K_rot·K_vib with the liquid-drop K_vib. Its TALYS analogue is `ldmodel 3` +
  `colenhance y` + `kvibmodel 1`: the variant `global_egsm`, with three companion
  variants (plan §1.0a). They are set up but not yet run. EMPIRE (native EGSM) was
  considered and is kept as an optional cross-check only.

### Status of the checklist in §6 of the review

Done:
- packaging (`riplpy` from PyPI, dev dependencies, console script, `exclude-newer`)
- data provenance and the lock file
- run manifest
- the code structure of §6.2 for the data stages (`sources`, `physics`, `datasets`,
  `features`, CLI, typed config without import side effects, exceptions → exit code 1)
- removal of the Fortran parsers and their tests
- §6.3 physics, data-integrity and golden tests, and CI
- §6.4 items 1, 2 (the evaluated library is deliberately excluded, see Data Provenance)
  and 4

Done later (this list was written before the modelling phases):
- the models, grouped CV, baselines and ablations (§4.1, §4.4, §6.4 items 5–6): Phases 2–5
- the flags and the BREMS data: BREMS kept and weighted like other data sets (see "Known
  limitations"); flagged data tested as an ablation in Phase 3
- running TALYS: Phase 1, all 1,291 runs ok.

## Phase 0: Logging and Foundations (2026-12-07)

Phase 0 of `docs/llm-plan.md` adds logging, comments, tooling and test infrastructure. It
does not change any data.

**What changed:**
- **Logging** in every module: stages with start, end, elapsed time and peak memory; counts
  in and out; every drop reason with its count; every normalisation decision; SUCCESS
  records for passed schema checks.
  - Levels are set with `-v`/`-q`/`--log-level`, per-module filters, or `NNXS_LOG_*`.
  - There is a JSON-lines option, and importing a module has no side effects.
  - Guide: `docs/logging.md`.
- **Comments.** The open `danish doubt` questions about physics and data are answered in
  place, and each answer was checked against the pinned files:
  - GDR coefficients and the Danos–Okamoto splitting, with references;
  - why there are two RIPL GDR files: the experimental file has 163 fits with
    uncertainties, fit ranges and references, against 135 rows in the combined table;
  - parity-summed level densities;
  - the 30 MeV limit (it removes 292 points).

  Refactoring questions (moving constants and paths to `config/`) are deferred to the
  Phase 6 clean-up.
- **`build()`** is split into one function per stage.
- **Dependencies** for the modelling phases: torch (CPU-only wheels), scikit-learn, scipy,
  optuna, matplotlib. `utils/seeding.py` makes training bit-reproducible.
- **ty** is a pinned dev dependency with strict rules (`[tool.ty]` in `pyproject.toml`;
  warnings fail, and the possibly-unbound, division-by-zero and missing-type-argument rules
  are switched on). CI runs it through `uv run ty check`.

**Verification:**
- `nnxs build` gives tables and reports that are **byte-identical** to the build before the
  change: 14 output files compared by SHA-256, and a from-scratch build of the old and new
  code in separate directories. Only the build time in `manifest.json` differs.
- **Logging overhead** of a full build at the default levels: +1 % (9.20 s against 9.12 s,
  minimum of 3 runs, repeated twice). TRACE is opt-in and about 5× slower.
- **Tests:** 132 pass (72 before), and line+branch coverage is 85 % (68 % before). New tests:
  - level parsing and CLI/environment precedence;
  - sinks, filters, JSON and context;
  - no side effects at import (checked in a subprocess);
  - idempotent set-up, failure path and exit codes;
  - bit-identical PyTorch training with a fixed seed;
  - a full rebuild into a temporary directory that checks the stage logs, that the logged
    counts equal the manifest, that the drop-reason counts add up, that there are no
    warnings, and that the tables are byte-identical to `data/processed`.
- `ruff check`, `ruff format --check` and `ty check` are clean on `src`, `tests` and
  `main.py`.

## Phase 2: Modelling Infrastructure (2026-12-08)

Everything the models share, so that every model is trained and judged the same way
(details and the gate evidence: `docs/llm-plan.md` §2.6):
- **Training table** (`models/data.py`):
  - named feature sets (`core`, `core+micro`, `core+fitted_ld`; the leaky
    experimental-GDR set is refused unless explicitly allowed);
  - named point filters;
  - nucleus/element/experiment keys;
  - data-independent energy windows (W1 threshold, W2 flank, W3 peak, W4 above S₂ₙ);
  - the total uncertainty. `d_sigma_norm_mb` already includes the normalisation-factor
    uncertainty, so it is not added again.
- **Splits that hold out whole nuclei** (`models/splits.py`): nucleus k-fold (lanthanides
  spread evenly), leave-one-element-out (14 lanthanide elements), leave-one-experiment-out,
  the thesis split (Sm-149), and inner folds for tuning. The scaler is fitted on training
  rows only.
- **Normalisation leakage found and fixed.** The facility normalisation factors were
  computed with all nuclei. Removing one k-fold fold's nuclei moves applied factors by up
  to 16 %, in every fold (`nnxs normalisation-check`,
  `reports/normalisation_fold_leakage.csv`). Every run therefore renormalises the targets
  per fold (`fold_normalisation = true`, the default).
- **Metrics per nucleus and window, statistics over nuclei:** χ²/N, ln-RMS and ln-bias;
  bootstrap intervals over nuclei; paired model comparison (bootstrap + Wilcoxon). The
  metric code reproduces the independent `gdr_source_comparison` statistic for every
  nucleus.
- **Runs** (`nnxs train configs/*.toml`, `nnxs evaluate`): validated configs and
  out-of-fold predictions. Each run records its metrics, plots (energy on the x-axis) and
  provenance (git commit, data checksums, seeds, package versions, full log).
- **First baseline** (`configs/baseline_smlo_sys.toml`: σ(γ,n) = SMLO-systematics σ_abs),
  median ln-RMS over nuclei: threshold 0.30, flank 0.15, peak 0.18, above S₂ₙ 0.81. It is
  good where σ(γ,n) ≈ σ_abs and fails where (γ,2n) competes. This is the reference for
  Phase 3.

## Phase 3: BB-NN (results, 2026-12-08)

The corrected point-wise network (`models/nn.py`), its nested tuning (`models/hpo.py`),
a gradient-boosted-trees baseline (`models/gbt.py`), the physics baselines and the
thesis replica were cross-validated on held-out nuclei: nucleus 5-fold, element-out and
experiment-out, 5 seeds each (`scripts/phase3_runs.sh`). Full tables with paired tests:
`reports/bbnn_cv.md`. Checks of the final predictions: `reports/bbnn_predict_checks.md`.
Plan record: `docs/llm-plan.md` §3.4.

**Results** (median ln-RMS over held-out nuclei, 95 % CI; "better/worse" = paired
bootstrap over nuclei against `bbnn_core`, CI of the difference excludes 0):

| Model | W1 threshold | W2 flank | W3 peak | W4 above S₂ₙ |
|---|---|---|---|---|
| BB-NN (`bbnn_core`, k-fold) | 0.31 [0.26, 0.33] | 0.16 [0.14, 0.20] | 0.18 [0.16, 0.20] | 0.58 [0.45, 0.65] |
| Trees (`gbt_core`) | 0.28, n.s. | 0.17, better | 0.16, better | 0.56, better |
| SMLO-sys σ_abs (no fit) | 0.31, n.s. | 0.15, better | 0.19, n.s. | 0.82, n.s. |
| TALYS `global` (no fit) | 0.28, n.s. | 0.14, better | 0.19, n.s. | 0.89, n.s. |

- **Below S₂ₙ the BB-NN is not better than zero-parameter physics.** The SMLO
  systematics and TALYS `global` (both data-independent) are as good in W1, as good in W3
  (better in experiment-out) and significantly better in W2, in all three schemes.
- **Above S₂ₙ the BB-NN is better than the physics baselines when whole elements or
  experiments are held out**: in W4 the baselines are worse by +0.22 to +0.33 in ln-RMS
  (element-out and experiment-out).
  In nucleus k-fold the W4 difference is not significant. Part of the baselines' W4 error
  is a data issue, not physics (next point).
- **TALYS above S₂ₙ (D19).** TALYS reproduces the measured total neutron yield σ(γ,xn)
  to within ~20 %, but its σ(γ,1n) falls far below the data (ln −1.0 to −2.3 at 2–20 MeV
  above S₂ₙ) and its σ(γ,2n) is 20–35 % high: a 1n/2n *sharing* difference. The data
  there are almost all Livermore/Saclay positron-annihilation measurements, whose
  multiplicity sorting is known to move 2n events into 1n. No claim about TALYS above S₂ₙ
  is made until sorting-free data settle it.
- **Gradient-boosted trees match or beat the network**: better in W2 and W3 in nucleus
  k-fold and experiment-out (and in W4 in k-fold), tied in element-out.
- **Ablations** (one change each, nucleus k-fold): removing the point-wise level-density
  features makes W1 slightly worse (+0.011); removing the GDR systematics slightly
  improves W3 (−0.011; σ_abs carries that information); adding the D0-fitted LD parameters makes W1 worse
  (+0.06, covered subset). Caveat: `bbnn_core` fails badly above S₂ₙ for ~8 non-lanthanide
  nuclei (e.g. Pb-207, Mo-92), which every ablation avoids; this makes every ablation look
  "better" in W4 by the *mean* paired difference, while the *median* difference is ~0.
  W4 ablation verdicts are therefore not interpreted.
- **TALYS LD models** (lanthanides, `psfglobal y`; σ_abs is the same to within 0.3 %
  in W1, see D20): in W1, where LD should matter, ldmodel 1 (CTM) is as good as or better
  than all others. Above S₂ₙ, ld6 (Gogny-HFB) is clearly better (−0.17), ld3 (GSM) worse
  (+0.12). The proper LD study is Phase 5.3.
- **EGSM-like TALYS** (`ldmodel 3` + `colenhance y` + `kvibmodel 1`, plan §1.0a) beats the
  effective GSM (`ldmodel 3`): W1 −0.016, above S₂ₙ −0.14. The vibrational enhancement
  matters: with TALYS's default Bose-gas K_vib, W1 is *worse* (+0.035). Explicit
  enhancement also improves ldmodel 1 (W1 −0.012). Against plain ldmodel 1 the EGSM-like
  variant ties in W1 and is slightly better overall (−0.015).
- **Thesis replica.** With Sm-149 held out, the thesis set-up with the leaky
  experimental-GDR feature scores 0.57 in W1 against 1.18 without it; over 5 folds of the
  thesis's 10 nuclei the gap shrinks (0.54 vs 0.58). The thesis's Sm-149 result depended
  on that leak and on one held-out nucleus.
- **Final predictions** (5-seed ensemble, 55 lanthanides): all pass TRK, peak-position,
  finiteness and positivity checks; 4 high-Sₙ even-even nuclei exceed the 10 % threshold
  bound as TALYS nearly does (physics), and 4 odd-A nuclei sit 10–20 % above their even
  neighbours (mostly a network effect; see the checks report).

**Which nuclei are used:**
- The corrected BB-NN trains on every measured nucleus in the built data (107 targets,
  Z = 40–83), not on the thesis's 10. The thesis's 10 (`point_filter = "thesis_nuclei"`)
  are used only for the diagnostic replica.
- To narrow the set, set `z_min`/`z_max` in a run config's `[data]` table (e.g. 57 and
  71 for lanthanides only).
- To widen it, change `Scope` in `src/nn_nuclear_xs/config/data.py` and rebuild
  (`nnxs fetch && nnxs build`). The current limits are physics choices: below Z ≈ 40,
  (γ,p) competes with (γ,n); above Z = 83, photofission does.

**GPU:** the networks take `device = "cpu" | "cuda" | "auto"` (`[model.params]`).
- The project installs CPU-only PyTorch (`[tool.uv.sources]` in `pyproject.toml`). To
  try a GPU, point `torch` at a CUDA index instead (e.g.
  `https://download.pytorch.org/whl/cu124`), run `uv sync`, and set `device = "cuda"`.
- For these small, full-batch networks a GPU is expected to help little. This is not yet
  measured; the trial install timed out. Parallel CPU folds (`--jobs`) are the default.
- GPU results are not bit-identical to CPU results.

## Phase 4 runs: local or on GitHub Actions

Three equivalent ways to run the remaining Phase 4 stages (`element`, `experiment`,
`compare`, `nuts`, `nested`, `predict`); all give the same run directories:

1. **Locally, as before:** `scripts/phase4_runs.sh <stage> ...` (4 workers by default,
   `JOBS=N` to change; keep the thermal guard running).
2. **Locally, in shards:** `uv run python scripts/ci_phase4.py run-local --mode full
   --stages element,compare --jobs 4 --runs runs` (each run is split into shards of whole
   folds, then merged with `nnxs merge-shards`; useful to spread work over machines).
3. **GitHub Actions** (`.github/workflows/phase4.yml`, **manual trigger only**):
   `gh workflow run phase4.yml --ref <branch> -f mode=trial` first (tiny models, seed 1,
   all folds: checks data, shards, artifacts, merging and the report in minutes), then
   `-f mode=full`. Up to 20 runners in parallel; each shard is one job (68 jobs for the
   default stages). The merged runs come back as the artifact `phase4-runs`:
   `gh run download <run-id> -n phase4-runs -D runs/`, then `uv run nnxs uq-report`.
   Notes: `workflow_dispatch` needs the workflow file on the default branch; the full mode
   needs a public repository (free ~4-vCPU runners, no minute limit); never unpack a
   *trial* artifact into `runs/` (its runs carry the real names).

Building blocks: `nnxs train ... --shard I/N` fits every N-th outer fold from I and writes a
shard run; `nnxs merge-shards <dir> [--partial]` checks a complete set (all folds once,
same code commit and data) and writes the ordinary run, identical to the unsharded one
(`scripts/ci_phase4.py selftest`, `test_shards_merge_to_the_unsharded_run`). CI builds the
data once, checks that its contents equal the local build (`ci_phase4.py check-data`:
exact for non-float columns, relative 1e-9 for floats, since another CPU can differ in the
last bits), and gives every job that same build.

## Phase 4: uncertainty quantification (results, 2026-12-09)

Report: `reports/uq_calibration.md` (`uv run nnxs uq-report`); accuracy against `bbnn_core`:
`reports/uq_accuracy_vs_bbnn_core.csv`; plan §4.4; PDF record `docs/report/` (local).

- **Method:** a 10-member deep ensemble of heteroscedastic BB-NNs (bootstrap over nuclei) with a
  per-data-set normalisation factor. **No Bayesian network is adopted:** MC-dropout and
  last-layer Laplace are worse on held-out NLL (+0.04); NUTS on a 2×32 network converges
  (R̂ ≤ 1.0065, no divergences) but is far worse (ΔNLL +0.52).
- **Accuracy:** better than the single tuned network in every window (k-fold; significant in
  W3 and W4, where the Phase 3 heavy tail disappears: mean Δ ln-RMS −0.33).
- **Calibration (nucleus level):** 95 % intervals calibrated in every split (0.957–0.966);
  68 % intervals over-cover in k-fold (0.765) and experiment-out (0.735, 5 seeds), nominal in
  element-out (0.685). Quantile recalibration fitted on out-of-bag predictions passes the gate
  for k-fold and experiment-out but under-covers element-out (0.601): stated limitation.
- **Random effect:** same accuracy; without it the held-out NLL is slightly better on k-fold
  (the decision rule's outcome, recorded); on element-out it does not win (NLL better,
  coverage error not), so the random effect is kept.
- The out-of-bag recalibration shortcut agrees with true nested CV (T within 0.05).

## Phase 5: physics-anchored models (results, 2026-12-10)

Report: `reports/model_comparison.md` (`uv run nnxs phase5-report`); plan §5.5; PDF record
chapter 10 of `docs/report/` (local).

- **Model:** σ = σ_TALYS,global · exp(g), a 10-member ensemble that learns only the correction g
  (Phase 4 machinery unchanged). The base (TALYS, analytic, GBT, Phase 4 ensemble) and the prior
  strength were chosen on out-of-bag predictions of training nuclei, by rules fixed in advance:
  TALYS won outright, with no explicit penalty on g.
- **Gate passed:** better than TALYS at threshold on held-out nuclei, elements and experiments
  (Δ ln-RMS ≈ −0.02, about 2 %), at the peak on two of three; the first model to beat
  zero-parameter physics below S₂ₙ. Ties the Phase 4 ensemble in accuracy; adds a threshold law
  (3 vs 13 nuclei fail the check) and intervals that stay calibrated on held-out elements.
- **Parametric GDR model:** also beats TALYS at threshold, but its GDR parameters are not closer
  to the measured resonances (they absorb the 1n/2n sharing problem, D19).
- **Which LD model?** On reference-quality data no model beats TALYS's default (constant
  temperature + Fermi gas) at threshold; consistent with RIPL-3, the IAEA 2025 assessment and
  Oslo-data comparisons. Above S₂ₙ the ranking is confounded by D19.

## Phase 5C: close-out (results, 2026-12-10)

Report: section 8 of `reports/model_comparison.md` (`evaluation/noise_floor.py`); plan §5C.9;
PDF record chapter 10 "Close-out".

- **Why the gain over TALYS is small:** two measurements of the same nucleus disagree by about
  as much as TALYS disagrees with the data (ln-RMS 0.28 at threshold, 0.16 at the peak), so on
  the full data set little room is left. Modern laser-Compton data agree with each other far
  better (0.12, 0.08).
- **On modern data only**, the Phase 4 black-box ensemble is significantly *worse* than TALYS at
  threshold (+0.10); the physics-anchored model is not, and is better at the peak.
- **Above S₂ₙ** TALYS's deficit is as large in sorting-free data as in the
  positron-annihilation data: mainly a TALYS deficit in sharing strength between one and two
  neutrons, not a data artefact.
- The learned correction captures TALYS's mass- and deformation-dependent error at the peak,
  but not a shell-closure dependence at threshold, where the remaining room is.
- Loose ends closed: D8 (TALYS's own channel bookkeeping, ≤ 1.1 %), the GDR σ₁ offset, the
  isotopic-smoothness check, a first prospective test on new ¹⁶⁹Tm data (one nucleus;
  ¹⁴¹Pr added in Phase 6).

## Phase 6: clean-up and independent verification (results, 2026-12-10, tag `v1.0`)

Plan: "Phase 6" in `docs/llm-plan.md` (gate table); audits `docs/review/audit.md`; review
`docs/review/REVIEW.md` and response `docs/review/response.md`; PDF record chapter 11.

- **Gate passed** on all nine items: code clean-up (rebuild byte-identical), tests (414 pass,
  coverage 85.9 %, mutation score 83 %), reproducibility, leakage and physics audits, logging
  audit (`docs/walkthrough.md`), documentation, references (`scripts/verify_claims.py` 14/14),
  independent review.
- **Reproducibility:** a fresh clone of tag `phase6-review` rebuilds the processed tables
  byte-identically from pinned sources; an independent reviewer re-ran TALYS for two nuclei
  (identical) and a full seed-1 k-fold (all 449 nucleus × window rows bit-identical). Same
  platform only: cross-CPU/BLAS reproducibility is not tested.
- **Review issue 1 (fixed):** the prior strength and base are now also chosen inside each outer
  fold (nested, `reports/model_comparison.md` §1c). The gain over TALYS below S₂ₙ is unchanged;
  above S₂ₙ it shrinks from −0.34 to −0.25. The other issues were fixed or documented.
- **Prospective ¹⁴¹Pr data** (SLEGS 2026) added: threshold ln-RMS TALYS 0.187, reported model
  0.181, black box 0.270 (one nucleus).
- The main project closes here; Phase 7 (exploration) and Phase 8 (re-evaluating published ML
  results) are proposed, not decided.

## Phase 5 runs: local or on GitHub Actions

Same three routes as Phase 4: `scripts/phase5_runs.sh base screen element experiment predict
report` (local; keep the thermal guard running), `uv run python scripts/ci_phase4.py run-local
--mode full --stages p5_screen ...`, or `.github/workflows/phase5.yml` (manual trigger;
`-f mode=trial` first). The ensemble-stacked residual needs the exported Phase 4 predictions
(`uv run nnxs export-base`, then once `gh release create phase5-base
data/processed/phase5/bbnn_ensemble_base.parquet` and `-f ensemble_base_release=phase5-base`).
Large artifacts: `scripts/download_artifact.sh <run-id> <name> <dest>` (parallel range
requests; a single `gh run download` connection was throttled to ~0.13 MB/s).

## Contributors
This work is a collaboration between:
1. Faraaz Shaikh
2. Sharanya Ranka
3. Danish Shakeel Mohammad
