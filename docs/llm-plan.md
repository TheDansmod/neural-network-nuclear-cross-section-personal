# Implementation Plan: Modelling Phase for σ(γ,n) of Lanthanides

*Written 2026-12-07 on branch `feature/danish-setup-01` (HEAD `1068628`). Inputs read:
`README.md`, `docs/sources/thesis.pdf`, `docs/sources/talys.pdf` (TALYS-2.2 manual), the source tree, the
built data in `data/processed/`, and the TALYS runs in `talys_inputs/`. Every number marked
**[checked]** was recomputed for this plan from those files.*

*Revised 2026-12-07 (HEAD `b57daa6` + Phase 0 changes):*
- *Phase 0 is **done**; its evidence is in the Phase 0 section.*
- *Added §R, **verification against documentation and references**, which applies to every
  phase, together with per-phase documentation checks and a discrepancy register
  (`docs/references.md`).*
- *Laplace/Pyro dependencies moved from Phase 0 to Phase 4, where they are first used.*
- *Phase 1 implemented the same day. The TALYS source code was read next to the manual:
  D9–D12 were added, and §A's statements on LD sensitivity were corrected (§A.4).*

---

## 0. Where the project stands, and how this plan is organised

**Done (data phase, see README "BB-NN Data Phase").**
- 14,561 points, 333 data sets, 107 targets (39 lanthanides), Z = 40–83.
  Table: `data/processed/bbnn_points.parquet`, 132 columns, 67 model features.
- The prediction list has 16 stable lanthanides with no usable σ(γ,n) data
  (`targets.parquet`).
- Provenance is pinned, pandera invariants hold, and 72 tests pass **[checked]**, with
  68 % line coverage.
- TALYS-2.2 decks were written for the 55 lanthanide targets × 7 variants and have been
  **run** (`talys_inputs/`, 2026-11-29).

**Not done:**
- models, cross-validation, baselines, uncertainty quantification, the recommended physics
  approach, and results;
- logging, which is almost absent: 19 log calls in about 4,000 lines of `src/`
  **[checked]**, and the log level is hard-coded to `DEBUG` in `config/logs.py`.

**Points per nucleus are very unequal:** min 9, median 76, max 1,400 **[checked]**. Every
loss and every metric below must therefore be balanced per nucleus. Otherwise a few heavily
measured nuclei dominate.

**Phases:**

| Phase | Content | Depends on | Status |
|---|---|---|---|
| **A** | TALYS usage audit (findings; answers question 5) | – | done (findings) |
| **B** | Are Bayesian NNs the right tool for uncertainty? (answers question 3) | – | done (decision) |
| **R** | Verification against documentation, references and literature (applies to every phase; §R.4 added 2026-12-09) | – | ongoing; retrospective literature audit of Phases 0–3 open |
| **0** | Logging, comments, engineering foundations | – | **done 2026-12-07** |
| **1** | TALYS remediation and baseline ingestion | 0, A | **done 2026-12-09**: all 1,291 runs ok (15 variants + 4 EGSM-like), final `talys-parse` passes with 26 documented exceptions (D18, D20); EGSM-like variants run (§1.0a results) |
| **2** | Shared modelling infrastructure: splits, metrics, run records | 0 | **done 2026-12-08** (§2.6) |
| **3** | Black-box NN (BB-NN), corrected thesis approach | 1, 2 | **done 2026-12-09** (gate passed; commit by the user): §3.4–3.5, `reports/bbnn_cv.md`, README "Phase 3" |
| **4** | Uncertainty quantification (ensembles; BNN as a controlled comparison) | 3 | **done 2026-12-09** (§4.4) |
| **5** | Recommended approach: TALYS-residual model, parametric model, LD-model study | 1–4 | **done 2026-12-10** (§5.5, gate passed) |
| **5C** | Close-out of the project: the planned tests not yet run, open loose ends, noise floor | 5 | **done 2026-12-10** (§5C.9; the two CI ensemble runs finished, run 48500937221) |
| **6** | Clean-up, tightening, final verification: completes the thesis work | 5C | **done 2026-12-10** ("Phase 6 result and gate", passed; independent review `docs/review/`; tag `v1.0`) |
| **7** | Exploration: tests that decide the direction after the thesis | 5C (C2) | open (Part II) |
| **8** | Potential: re-evaluate published ML results under this protocol | 5C, 6 | proposed, not decided |

**Part I** (5C, 6) closes the project as started, leaving as few loose ends as possible.
**Part II** (7) is exploratory: experiments and scoping only, to choose what comes next; no
commitment beyond its decision note.

**Every phase ends with a gate:**
1. All of its tests are green: `uv run pytest`, `uv run ruff check src tests main.py`,
   `uv run ruff format --check src tests main.py` and `uv run ty check` (strict: every
   warning fails, see `[tool.ty]` in `pyproject.toml`).
2. Its V&V checklist is ticked, with evidence (a report file or test name).
3. Its **documentation, reference and literature checks** (§R.1, §R.4 and the phase's own
   "Doc checks" list) are recorded in `docs/references.md`, each with the source, version,
   location and the test or command that confirms it. Every modelling decision and every
   result with a published counterpart is backed by a *read* peer-reviewed source, textbook
   or pinned documentation, or labelled `choice` with sensitivity evidence (§R.4). Every
   discrepancy found is resolved or registered.
4. A short results note is added to the README.

A phase that fails its gate is not built on.

**Conventions used throughout:**
- Energies are in MeV and cross sections in mb.
- "Nucleus" means the target (Z, A); the residual after (γ,n) is (Z, A−1).
- **Energy windows** are defined from data-independent quantities only (AME2020 thresholds
  and SMLO-systematics GDR parameters), never from the data. They are assigned in this order
  of precedence:
  1. **W4, above S₂ₙ:** E ≥ S₂ₙ.
  2. **W1, threshold:** Sₙ ≤ E < Sₙ + 3.
  3. **W3, peak:** E₁ − Γ₁/2 ≤ E ≤ E_hi + Γ_hi/2. Here E₁, Γ₁ are the lower SMLO-systematics
     component, and (E_hi, Γ_hi) is the upper component if S₂ > 0, otherwise the first.
  4. **W2, flank:** everything else.
- **Metrics.** All are computed per nucleus, then summarised as the median and mean over
  nuclei, with a bootstrap over nuclei (not over points) for the confidence interval.
  - χ²/N = mean of ((σ_pred − σ_exp)/δσ)². *(Corrected in Phase 2, D13.)* δσ is
    `d_sigma_norm_mb`, which **already contains** the facility-factor uncertainty, so it
    is not added again. Two additions remain: 10 % of σ in quadrature where
    `norm_status = unnormalised`, and 10 % of σ where EXFOR gives no uncertainty
    (`models/data.total_uncertainty`).
  - RMS of ln(σ_pred/σ_exp), on points with σ_exp > 2·dσ.
  - Signed bias of ln(σ_pred/σ_exp).
  - Prediction-interval coverage and mean interval width (from Phase 4).

---

## A. TALYS usage audit (question 5)

### A.1 What was run

- **Version:** `TALYS-2.2 (Version: December 18, 2025)`, read from the `talys.out` header
  **[checked]**.
- **Decks:** generated by `src/nn_nuclear_xs/sources/talys.py`. Each contains
  `projectile g`, `element`, `mass`, `energy energies` (4.00–30.00 MeV in 0.25 MeV steps,
  105 energies), `channels y`, `filechannels y`, and `ldmodel N` for the `ldN` variants.
- **Variants:** `default` and `ld1`–`ld6`, for 55 lanthanide targets, so 385 runs. No
  `legacy` keyword is set anywhere.

### A.2 Findings

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | **Was `legacy y` needed for `ldmodel` ∉ {1, 2, 5, 7}?** | **Yes. Without it, those runs did not run.** The manual (keyword `legacy`, p. 361) says: "When legacy n (the default) TALYS stops and gives a warning … when strength is not equal to 8 or 9, or when ldmodel is not equal to 1, 2, 5 or 7. If you then give legacy y the code will run again." | All 165 runs of `ld3`, `ld4` and `ld6` contain only `TALYS-error: ldmodelCN = 1, 2, 5, or 7 are recommended. If you want to use legacy models put legacy y`. **0 of 55** have `xs100000.tot` in each of these three variants **[checked]**. The ld3/ld4/ld6 data **do not exist**. |
| 2 | Does `legacy y` change anything other than lifting the stop? | According to the TALYS-2.2 manual and the change log (2025-08-30: "Putting 'legacy y' will let TALYS run like it used to"), it only disables the guard. README §2.1 claims that `legacy y` "changes other TALYS defaults (e.g. the PSF)". That claim concerned the older runs on `origin/main` and is **not supported** by the 2.2 manual. **Must be verified empirically** (Phase 1, test T1.3). | manual p. 361; change log |
| 3 | Is the ldmodel comparison clean for the runs that did succeed (ld1, ld2, ld5)? | **Yes.** The `USER INPUT FILE + DEFAULTS` blocks of `ld1` and `ld2` differ **only** in the `ldmodel`/`ldmodelCN` lines. `default` and `ld1` give byte-identical `xs100000.tot` (TALYS default is `ldmodel 1`), which also shows the runs are deterministic. | diff of the echo blocks; `cmp` **[checked]** |
| 4 | Which PSF was used? | `strength 9` (SMLO tables), `strengthM1 3`, `gnorm n`, `psfglobal n`. The **keyword page of the manual says `strength 8` is the default (p. 452), which is wrong for this build.** The change log (2025-12-07: "Put back strength 9 … as default") and the run output both show `strength 9`. **Rule: record defaults from `talys.out`, never from the manual.** | `talys.out` echo **[checked]** |
| 5 | **Leakage in the TALYS baseline** | `psfglobal n` (default) means "the best GDR parameters, tuned PSF tables etc. are used" (change log; keyword p. 475). It was introduced precisely because there are two SMLO tables, "one optimized and one global". The optimised SMLO table uses the experimental GDR fits where they exist, and those fits were made to the same photoneutron data we test on (README "Deliberately not used"). **Default TALYS is therefore a leaky baseline for measured nuclei.** That is acceptable for a "thesis-style comparison" (it makes TALYS look as good as possible, which is conservative for us). It is **not** acceptable as the physics prior of the residual model (Phase 5). There, `psfglobal y` is required. | manual |
| 6 | `gnorm n`: is the PSF renormalised to ⟨Γ_γ⟩? | No. So the level-density (LD) sensitivity seen in TALYS comes from γ/n competition and the residual-state population, not from an LD-dependent PSF normalisation. This **resolves the open question in README §2.1.** | `talys.out` echo |
| 7 | Thresholds | TALYS E-threshold of (γ,n) equals AME2020 Sₙ from `targets.parquet` within **< 1 keV for all 55 targets** (mean −0.03 keV, max \|Δ\| 0.84 keV) **[checked]** | `xs100000.tot` headers |
| 8 | Sub-threshold values | σ(γ,n) = 0 for every E < Sₙ, in every run **[checked]** | – |
| 9 | Is `xs100000.tot` the right quantity to compare with our "total (γ,n)" target, which includes (G,N)+(G,N+P)? | Yes. σ(γ,np)/σ(γ,n) ≤ 0.3 % for Sₙ+1 < E < 20 MeV in every lanthanide **[checked]**, so exclusive (γ,n) and (γ,n)+(γ,np) are the same within data uncertainties. The total over isomers is used, not `.L00`/`.Lnn`. Correct. | `xs110000.tot` / `xs100000.tot` |
| 10 | Photoabsorption | For photons, `nonelastic.tot` = σ_abs (GDR + quasi-deuteron, manual §10.6). For Nd-144 at 14 MeV: 279.5 mb, against (γ,n) 275.3 + (γ,2n) 5.7 + (γ,γ) 0.25 **[checked]**. So the TALYS neutron branching P_n(E) = σ(γ,n)/σ_abs is available. It is used in Phase 5. **Caveat [checked]:** in 31 of 55 runs, σ(γ,n) is up to 1.0 % *above* `nonelastic` near the peak, and the sum of the exclusive channels exceeds it by up to 6.7 %. This is internal TALYS bookkeeping, not physics. P_n must therefore be clipped to [0, 1], and the excess logged. The cause should be checked against the photoabsorption table printed with `outgamma y` (Phase 1.1). Across these runs ∫σ_abs dE (4–30 MeV) = 0.90–1.49 × TRK **[checked]**. | – |
| 11 | Size of the LD sensitivity | ln-RMS of ld2/ld1 is 0.33 (median 0.32) in W1 (threshold) and 0.10 in the GDR region (Sₙ+3 … S₂ₙ). For ld5/ld1 it is 0.14 and 0.04 **[checked]**. This confirms README §2.1: LD matters near threshold and little at the peak. | `xs100000.tot` |
| 12 | `ldmodel 7` (BSkG3) is missing | **This matters.** BSkG3 + combinatorial is exactly the LD used for our features. It is also one of TALYS-2.2's "recommended" models (no `legacy` needed). It must be added. `ldmodel 8` (QRPA) also exists in 2.2 and needs `legacy y`. Note: the `ldmodelCN` entry in the manual says range "1–6", which contradicts the error message ("1, 2, 5, or 7"). Verify by running it (test T1.4). | manual p. 398–399 |
| 13 | Coverage of targets | Only the 55 lanthanide targets were run. Training spans 107 targets with Z = 40–83. The residual model (Phase 5) needs TALYS for **all 178 targets** (107 measured + stable unmeasured), i.e. `nnxs talys-inputs` without `--lanthanides-only`. | `targets.csv` |
| 14 | Energy grid | A 0.25 MeV step gives about 12 points in W1. The rise just above Sₙ follows the Wigner threshold law σ ∝ (E−Sₙ)^(ℓ+½) and is curved. Linear interpolation of a 0.25 MeV grid onto EXFOR energies is therefore inaccurate within ~0.5 MeV of Sₙ. **Use a 0.05 MeV step from Sₙ to Sₙ+2 MeV**, plus the existing grid elsewhere. | – |
| 15 | Smaller points | (a) `talys.py`'s docstring is wrong: "the only difference between the ldmodel variants is the level density" is false for ld3/4/6, which did not run. (b) `run_all.sh` does not detect TALYS errors, because TALYS exits 0 after writing `TALYS-error`. A post-run checker is needed. (c) The outputs are git-ignored and unrecorded, so they need a checksum manifest and a parsed Parquet. (d) `ldglobal n` (default) means LD parameters tuned to D₀ and discrete levels. This is not photonuclear data, so it is not leakage, but unmeasured exotic nuclei may lack D₀. All 178 targets are stable or near-stable, so this is acceptable; keep an `ldglobal y` sensitivity variant. | – |

### A.3 Verdict

The decks follow the manual for `default`, `ld1`, `ld2` and `ld5`. Those results are physically
sound and usable as the "default TALYS" baseline (with the leakage caveat in A.2-5).

The `ld3`, `ld4` and `ld6` variants failed. They must be re-run with `legacy y`, and
`ldmodel 7` must be added. For the residual model, a separate data-independent configuration
(`psfglobal y`) must be run for all 178 targets on a finer near-threshold grid. The fixes are
in Phase 1.

---

### A.4 Corrections after Phase 1 (2026-12-07)

The TALYS source code and test runs changed four statements above:
- **A.2-2:** `legacy y` changes nothing but the guard (D5).
- **A.2-3:** the ld1/ld2 comparison is *not* clean. Their echo blocks differ only in
  `ldmodel`, but internally the PSF width factor changes with it (D9). A clean comparison
  needs `psfglobal y`.
- **A.2-11:** those sensitivities mix LD and PSF effects. The clean ones are in
  `reports/talys_ld_sensitivity.csv` (`global_ldN`).
- **A.2-12:** `ldmodel 8` is rejected by this build (D10).

`colenhance n` with `ldmodel 3` is self-consistent, but the EGSM analogue is `ldmodel 3` +
`colenhance y` + `kvibmodel 1` (§1.0a, revised 2026-12-08; variant `global_egsm`).

---

## B. Bayesian neural networks for uncertainty: the right approach? (question 3)

**Short answer.** Uncertainty estimates are essential, and a Bayesian treatment is the right
*idea*. But a stand-alone, point-wise BNN (e.g. mean-field variational "Bayes by Backprop" or
MC-dropout) is **not the right primary tool** for this data set, for four reasons. The
recommendation is:
- **deep ensembles** of heteroscedastic networks, as the primary uncertainty method;
- a **likelihood that includes the correlated per-data-set normalisation error**;
- **grouped (leave-nucleus-out) calibration**;
- a BNN (last-layer Laplace, and optionally full-batch HMC on a small network) as a
  **controlled comparison**, adopted only if it wins on held-out calibration.

**Why not a BNN alone:**

1. **The posterior would be too narrow, because the likelihood is wrong.** A point-wise
   likelihood treats 14,561 points as independent. They are not:
   - points within one data set share a normalisation/flux error of 5–25 % (the facility
     factors in README: Livermore 1.04, Saclay 0.92, MSU 0.80);
   - the effective number of independent constraints on nucleus-level behaviour is about
     **107 nuclei / 333 data sets**, not 14,561.

   Any Bayesian posterior, BNN or GP, conditioned on an i.i.d. likelihood contracts as if it
   had 14,561 independent observations, and so is over-confident. Fixing the *likelihood*
   (a data-set random effect) matters more than whether the weights are Bayesian.
2. **The dominant uncertainty is epistemic and between nuclei.** For an unmeasured nucleus,
   the error comes from not having seen that nucleus. It is measured only by grouped
   cross-validation, not by a weight posterior fitted to all data. A Bayesian posterior on
   106 nuclei cannot be trusted to extrapolate to the 107th unless that is verified under
   leave-nucleus-out. Whichever method is used, the verification is the same.
3. **Practical BNN approximations are known to be poorly calibrated.**
   - Mean-field variational inference under-fits and under-estimates the variance *between*
     data regions.
   - MC-dropout uncertainty depends on the dropout rate, which is a hyper-parameter, not a
     posterior.
   - Deep ensembles are consistently as well or better calibrated under distribution shift
     (Lakshminarayanan et al. 2017; Ovadia et al. 2019).
   - The exact gold standard, HMC, is affordable here only because the network is small. It
     is therefore included as a check, not as the workhorse.
4. **Physics separability.** Total predictive uncertainty should be split into:
   - aleatoric experimental scatter (dσ);
   - systematic normalisation error (per data set);
   - model or epistemic error (between nuclei).

   This split is explicit with heteroscedastic ensembles plus a data-set random effect. With a
   generic BNN it is not.

**What the plan does instead (Phase 4):**
- Each ensemble member predicts a mean σ̂(E) and a model-error variance s²(E).
- The likelihood for point i of data set d is
  σ_exp,i ~ N(c_d·σ̂_i, dσ_i² + s_i²), with log c_d ~ N(log ĉ_g, τ_g²).
  Here ĉ_g is the facility normalisation and τ_g its uncertainty, already in
  `normalisation_groups.csv`. The c_d are profiled or marginalised per data set during
  training and set to their prior mean (1 after normalisation) when predicting.
- There are M = 10 members, each with a different seed and bootstrap-over-nuclei resample.
- **Calibration** is checked on outer folds (nucleus-level and element-level). If coverage is
  off, a single scalar temperature on the variance is fitted on inner folds, and/or split
  conformal prediction is applied with *nuclei as exchangeable units*.
- **Comparison:** last-layer Laplace (`laplace-torch`) and MC-dropout on the same folds.
  Optionally, NUTS on a ≤ 2-hidden-layer, ≤ 32-unit network (Pyro) as the "exact Bayes"
  reference.
- **Decision rule:** pick the method with the best held-out *nucleus-level* NLL and coverage
  closest to nominal (68 / 95 %). A BNN is adopted only if it beats the ensemble on both
  under paired bootstrap over nuclei.

---

## R. Verification against documentation and references (all phases)

**Why.** The TALYS audit (§A) found real errors that no unit test would have caught:
- decks that the manual says TALYS refuses to run (`legacy`);
- a manual page that contradicts the program's actual default (`strength`);
- a leaky default (`psfglobal`).

Each was found only by reading the documentation of the *pinned* version and comparing it
with what the code and the outputs actually do. This section makes that check a required
part of every phase.

### R.1 Rules

1. **Tool and library behaviour.** Every keyword, option or API we rely on gets a doc check
   against the version we run: the TALYS manual and changelog; the docs of the pinned
   scikit-learn, PyTorch, Optuna, loguru, pandera and riplpy versions in `uv.lock`; the
   EXFOR formats manual (LEXFOR) for reaction codes. Record:
   - the page or section;
   - what the docs say;
   - what we rely on.
2. **Documentation is checked against behaviour.** Where a tool reports its effective
   settings, read them from the output (e.g. TALYS's `USER INPUT FILE + DEFAULTS` block),
   never from the manual. Where it does not, write a small test that demonstrates the
   behaviour we rely on, e.g. that `GroupKFold` never splits a group, or that
   `torch.use_deterministic_algorithms` makes training bit-identical (already T0.10).
3. **Physics formulas and constants.** Every formula cites its paper and equation number.
   Every implementation is tested against published or tabulated values from an
   independent source, as is already done for the SMLO systematics (all 8,845 RIPL rows),
   the separation energies (AME2020, < 3 keV) and the SMLO line shape (RIPL tables, 0.6 %).
   A formula whose source cannot be found is marked `UNVERIFIED` in the code and in the
   register, and nothing is built on it until it is resolved.
4. **Data-format conventions.** Units, keys and meanings come from the source's own readme,
   cited in the reader's docstring. One example: RIPL LD rows are keyed by the *compound*
   nucleus, and D₀ is in eV in RIPL-3 BSFG/CT but in keV in EGSM. Each convention has a
   test with a hand-checked row.
5. **Claims in prose.** Every number in the README, the plan, docstrings or comments is
   either produced by a command named next to it, or marked **[checked]** with the date and
   the command used. Prose is re-verified when the code that produced it changes. (Phase 0
   found one: the "67 data sets with sub-threshold signal" refers to *kept* data sets;
   counting dropped ones gives 158. The log message now states both.)
6. **Thesis claims** used for comparison (architecture, hyper-parameter ranges, held-out
   nucleus, RMSE values) are checked against the thesis text *and* the thesis code. Known
   mismatches are listed in README §2.3/§3 and must not be copied into new work.
7. **Register.** `docs/references.md` has one row per check: claim, source (with DOI or
   URL), version, location (page, section or equation), verified by (test or command),
   date, and status (`verified` / `discrepancy` / `unverified`). Discrepancies stay in the
   register after they are resolved, with the resolution.

### R.2 Discrepancies found so far

| # | Discrepancy | Source | Resolution |
|---|---|---|---|
| D1 | `ldmodel 3/4/6` decks had no `legacy y`, so TALYS-2.2 refused to run them (165 runs) | manual p. 361; `checkvalue.f90:946–962` | **Resolved** (Phase 1): `legacy y` added by rule; re-run |
| D2 | Manual keyword page: default `strength 8`; the build runs `strength 9` | manual p. 452 vs changelog 2025-12-07 and `talys.out` | **Resolved**: effective settings read from `talys.out` and tested on every run |
| D3 | `ldmodelCN` range "1–6" (manual) vs error message accepting 7 | manual p. 399 vs `checkvalue.f90:945` | **Resolved**: 7 is accepted (range 1–7; T1.4) |
| D4 | `psfglobal n` (default) is leaky for measured nuclei | manual p. 475; `gammapar.f90` | **Verified and resolved**: the tuned tables differ from the global ones exactly for the 85 targets with experimental GDR fits; the `global` variants use `psfglobal y` |
| D5 | README §2.1: "`legacy y` changes other defaults (e.g. the PSF)" | manual p. 361; source | **Resolved**: false. `legacy` is only a guard (T1.3); README corrected |
| D6 | Thesis equations and figures (BSFG exponent, CT form, Fig. 7 axis, learning-rate range, ...) | thesis vs references | Listed in README §2.3; to be corrected in the write-up |
| D7 | Sub-threshold flag count: README "67 data sets" means kept data sets; 158 including dropped ones | build output | **Resolved**: the log message states both (Phase 0) |
| D8 | In 31 of 55 TALYS runs, σ(γ,n) exceeds `nonelastic` σ_abs by up to 1 % near the peak | `xs100000.tot`, `nonelastic.tot` | **Open**: tolerated ≤ 2 % and logged; trace before P_n is used (Phase 5.2) |
| D9 | With `psfglobal n`, the PSF width factor `wtable` depends on `ldmodel`, so σ_abs changes by up to 44 % between ld1 and ld2. The "LD sensitivity" in README §2.1 and plan A.2-11 is confounded | `input_gammapar.f90:115–136`, `gammaxs.f90:49`; 2026-11-29 runs | **Resolved**: the LD study uses `global_ldN` (σ_abs identical across ldmodels, tested); README corrected |
| D10 | Manual lists `ldmodel 8` (QRPA); this build rejects it | manual p. 398 vs `checkvalue.f90:956` | **Resolved**: no ld8 variant (T1.4) |
| D11 | Manual: legacy needed when "strength not equal to 8 or 9"; source: strength ≤ 7 only | manual p. 361 vs `checkvalue.f90:796–805` | **Resolved**: the rule follows the source (T1.1) |
| D12 | Range errors print no "TALYS-error" and no version banner; TALYS exits with status 0 after any error | `A1_error_handling_mod.f90:126–148` | **Resolved**: the checker recognises both forms (T1.7) |
| D13 | Plan §0's δσ² = dσ² + (f·σ)² would count the normalisation uncertainty twice: `d_sigma_norm_mb` already includes it | `datasets/photoneutron.apply_normalisation`; checked on all 12,215 group-factor points | **Resolved**: `total_uncertainty` uses `d_sigma_norm_mb` (+10 % only for unnormalised or missing); unit test |
| D14 | Plan 2.2: "15 lanthanide elements" for element-out; there are 14 with data (Pm has no stable isotope and no measurement) | built data | **Resolved**: 14 folds (test) |
| D15 | The facility normalisation factors leak information from held-out nuclei: removing a k-fold fold's nuclei moves applied factors by up to 16 % and switches groups on/off, in every fold | `nnxs normalisation-check` → `reports/normalisation_fold_leakage.csv` | **Resolved**: `fold_normalisation = true` is the default; targets are renormalised per fold |
| D16 | The thesis code tunes the activation and dropout **per layer**; the first replica used one value for all layers | `origin/main:Training_Codes/train_ld_egsm.py` lines 57–65 | **Resolved** before any replica run: `suggest_thesis` is per layer (test). The tuner differs (TPE instead of KerasTuner GP-BO; same space, budget and training-loss objective) and is recorded |
| D17 | The thesis script saves `NN_cs` sorted by energy next to *unsorted* `Energy_MeV`/`exfor_cs`, so its result table pairs predictions with the wrong energies | same file, lines 121–135 | **Open** (for the write-up); the replica keeps predictions row-aligned |
| D18 | On all 178 targets the full batch (1,071 runs, final `talys-parse` 2026-12-08) fails 7 physics checks: TRK 0.79–0.80 / 1.61 for the default-PSF variants (`default` Ag-109 and W-182; `ld2`/`ld3`/`ld4` Eu-151), and σ(γ,n)/σ_abs = 1.021–1.022 for Gd-157 with ldmodel 3 (`global_ld3`, `ld3`). The TRK failures occur only with `psfglobal n` (the leaky experimental GDR fit × the ldmodel-dependent width factor, D9); with `psfglobal y` the same nuclei give 1.09–1.13 TRK. The Gd-157 excess is at 14.75 MeV, ldmodel 3 only (1.003 for `global`): the D8 bookkeeping effect | `talys_physics_problems.csv` (with `known_exception`, `reason`); `talys_results.KNOWN_PHYSICS_EXCEPTIONS`; `test_known_exceptions_are_exact_and_documented` | **Resolved 2026-12-08** (user decision): tolerances unchanged; the 7 runs are listed one by one as documented exceptions with their reasons. Any other failure still stops `talys-parse`. No modelling baseline (`global*`, `psfglobal y`) is excused except the Gd-157 ldmodel-3 ratio |
| D19 | Above S₂ₙ, TALYS `global` under-predicts σ(γ,n) increasingly with energy: median ln(TALYS/exp) −0.06, −0.25, −0.55, −1.22, −2.22 for E − S₂ₙ in 0–1, 1–2, 2–4, 4–8, 8–20 MeV. The deficit is similar for Livermore (−0.40), Saclay (−0.48) and LCS (−0.41, 28 points); SGU −1.00 | k-fold runs of `talys_global` and `baseline_smlo_sys` (seed 1), W4 points with σ > 2 dσ | **Diagnosed 2026-12-08 (cause not settled)**: it is a 1n/2n *sharing* problem, not missing strength. Against raw EXFOR for the lanthanides above S₂ₙ, median ln(TALYS `global`/data) for E − S₂ₙ in 0–2, 2–4, 4–8, 8–20 MeV is: neutron yield (γ,xn) vs `nprod` +0.07, +0.13, +0.21, +0.19; (γ,2n) +0.32, +0.17, +0.23, +0.29; (γ,1n) −0.14, −1.03, −1.48, −2.26. Adding (γ,np) changes < 0.1. The measured (γ,1n) reaches 59 % of TALYS σ_abs at 8–20 MeV above S₂ₙ, where TALYS puts 7 % in (γ,n). Those points are all positron-annihilation (Livermore/Saclay) data, whose neutron-multiplicity sorting is known to move 2n events into 1n (Varlamov et al.); the only LCS (sorting-free) points above S₂ₙ are I-129 within 4 MeV (−0.44). Two explanations remain: data sorting, or too little single-neutron pre-equilibrium emission in TALYS. **Consequence:** no claim about TALYS above S₂ₙ; W4 results are reported with this caveat; Phase 5.1 (TALYS prior) should test a target built from (γ,xn) or the sorting-free data in W4 |
| D20 | With `psfglobal y`, σ_abs is **not** exactly identical across ldmodels (the earlier claim, §1.0 and `talys.py`, was untested until the full batch). The tabulated SMLO strength (`strength 9`) is interpolated in a temperature T = √(e/a), with `a` the level-density parameter (`fstrength.f90` ~233–236), so `ldmodel` and `colenhance` change σ_abs at low energy. Measured on the 55 lanthanides against `global`: up to 32 % below Sₙ (where σ(γ,n) = 0), ≤ 0.06 in ln at E ≥ Sₙ (95th percentile in W1 ≤ 0.26 %), ≤ 0.3 % above 12 MeV; in W1 σ(γ,n) changes 10–50× more. The enhancement runs also raise σ(γ,n)/σ_abs to 1.020–1.033 at 13–15 MeV (D8, amplified), and Yb-173 has one NaN energy (22.0 MeV) with ldmodel 3 + colenhance y | full parse 2026-12-09; `test_level_density_barely_changes_photoabsorption_with_global_psf` | **Resolved**: the `global_ldN` comparison remains an LD comparison in the data range; tests and docs corrected; 19 new documented exceptions (`KNOWN_PHYSICS_EXCEPTIONS`) |

### R.3 Per-phase documentation checks

Each phase below has a **Doc checks** list. They are part of its gate.

### R.4 Literature backing of decisions and results (added 2026-12-09, user requirement)

**Why.** §R.1 checks that we use tools as documented. It does not by itself check that our
*choices* (a prior width, a split design, a metric, a recalibration method, a threshold) and
our *results* (a facility factor, a calibration finding, an LD ranking) agree with the
peer-reviewed literature. The TALYS mistakes (§A) came from choices that looked reasonable
and were never compared with a source. So, in addition to R.1:

1. **Every modelling decision** is backed by a peer-reviewed paper, a standard textbook or
   the documentation of the pinned tool version, cited with DOI or URL and section,
   equation or table. Where the literature gives a number (an uncertainty, a ratio, a
   threshold), our value is compared with it. A pure design choice with no literature
   answer (e.g. "≥ 2 experiments per facility group") is labelled **choice** in the
   register, with the evidence that it is harmless (an ablation or sensitivity run).
2. **Every result that has a published counterpart** is compared with it before it is
   reported (e.g. Livermore/Saclay normalisation vs IAEA-2019 §V.A; calibration method vs
   the UQ literature). Disagreements are discrepancies (§R.2), not footnotes.
3. **Read, not remembered.** A citation counts only once the cited text has been read
   (quote and location recorded). A citation from memory is registered as `unverified`.
   Abstract-level confirmation is recorded as such and is enough only for "this paper
   exists and makes this claim", not for a number taken from its body.
4. **When.** (a) At design time, before code or a run relies on the choice. (b) At the end
   of every phase, as a gate item: a **literature audit** table in `docs/references.md`
   ("Phase N: literature audit") listing every decision and result of the phase with its
   source and status. A phase with an `unverified` row that something was built on does
   not pass its gate.
5. **Retrospective audit of Phases 0–3** (opened 2026-12-09, worked in parallel with the
   Phase 4 runs): `docs/references.md`, "Literature audit of Phases 0–3". It closes as part
   of the Phase 4 gate.

**Gate wording** (applies to every phase, extends item 3 of the gate in §0): *"Its
documentation, reference **and literature** checks (§R.1 and §R.4) are recorded in
`docs/references.md`: every decision and every result with a published counterpart has a
read source, or is labelled `choice` with its sensitivity evidence; every discrepancy is
resolved or registered."*

---

## Phase 0: Logging, comments and engineering foundations (question 2)

**Goal:** a new user can run any command at `INFO` and follow what is happening and why. At
`DEBUG` they see every decision with its numbers, and at `TRACE` every row-level step. All
existing and new code is commented to explain the physics and the reasoning.

### 0.1 Logging design

**Level semantics** (written into `docs/logging.md` and enforced in review):

| Level | What it is for | Example |
|---|---|---|
| `TRACE` | per point / per row / inner loops, lazily evaluated (`log.opt(lazy=True)`) | "point 412: E=12.25 MeV, σ=231±9 mb kept" |
| `DEBUG` | per nucleus, per data set and per fold decisions, with numbers; file paths read and written; array shapes | "Sm-149: S_n=5.871 MeV from AME2020; GDR sys E1=12.4 Γ1=3.0 S1=0.40" |
| `INFO` | stage start and end with input/output counts and elapsed time; key decisions; summary metrics | "selection: 63,643 → 14,561 points (333 sets, 107 targets)" |
| `SUCCESS` | a stage finished *and* its verification passed | "pandera invariants OK on bbnn_points (14,561 rows)" |
| `WARNING` | recoverable anomalies, fallbacks, flagged data | "no FRDM β₂ for Z=…, A=…; using deflib" |
| `ERROR` | about to raise or abort; always with context | "TALYS run Gd-155/ld3 has no xs100000.tot" |

**Control** (precedence: CLI > environment > config default):
- `nnxs --log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR} <cmd>`: a global option,
  placed before the sub-command. `-v`/`-vv` and `-q` step the level from `INFO`.
- `--log-file-level` (default `DEBUG`), independent of the console level (default `INFO`).
- `--log-json`: an additional `serialize=True` JSONL sink for machine parsing.
- `NNXS_LOG_LEVEL`, `NNXS_LOG_FILE_LEVEL`, and `NNXS_LOG_FILTER` for per-module overrides,
  e.g. `nn_nuclear_xs.sources=DEBUG,nn_nuclear_xs.physics=WARNING`. These map onto loguru's
  `filter` dict.
- `LogConfig` gains `console_level`, `file_level`, `json`, `module_levels` (frozen, validated
  against allowed names). `setup_logging(config)` takes the config instead of reading the
  global `cfg`, which makes it testable.
- Third-party loggers (optuna, torch, matplotlib, urllib3) are routed through the existing
  `InterceptHandler`, set to `WARNING` by default, and configurable.

**Context and structure:**
- `log.contextualize(stage=…, nucleus=…, fold=…, seed=…)` puts the context into every line,
  including the file and JSON sinks.
- `utils/logging_helpers.py`:
  - `log_stage(name)`: a context manager that logs start, end, elapsed time and peak RSS, and
    logs `ERROR` with context on exception;
  - `log_df_summary(df, name, level)`: rows, columns, NaN counts, and min/max of key columns;
  - `log_counts_transition(before, after, reason)`.
- Each modelling run (Phase 2) also writes its own `runs/<run_id>/run.log` at `DEBUG`.
- Rich tracebacks: keep `show_locals`, but limit it (`locals_max_length`,
  `locals_max_string`) so large arrays do not flood the console.

**Retrofit:** every module in `src/`, in this order:
1. `pipeline.py`, `cli.py`
2. `sources/*`
3. `datasets/photoneutron.py`: every `DropReason`, with counts
4. `features/*`
5. `physics/*`: `DEBUG` only, and never inside vectorised hot paths
6. `exploration/*`

### 0.2 Comment and docstring standard

- **Module docstring:** purpose; inputs and outputs (files, columns, units); the physics in
  words; references (paper and equation).
- **Function docstring** (NumPy style): every argument and return value with **units**; the
  equation implemented in plain text or LaTeX; assumptions; failure modes.
- **Inline comments** explain *why* (a physics reason or data quirk), not what. Every magic
  number gets a name in `config/` or a comment citing its source.
- Physics equations must match the references. When a thesis equation is wrong (README §2.3:
  BSFG exponent exp(2√(aU)), CT ρ = (1/T)·exp((E−E₀)/T)), the code comment states the
  correct form and the reference.

### 0.3 Dependencies and tooling

- Add `torch` (CPU wheels are enough: the network is small), `scikit-learn` (splitters,
  scalers), `optuna` and `scipy`. `laplace-torch` and, optionally, `pyro-ppl` are added in
  Phase 4, where they are first used (revised: an unused dependency is untested surface).
- `ty` becomes a pinned dev dependency with strict rules, and CI runs `uv run ty check`.
- Move `matplotlib` to the main dependencies, because the evaluation plots are part of the
  pipeline.
- Bump `exclude-newer` only as far as needed, and record the date.
- Determinism helper `utils/seeding.py`: sets `random`, `numpy` and `torch` seeds,
  `torch.use_deterministic_algorithms(True)`, and the thread counts.

### 0.4 Tests (Phase 0)

| ID | Test |
|---|---|
| T0.1 | A `log_sink` pytest fixture captures loguru records into a list and removes the sink afterwards. |
| T0.2 | Level control: `nnxs --log-level WARNING build` (on fixture data) emits no `INFO`; `-vv` emits `TRACE`; the environment variable is overridden by the CLI flag. |
| T0.3 | Per-module filter: `NNXS_LOG_FILTER=nn_nuclear_xs.physics=ERROR` suppresses physics `DEBUG` but not sources `DEBUG`. |
| T0.4 | Importing any `nn_nuclear_xs` module adds no handler and creates no directory (no side effects at import). |
| T0.5 | `setup_logging` is idempotent: called twice, it creates no duplicate lines. |
| T0.6 | Each pipeline stage emits a start and an end `INFO` record with counts. The counts in the log equal the counts in `manifest.json`. |
| T0.7 | Every `DropReason` that occurs is logged with a count, and these counts sum to (extracted − kept). |
| T0.8 | `--log-json` lines parse as JSON and carry `stage` in `extra`. |
| T0.9 | Error path: a failing stage logs `ERROR` with the stage name and returns exit code 1 (extends the existing behaviour). |
| T0.10 | Seeding helper: two runs of a tiny training loop with the same seed give bit-identical weights. |

**Doc checks (Phase 0):**
- loguru: a sink's `level` is applied *before* its filter dict, so the sink level must be
  the lowest override (implemented in `_filter_spec`; T0.3);
- `logger.remove()` and handler ids (idempotency, T0.5); `opt(depth=)` attribution
  (`log_stage` points at the caller; tested);
- rich: messages are markup unless escaped (data in square brackets vanished; fixed and
  tested);
- argparse: `parents=` with `SUPPRESS` defaults, so options work before or after the
  command (tested);
- PyTorch: `use_deterministic_algorithms` and the thread count (T0.10);
- ty rule names and defaults from `ty explain rule` (0.0.69).

**V&V gate:**
- tests green;
- the outputs of `nnxs all` are **byte-identical** to before the retrofit, so logging changes
  nothing (compare `manifest.json` checksums);
- ruff rule `D` is clean on all of `src/`;
- a reviewer reads `nnxs build` output at `INFO` and can state what was dropped and why;
- runtime overhead of `INFO` logging is under 5 %.

### 0.5 Phase 0 result (done 2026-12-07)

| Gate item | Evidence |
|---|---|
| Tests green | 132 passed (72 before), coverage 85 % (68 % before); `uv run pytest` |
| T0.1 | `log_records` fixture (`tests/conftest.py`); `test_log_records_fixture_captures_all_levels` |
| T0.2 | `test_cli_level_controls_console`, `test_cli_precedence` (8 cases, including options after the command and `-v` stepping from the environment level) |
| T0.3 | `test_module_filter_silences_one_package_only`, `test_module_filter_can_lower_the_level_for_one_package` |
| T0.4 | `test_importing_the_package_adds_no_handler_and_creates_no_directory` (subprocess, imports every module) |
| T0.5 | `test_setup_is_idempotent` |
| T0.6 | `tests/integration/test_build_logging.py`: `test_every_stage_logs_start_and_end`, `test_logged_counts_equal_the_manifest` (real build into a temporary directory) |
| T0.7 | `test_drop_reasons_are_logged_and_add_up` (real build); `test_reason_counts_add_up` (unit); a run-time bookkeeping check in `build_gamma_n_dataset` |
| T0.8 | `test_json_log_carries_context` |
| T0.9 | `test_cli_failure_logs_stage_and_exits_1`; `test_cli_invalid_environment_is_a_usage_error` (exit 2) |
| T0.10 | `test_same_seed_gives_bit_identical_weights` (MLP with dropout and shuffling) |
| Byte-identical outputs | 14 files by SHA-256 before and after; a from-scratch build of the old and new code in separate directories gives identical files; `test_rebuild_is_byte_identical_to_data_processed` |
| ruff `D`, format, ty | `ruff check` (ALL rules), `ruff format --check` and `ty check` (strict) are clean on `src`, `tests` and `main.py` |
| Readable INFO log | stages, counts, every drop reason, every normalisation decision with its reason, the unmeasured lanthanides by name; a clean build logs no WARNING (`test_no_unexpected_warnings`) |
| Overhead < 5 % | +1 %: 9.20 s against 9.12 s (minimum of 3, repeated twice). TRACE is opt-in, ~5× slower (65k lines) |

**Deviations from the plan, as built:**
- The logging options are accepted after the command too, and `-v`/`-q` step from the
  environment level, not always from INFO.
- Physics modules log only at TRACE (rule: no logging in vectorised paths). T0.3 therefore
  uses physics TRACE records.
- `build()` was split into one function per stage, for readability and the complexity limits.
- `danish doubt` notes:
  - physics and data questions are answered in place, each checked against the pinned
    files and recorded in `docs/references.md`;
  - refactoring requests (move constants and paths to `config/`/`constants.py`, an errors
    module) are deferred to Phase 6, item 1.

---

## Phase 1: TALYS remediation and baseline ingestion

*Revised 2026-12-07 while being implemented. The TALYS-2.2 **source code** of the installed
build (`~/manual_installs/talys/talys/source`) was read next to the manual. Several
manual statements turned out not to describe this build (§1.0), which changed the
variant set.*

### 1.0 Findings from the manual and the source (with file:line)

1. **`legacy`** (D1, D5).
   - Without `legacy y`, TALYS stops for `ldmodel`/`ldmodelCN` ∈ {3, 4, 6}, for
     `strength` ≤ 7, and for `strengthM1` ∉ {3, 8, 10, 11, 12} (`checkvalue.f90:796–805,
     946–962`). The manual (p. 361) says "strength not equal to 8 or 9", but the source
     allows 8–13 (D11).
   - `flaglegacy` is used nowhere else, so `legacy y` only lifts the stop. Tested: with
     `ldmodel 1`, the cross sections are identical with and without `legacy y`, and the
     effective settings differ only in the `legacy` line.
   - **README §2.1's claim that `legacy y` changes the PSF is wrong** (corrected there).
2. **`ldmodel` range** (D3, D10). Range-checked to 1–7 (`checkvalue.f90:956`).
   - `ldmodelCN 7` is accepted, although the manual gives 1–6.
   - `ldmodel 8`, listed in the manual (p. 398), is rejected. The rejection prints only a
     `Range:` line, without "TALYS-error" or even the version banner (D12;
     `A1_error_handling_mod.f90:126–148`); the checker recognises this form too.
3. **`psfglobal n` (default) is leaky and couples the PSF to the LD model** (D4, D9).
   `gammapar.f90:126–149, 194–199, 432–445` and `input_gammapar.f90:115–136`. With
   `psfglobal n` TALYS:
   - reads experimental GDR parameters (`structure/gamma/gdr/*.gdr`);
   - reads the tuned `smlo2019` tables instead of `smlo2019global`. **Verified on the
     structure database:** the tuned table differs from the global one for exactly the 85
     targets with an experimental GDR fit in RIPL, and for none of the other 93;
   - stretches the E1 strength around its maximum by `wtable`, a factor that depends on
     `ldmodel` and `colenhance`. With strength 9: 1.081 (ld1), 0.934 (ld2), 0.919 (ld3),
     0.921 (ld4), 1.021 (ld5), 0.936 (ld6), 1 (ld7).

   For incident photons, σ_abs is built from this strength (`gammaxs.f90:49`). In the
   2026-11-29 runs, **ld2 changed σ_abs by up to 44 % against ld1** (median over nuclei of
   the largest change: 39 %; Nd-144 at 10 MeV: 41.9 → 31.2 mb). The "LD sensitivity" in
   A.2-11 and README §2.1 is therefore confounded with a PSF change.

   `psfglobal y` skips all three. **Verified:** `smlo2019global` equals our own
   SMLO-systematics σ_abs (deflib β₂) for all 178 targets: max deviation 0.51 %, median
   ~0.1 %. So the `global*` variants use exactly the data-independent GDR of our features.
4. **Strength default** (D2). `strength 9` (manual keyword page: 8), confirmed in every
   `talys.out` and in the changelog.
5. **No structure-database version** is printed by TALYS, and the install has no git
   history. Instead, `talys_manifest.json` records the SHA-256 of every structure file the
   variants read (PSF tables, GDR fits, level densities), for the elements in scope.
6. **Exit status** (D12). TALYS exits with status 0 after `TALYS-error` and after range
   errors. Only the output text shows a failure.

### 1.0a `colenhance` with `ldmodel 3`, and the EGSM (revised 2026-12-08)

*The first version of this section (2026-12-07) answered "is `ldmodel 3` + `colenhance n`
a valid configuration?" (yes). It did not answer the question that matters for the
thesis: **which TALYS configuration is closest to the EGSM the thesis used?** The answer
is `ldmodel 3` + `colenhance y` + `kvibmodel 1`. That configuration is now set up as a
variant (T1.9). Checked against the TALYS-2.2 source and manual (§9.2, pp. 400–443) and
the RIPL-4 EGSM table.*

**What `colenhance` does.** It switches on *explicit* collective enhancement,
ρ = ρ_int · K_rot · K_vib (manual §9.2, Eqs. 9.77–9.93; `colenhance.f90`):
- K_rot = max(I⊥ T, 1), with the rigid-body I⊥ = 0.01389 A^{5/3} (1 + β₂/3) and β₂ from
  the TALYS mass table (`masses.f90:163`);
- K_vib is the Bose gas (`kvibmodel 2`, the default) or the liquid drop
  exp(0.0555 A^{2/3} T^{4/3}) (`kvibmodel 1`, Eq. 9.84);
- both are damped by a Fermi function of U (Ufermi 30 MeV, cfermi 5 MeV by default for
  the ground state: `input_densitypar.f90:200–201`).

Its default is `colenhance n` without fission (p. 428). TALYS then uses the *effective*
GSM: collectivity is absorbed into `a`, and TALYS has separately fitted GSM systematics for
y/n (`input_densitypar.f90:151–160`) and separate D₀-fitted columns in
`structure/density/ground/gsm/*.ld_*` (`densitypar.f90:213–217`). So `global_ld3`
(`colenhance n`) is self-consistent, and the existing results stand.

**What the EGSM is.** The EGSM is RIPL's "EMPIRE-specific" level density, the default of
the EMPIRE code (LEVDEN 0). It is the superfluid (Ignatyuk) model with *explicit*
K_rot · K_vib, and `a` is fitted to D₀ with the enhancement included. Our local
`data/raw/ripl4/densities/total/level-densities-egsm.dat` states the K_vib choice in its
header: "Fit of EGSM a-parameter to experimental Do / Clasic vibr enhan., RIPL-4 Do &
Shell corr." That is the liquid-drop K_vib. Structurally, EGSM = TALYS `ldmodel 3` +
`colenhance y` + `kvibmodel 1`, not `ldmodel 3` alone. (The thesis never ran EGSM in
TALYS. It used RIPL EGSM parameters as NN features and compared with default TALYS,
`ldmodel 1`.)

**Differences that remain with the TALYS analogue:**
- **Parameters.** TALYS uses its own D₀ fits, shell corrections (`shellmodel 1`) and
  pairing. The RIPL EGSM ã cannot be put in through `alimit`: the surrounding formulas
  differ, so D₀ would no longer be reproduced.
- **Coverage.** The `colenhance y` column has a D₀-fitted `a` for fewer of our nuclei.
  Counted in the `ld_1.0` tables for the 55 lanthanide targets: target A 23 (vs 50 for
  `n`), A−1 29 (vs 46), A−2 23 (vs 51). The others fall back to the global `colenhance y`
  systematics. So `global_egsm` is less data-anchored than `global_ld3`; report this next
  to its results.
- **Damping.** TALYS uses a Fermi function at 30/5 MeV. EMPIRE's EGSM damping could not
  be checked (the IAEA EMPIRE manual refused automated access; see the next paragraph).
- **PSF.** None. With `psfglobal y` the only `colenhance`-dependent PSF quantity (the
  width factor `wtable`, `input_gammapar.f90:117–131`) is skipped (`gammapar.f90:432`),
  so σ_abs is identical to `global` — **corrected 2026-12-09 (D20)**: σ_abs still depends
  weakly on `a` through the SMLO temperature interpolation (≤ 0.06 in ln at E ≥ Sₙ).

**Alternative code: EMPIRE (IAEA).** EGSM is EMPIRE's native model, with the RIPL EGSM
parameters, and EMPIRE does photon-induced reactions (GDR + quasi-deuteron, (γ,xn) up to
30 MeV; e.g. U isotopes, PRC 103, 054605, 2021). It is *not* adopted here:
- its default photoabsorption (MLO1) differs from the SMLO σ_abs shared by every TALYS
  `global*` run, so an EMPIRE-vs-TALYS difference would mix PSF and LD effects;
- the last release appears to be EMPIRE-3.2 "Malta" (manual 2013), not verified because
  the IAEA pages return HTTP 402 to automated fetches;
- it needs its own build, deck generator and parser (days, against hours for TALYS);
- for σ(γ,n) the LD only shares the absorbed flux between γ, n and 2n emission, and the
  EGSM-vs-(GSM + `colenhance y`) differences are second-order next to that.

Option for Phase 5.3: run EMPIRE on 2–3 nuclei (Sm-149; a deformed one such as Gd-158) as
a cross-check, if the TALYS enhancement variants show that the LD choice matters.

**Variants (set up 2026-12-08, not yet run; lanthanides, `psfglobal y`):**

| Variant | Keywords on top of `psfglobal y` | Reference (one change) | Question |
|---|---|---|---|
| `global_egsm` | `ldmodel 3`, `colenhance y`, `kvibmodel 1` | `global_ld3` | EGSM-like vs effective GSM |
| `global_ld3_col` | `ldmodel 3`, `colenhance y` | `global_ld3` | separates the K_vib choice (Bose gas vs liquid drop) |
| `global_ld1_egsmcol` | `colenhance y`, `kvibmodel 1` | `global` | LD ranking with explicit enhancement |
| `global_ld2_egsmcol` | `ldmodel 2`, `colenhance y`, `kvibmodel 1` | `global_ld2` | LD ranking with explicit enhancement |

220 decks. `legacy y` is added automatically for ld3. Cost: TALYS-2.2 runs at ~1.2 GB
each; at the 2026-11-29 rate this is about 2–3 h with 6–8 jobs. **To run** (after the
Phase 3 runs, so they do not compete for CPU):

```bash
uv run nnxs talys-inputs      # all variants: existing decks are rewritten identically,
                              # so their runs stay complete (deck checksum unchanged)
export NNXS_TALYS=$HOME/manual_installs/talys/talys/bin/talys
uv run nnxs talys-run --jobs 8 \
  --variants global_egsm,global_ld3_col,global_ld1_egsmcol,global_ld2_egsmcol
uv run nnxs talys-check && uv run nnxs talys-parse
# baselines on the CV folds (configs/talys_global_{egsm,ld3_col,ld1_egsmcol,ld2_egsmcol})
for n in egsm ld3_col ld1_egsmcol ld2_egsmcol; do
  uv run nnxs -q train configs/talys_global_$n.toml --seeds 1,2,3,4,5; done
```

Do **not** run `talys-inputs --variants ...` with a subset: it rewrites `variants.json`
with only those variants.

**Result (2026-12-09; `reports/bbnn_cv.md`, nucleus k-fold, lanthanides, ln-RMS, paired
Δ against the row's reference):**

| Variant | vs | W1 | W4 | all |
|---|---|---|---|---|
| `global_egsm` | `global_ld3` | −0.016 better | −0.141 better | −0.052 better |
| `global_ld3_col` (Bose-gas K_vib) | `global_ld3` | +0.035 worse | −0.093 better | n.s. |
| `global_ld1_egsmcol` | `global` | −0.012 better | −0.100 better | −0.035 better |
| `global_ld2_egsmcol` | `global` | n.s. | −0.131 better | −0.040 better |
| `global_egsm` | `global` | n.s. (−0.008) | n.s. | −0.015 better |

- **K_vib matters.** The EGSM's liquid-drop K_vib is better than TALYS's default Bose gas
  by about 0.05 in W1.
- **Explicit enhancement helps every LD model tested.**
- **EGSM-like does not beat plain ldmodel 1 at threshold.**
- **W4 caveat.** The W4 gains are subject to D19 (1n/2n sharing).
- **Status.** Not yet the Phase 5.3 study (no χ² on the reference-quality data, no
  bootstrap ranking of all variants).

### 1.1 Generator (`sources/talys.py`), as built

- **Variants are data** (`VARIANTS`, written to `talys_runs/variants.json`):

  | Variant | Keywords | Targets |
  |---|---|---|
  | `default` | – (thesis-style; leaky, see 1.0-3) | all 178 |
  | `global` | `psfglobal y` (= `global_ld1`; prior for Phase 5) | all 178 |
  | `ld2` … `ld7` | `ldmodel N` (+ `legacy y` for 3, 4, 6); default PSF, *not* LD-only | 55 lanthanides |
  | `global_ld2` … `global_ld7` | `psfglobal y`, `ldmodel N` (+ `legacy y`); the clean LD-only set | 55 lanthanides |
  | `global_ldglobal` | `psfglobal y`, `ldglobal y` | 55 lanthanides |

  Changes from the original plan:
  - `ld8` is dropped (rejected by the build);
  - `ld1` and `global_ld1` are dropped (identical to `default`/`global`, tested);
  - the clean LD set covers all of ldmodel 2–7, because `psfglobal y` makes them
    comparable.
- **Legacy rule in code** (`needs_legacy`), taken from the source rather than the manual.
- **Energy grid:** 4–30 MeV in 0.25 MeV steps, plus 0.05 MeV steps from Sₙ to Sₙ + 2 MeV,
  per nucleus (≈ 146 energies; TALYS allows 600).
- `outgamma y` on the `default` and `global` decks of La-139, Nd-144, Sm-149, Gd-156 and
  Er-166. Tested: it only adds output.
- **Runner** `nnxs talys-run`:
  - parallel and resumable (skips runs whose `run.json` matches the current deck's
    SHA-256);
  - logs progress with an estimate of the time left;
  - 6 jobs (memory-bound: ~1.2 GB per run).
- **Measured cost:** ~60 s for one run alone, ~215 s each with 6 in parallel (memory
  bandwidth), so the 1,071 runs take ≈ 13 h. Runs are ordered `default`, `global`,
  `global_ld*`, `ld*`, so the inputs needed by Phases 3–5 come first.

### 1.2 Checker and parser (`sources/talys_results.py`), as built

- `check_run` statuses: `ok`, `not-run`, `stale`, `failed`, `talys-error` (including
  range errors), `wrong-version`, `incomplete`, `missing-output`, `energy-mismatch`.
  `nnxs talys-check` writes `talys_runs/run_status.csv` and exits 1 unless all are ok.
- `nnxs talys-parse` writes `data/processed/talys/`:
  - `talys_xs.parquet`: σ(γ,n), σ(γ,2n), σ(γ,np), σ(γ,γ′), σ_abs;
  - `talys_runs.parquet`: Q-values, thresholds and the effective `strength`, `psfglobal`,
    `ldmodel`, `colenhance`, `legacy`, `gnorm`, ...;
  - `talys_defaults.parquet`: every settings line;
  - `talys_manifest.json`: version, executable, SHA-256 of every parsed file and of the
    structure files.

  It then runs the physics checks (writing `talys_physics_problems.csv`, and exiting 1 if
  any fail) and writes `reports/talys_ld_sensitivity.csv`. That report gives, per
  variant against its reference: the ln-RMS change of σ(γ,n) in W1 and in the GDR
  region, and the largest change of σ_abs.

### 1.3 Tests (Phase 1), as built

| ID | Test | Where |
|---|---|---|
| T1.1 | legacy rule for ldmodel 1–7, strength 1–13 and strengthM1; the variant set (`colenhance`/`kvibmodel` only on the enhancement variants, legacy exactly for 3/4/6, psfglobal exactly on `global*`); energy grid (contains Sₙ, 0.05 MeV steps to Sₙ + 2, strictly increasing, ≤ 600 points); deck text; deck writing per scope | `tests/unit/sources/test_talys.py` |
| T1.2 | golden parsing of real TALYS-2.2 outputs: YANDF header (Q, threshold, residual, entries), settings block (`strength 9`, `psfglobal n`, `legacy n`, `ldmodel 1`, `gnorm n`), the real ld3 error output, the real ldmodel-8 range error | same, fixtures in `tests/fixtures/talys/` |
| T1.3 | `legacy y` changes nothing but the guard (fresh runs) | `tests/integration/test_talys_runs.py` (`talys`) |
| T1.4 | ld3 needs legacy; ld7 (and ldmodelCN 7) runs; ldmodel 8 is rejected | same (`talys`) |
| T1.5 | `psfglobal y` changes σ_abs; `smlo2019global` = our SMLO systematics (178 targets, ≤ 0.51 %); the tuned table differs exactly for the 85 targets with experimental GDR fits | same (`talys`) |
| T1.6 | physics invariants on every parsed run | same (`data`) |
| T1.7 | checker: TALYS errors although the exit status is 0, stale decks, missing files, truncated output, wrong version, energy mismatch; runner resume (with a fake TALYS) | unit |
| T1.8 | `default` ≡ `ld1`; reruns are identical; `outgamma y` only adds output | integration (`talys`) |
| T1.9 | EGSM variants (2026-12-08, §1.0a): `global_egsm` keywords exactly `psfglobal y`, `ldmodel 3`, `colenhance y`, `kvibmodel 1`, `legacy y`; each enhancement variant differs from its reference only in `colenhance`/`kvibmodel`, and `reference_variant` returns that reference; after the runs: effective `colenhance`/`kvibmodel` read from `talys.out`, σ_abs within the D20 bounds of `global` | `test_egsm_variants` (unit); `test_effective_settings`, `test_level_density_does_not_change_photoabsorption_with_global_psf` (`data`) |
| new | every variant × target parsed; effective settings as intended; **σ_abs within the D20 bounds for all `global_ldN`** (≤ 0.06 in ln at E ≥ Sₙ; exact identity was wrong) and **changed by `ldN`** (D9) | integration (`data`) |

**Doc checks (Phase 1), done:**
- **Keyword pages:** `legacy` (p. 361), `ldmodel`/`ldmodelCN` (pp. 398–399),
  `strength`/`strengthM1` (pp. 452–453), `psfglobal` (p. 475), `colenhance` (p. 428),
  `outgamma`, `ldglobal`; §9.2 (collective enhancement), §10.6 (photoabsorption).
- **Each checked against the source code** at the file:line above, and against test runs.
- **Still open, D8:** in some runs σ(γ,n) slightly exceeds `nonelastic` near the peak.
  The parser tolerates it (≤ 2 %) and logs it. Its cause in TALYS's bookkeeping was not
  traced; this is deferred to Phase 5.2, where P_n = σ(γ,n)/σ_abs is used.
- **Still open: the source of `smlo2019global`.** The structure database gives no
  citation. It is *numerically identical* to the Plujko (2018) systematics that we have
  verified, which is what matters for data-independence.

**V&V gate:**
- `run_status.csv` shows 100 % ok for every variant × target;
- T1.1–T1.8 pass;
- `reports/talys_ld_sensitivity.csv` written, with the clean (`global_ldN`) and confounded
  (`ldN`) sensitivities side by side;
- the README "TALYS" section is updated.

---

## Phase 2: Shared modelling infrastructure

### 2.1 Data access (`models/data.py`)

- `load_training_table(feature_set)` returns X (features), y (`sigma_norm_mb`),
  δσ (combined as in §0), and group keys: nucleus, element (Z), data set, experiment (EXFOR
  entry), facility group.
- **Feature sets are named** and built from `NUCLIDE_FEATURE_GROUPS` / `POINT_FEATURE_GROUPS`:
  - `core`: identity, thresholds, deformation, GDR-sys, LD per nucleus and per point,
    kinematics, σ_abs-sys.
  - `core+micro`: adds σ_abs from D1M+QRPA.
  - `core+fitted_ld`: the opt-in group, only ~50 % coverage, so it is used only in an ablation
    on the covered subset.
  - `leaky_expgdr`: experimental GDR fits. **Diagnostic only, Phase 3.1. Never used in a
    reported model.**
- **Point filters** are named:
  - `all`;
  - `no_flagged`: drops `flag_subthreshold_signal` data sets and `flag_nonpositive` points;
  - `no_brems`;
  - `reference_quality`: LCS + positron annihilation + tagged photons, with normalisation
    applied. Used for evaluation reporting.

### 2.2 Splitters (`models/splits.py`)

- **Outer CV:**
  - (a) **GroupKFold over nuclei**, k = 5, with lanthanides stratified across folds.
  - (b) **Leave-one-element-out over the 14 lanthanide elements with data** (La–Lu without Pm; D14). All isotopes of the
    element are held out. This is the honest test for unmeasured isotopes.
  - (c) **Leave-one-experiment-out** for multi-isotope experiments (e.g. Filipescu 2014,
    Carlos 1974).
  - (d) The thesis split (Sm-149 held out), only for a like-for-like comparison.
- **Inner CV**, for hyper-parameter optimisation (HPO) and early stopping: GroupKFold over
  nuclei inside the outer training set, k = 4.
- **Fold-aware preprocessing:**
  - scalers are fitted on the training fold only;
  - **normalisation leakage check:** the facility factors in `normalisation_groups.csv` were
    computed using all nuclei. For each outer fold, recompute them without the held-out
    nuclei' data sets. Report the maximum change. If any factor moves by more than 1 % (or by
    more than ⅓ of its standard error), use fold-specific factors.

### 2.3 Metrics and plots (`evaluation/`)

- Metrics as defined in §0: per nucleus × window, then aggregated.
- **Paired comparison of two models:** per-nucleus differences in the metric; bootstrap
  over nuclei (10⁴ resamples) and the Wilcoxon signed-rank test. "Better" means a 95 % CI
  that excludes 0.
- **Standard plots:**
  - σ(E) per held-out nucleus, with data error bars coloured by facility, the TALYS overlay,
    model bands, and Sₙ/S₂ₙ marked;
  - residual heat-map of ln(pred/exp) over (nucleus, window);
  - reliability diagram (coverage against nominal).

  **The x-axis is energy, never point index** (thesis Figure 7 bug).

### 2.4 Run records (`runs/<timestamp>_<name>/`)

- Contents: resolved config (TOML), git hash and dirty flag, data manifest checksums, TALYS
  manifest checksum, seeds, environment (`uv pip freeze`), `run.log`, metrics (CSV/JSON),
  plots, model weights.
- `nnxs train <config.toml>` and `nnxs evaluate <run_dir>`. Configs live in `configs/`,
  are frozen dataclasses, and are validated on load.

### 2.5 Tests (Phase 2)

| ID | Test |
|---|---|
| T2.1 | Splits: no nucleus appears in both train and test of any outer fold. For element-out, no isotope of the held-out Z is in train. Inner folds lie strictly inside the outer train. Every nucleus is in exactly one outer test fold. Splits are deterministic for a given seed. |
| T2.2 | Scaler leakage: the scaler fitted on a fold equals the scaler fitted on that fold's rows only. A property test, with Hypothesis on random group layouts. |
| T2.3 | Metrics on hand-computed toy examples: χ²/N, ln-RMS, coverage, window assignment at boundary energies (E = Sₙ+3 exactly, E = S₂ₙ exactly). |
| T2.4 | Bootstrap-over-nuclei CI: identical models give a CI containing 0; a model shifted by a constant 10 % gives bias ≈ ln 1.1. |
| T2.5 | Windows depend only on data-independent columns. A test asserts that the function's signature/inputs exclude every target column. |
| T2.6 | Run record completeness: every required file is present, and the config round-trips. |
| T2.7 | Normalisation-leakage report generated; thresholds applied as specified. |

**Doc checks (Phase 2):**
- scikit-learn (pinned version): `GroupKFold` and `StratifiedGroupKFold` semantics
  (shuffling, determinism, group integrity), and `StandardScaler` behaviour on constant
  columns;
- SciPy `wilcoxon` (handling of zeros and ties, the `method` default);
- the bootstrap CI method (percentile vs BCa: Efron & Tibshirani 1993), with a test on a
  case with a known answer;
- the χ² and normalisation-uncertainty convention (δσ² = dσ² + (f·σ)²) against the
  treatment of correlated normalisation errors (D'Agostini, NIM A 346, 306 (1994): known
  bias of the naive covariance; use the data-set random effect of §B, not a χ² with a
  fitted normalisation).

**V&V gate:** T2.x green; the normalisation-leakage report has been reviewed and the decision
recorded; a dummy "predict SMLO-sys σ_abs" model runs end to end through `train` and
`evaluate` and gives the W1–W3 metrics consistent with `gdr_source_comparison.csv`. This is a
cross-check of the metric code against an independent script.

### 2.6 Phase 2 result (done 2026-12-08)

**As built:**
- `models/data.py`: `build_training_table(feature_set, point_filter)`, with
  - feature sets `core`, `core+micro`, `core+fitted_ld`, and `leaky_expgdr` (refused unless
    `allow_leaky`);
  - filters `all`, `no_flagged`, `no_brems`, `reference_quality`;
  - group keys, windows, and the total uncertainty `dy` (D13).
- `models/splits.py`: `nucleus_kfold` (own nucleus-balanced, lanthanide-stratified
  assignment), `element_out` (14 folds), `experiment_out` (all nuclei of each
  multi-target EXFOR entry), `thesis`, `inner_folds`, and `check_fold`.
  - Experiment-out folds may overlap; a nucleus in several folds counts once in the
    metrics, with the mean of its per-fold values.
- `models/preprocessing.py`: `FeatureScaler` (log1p on the σ_abs features, then
  standardisation), fitted on training rows only.
- `models/normalisation_check.py` and `nnxs normalisation-check`:
  - first checks that the build's factors are reproduced exactly;
  - then recomputes them per fold. **Finding (D15): the leak is real**, so
    `fold_normalisation = true` is the default and `fold_normalised_points` renormalises
    each fold.
- `evaluation/windows.py`, `evaluation/metrics.py` (per nucleus × window, bootstrap over
  nuclei, paired comparison with Wilcoxon), `evaluation/plots.py`.
- `models/run_record.py`: validated TOML configs (unknown keys and wrong types rejected),
  and run directories with provenance (git commit and dirty flag, data/TALYS manifest
  checksums, seeds, package versions) and `run.log`.
- `models/training.py`, `nnxs train <config>` and `nnxs evaluate <run_dir>`: the model
  protocol and the column baselines `smlo_sys`, `smlo_sys_frdm`, `d1m`. First config:
  `configs/baseline_smlo_sys.toml`.

**Gate:**

| Item | Evidence |
|---|---|
| T2.1 splits | `tests/unit/models/test_splits.py` (partition, balance, determinism, element-out, experiment-out, inner folds, leak detection); `test_real_splits` on the real nuclei for all four schemes |
| T2.2 scaler | Hypothesis property test over random group layouts (40 examples): the fold scaler equals a train-only fit, and poisoning test features changes nothing |
| T2.3 metrics, windows | hand-computed χ²/N, ln-RMS, ln-bias, coverage and width; window boundaries at Sₙ+3, E₁−Γ₁/2 and S₂ₙ exactly; deformed peak window |
| T2.4 bootstrap, paired | constant → zero width; N(0,1) mean interval ≈ ±1.96/√n; identical models → not significant; +10 % model → ln-bias = ln 1.1, significant, Wilcoxon p < 0.001 |
| T2.5 windows | `assign_windows` takes only energies, thresholds and SMLO-systematics parameters (signature test) |
| T2.6 run record | config round trip, 8 kinds of invalid config, shipped configs valid, run-dir completeness; the real end-to-end run is complete |
| T2.7 normalisation | synthetic case with hand-computed change (−3.9 %) and an applied→not-applied switch; real report: 2,112 rows over 3 schemes; recomputation equals `normalisation_groups.csv` |
| Leakage decision | recorded: D15, `fold_normalisation = true` by default; `test_shipped_configs_are_valid` enforces it |
| Metric code vs independent script | per-nucleus ln-RMS of SMLO-sys σ_abs in the `gdr_source_comparison` window equals `gdr_source_comparison.csv` for every nucleus (relative 10⁻¹²): `test_metric_code_matches_independent_gdr_comparison` |
| End to end | `nnxs train configs/baseline_smlo_sys.toml` in 12 s: 14,561 out-of-fold predictions, each nucleus once, complete record, 39 lanthanide plots with an energy axis |

**First baseline numbers** (SMLO-systematics σ_abs as σ(γ,n), fold-normalised, 5-fold,
median ln-RMS over nuclei with 95 % CI):

| Window | Value |
|---|---|
| W1 threshold | 0.30 [0.28, 0.34] |
| W2 flank | 0.15 [0.12, 0.19] |
| W3 peak | 0.18 [0.16, 0.21] |
| W4 above S₂ₙ | 0.81 [0.74, 0.89] |

As physics predicts, the baseline is good where σ(γ,n) ≈ σ_abs. It fails above S₂ₙ,
where (γ,2n) takes flux, and is worse at threshold (γ/n competition). These are the
numbers the BB-NN of Phase 3 must beat.

**Doc checks (Phase 2), done** (in `docs/references.md`):
- scikit-learn 1.9.1: `GroupKFold` balances points, not groups, hence the own outer
  assignment; `StandardScaler` gives constant columns scale 1 (tested).
- SciPy 1.18.1 `wilcoxon`: defaults `zero_method='wilcox'` (drops zeros), `method='auto'`.
- Percentile bootstrap (Efron & Tibshirani 1993), tested on known answers.
- D'Agostini (1994): the per-point χ² treats the correlated normalisation part as
  independent. This is accepted for the metric; models handle it with the data-set random
  effect (§B).

---

## Phase 3: Black-box NN (BB-NN), corrected thesis approach (question 2a)

**Scientific question:** how well does a point-wise network σ = f(x_nucleus, E) predict
σ(γ,n) for nuclei it has not seen, when its inputs are data-independent physics quantities?

### 3.1 Thesis-protocol replica (diagnostic, small)

- Train the thesis architecture on the thesis nuclei:
  - dense layers of 64–256 units, ReLU/ELU/Swish, dropout 0–0.3;
  - linear output on log1p(σ), MSE loss;
  - Sm-149 held out.
- Do this twice: (i) with `leaky_expgdr` features, (ii) with `core`.
- Then run the same two models under leave-nucleus-out CV.
- **Purpose:** quantify (a) the leakage effect and (b) how optimistic the single held-out
  nucleus is. This gives the evidence for the corrections in the write-up.
- **Not** used for any final claim.

### 3.2 Corrected BB-NN

**Model and loss:**
- **Inputs:** the `core` feature set, standardised per fold. The heavy-tailed point features
  (σ_abs, ρ) are already in log form or are log1p-transformed.
- **Architecture:** a multilayer perceptron (MLP) with 2–4 hidden layers of 32–256 units,
  SiLU activations, LayerNorm optional, dropout 0–0.2, and AdamW weight decay.
  - Parameter count: kept ≲ 50k, given 107 groups.
- **Output:** μ = softplus(f(x)) in mb, which guarantees σ ≥ 0.
- **Below threshold:**
  - there are no training points below Sₙ;
  - at prediction time σ(E < Sₙ) := 0 exactly, as a hard mask: this is physics, not a learned
    quantity;
  - test T3.4 checks that the unmasked network output is small just above Sₙ, i.e. the network
    learned the threshold onset.
- **Loss:** a per-nucleus-balanced χ²,
  L = Σ_n (1/N_n) Σ_{i∈n} (μ_i − σ_i)² / (dσ_i² + (r·σ_i)² + s₀²).
  - r = 0.05 is a relative floor, so points with tiny quoted errors do not dominate.
  - s₀ = 1 mb is an absolute floor, which protects near-zero points.
- **Ablation loss:** MSE on ln(σ + 1 mb), close to the thesis.
- **Training:**
  - early stopping on the *inner-validation* loss (grouped), never on the training loss
    (thesis bug);
  - max 2,000 epochs;
  - full batch, or mini-batches of 1,024 drawn nucleus-balanced.

**Hyper-parameter optimisation:**
- nested: Optuna TPE, 40–60 trials per outer fold;
- objective = mean inner-fold *validation* χ²/N per nucleus;
- search space: learning rate 1e-4–1e-2 (log), depth, width, dropout, weight decay
  1e-6–1e-2 (log), r ∈ {0.03, 0.05, 0.1}.

**Seeds:** 5 seeds per configuration. Report mean ± std over seeds *and* the bootstrap CI over
nuclei.

**Baselines** (all evaluated on the same folds and windows):
1. **Analytic:** σ_abs,SMLO-sys(E) · Θ(E − Sₙ), with a P_n factor of 1 below S₂ₙ and the TALYS
   `global` branching above it.
2. **Default TALYS** (`default`). Mark it as leaky (A.2-5).
3. **TALYS `global`**.
4. **TALYS ld1/2/5/7** (`global_ldN`).
5. **Gradient-boosted trees** on the same features (`HistGradientBoostingRegressor`). A strong
   tabular non-NN baseline: if the NN cannot beat it, say so.
6. **The thesis replica** (3.1).

**Ablations** (each one: 5 seeds, nucleus-level paired bootstrap against `core`):
- Remove feature groups one at a time: identity, deformation, GDR-sys, σ_abs point features,
  LD per nucleus, LD per point, residual-role features. Do the same with whole *correlated
  blocks* removed together: identity + thresholds; GDR-sys + σ_abs.
- Add `core+micro`, and `core+fitted_ld` (on the covered subset).
- Data filters: `all` / `no_flagged` / `no_brems`. Facility normalisation on or off.
- Loss: χ² against log-MSE.
- **Interpretation rule:** a physics statement ("the network uses LD information") is made
  only if removing the group *significantly* worsens held-out error in the window where
  physics says it should matter (LD → W1; GDR → W3). Raw SHAP values are not used as evidence
  (README §3.5). Grouped permutation importance under CV may be shown, as a description only.

**Final model and predictions:**
- Refit on all data with the selected hyper-parameters, as an ensemble (Phase 4).
- Predict on a 0.05 MeV grid from Sₙ to 30 MeV for the 39 measured lanthanides and the 16
  unmeasured ones.
- Write `predictions/bbnn_<run_id>.parquet`.

### 3.3 Tests (Phase 3)

| ID | Test |
|---|---|
| T3.1 | Overfit smoke test: on a 3-nucleus fixture, the network reaches χ²/N < 1.5 on training data within N epochs. This proves the network and loss can fit. |
| T3.2 | Loss unit tests: the per-nucleus balancing (doubling a nucleus' points does not change its weight); the floors; the gradient is finite at σ = 0. |
| T3.3 | Positivity: outputs ≥ 0 for random inputs, including outside the training range. |
| T3.4 | Threshold: the prediction is exactly 0 below Sₙ (mask), and continuous at Sₙ: \|σ(Sₙ+0.05)\| < 10 % of the peak (a sanity bound, not a physics constant) for every lanthanide in the final model. |
| T3.5 | Early stopping monitors the inner-validation loss. Assert on the callback's monitored quantity (a regression test for the thesis bug). |
| T3.6 | HPO objective = validation metric. Assert that the test-fold indices never reach the HPO objective (instrument the data loader). |
| T3.7 | Reproducibility: the same config and seed give identical metrics (CPU, deterministic). |
| T3.8 | Prediction-set physics sanity, for every unmeasured lanthanide: ∫σ(γ,n) dE (Sₙ–30 MeV) ≤ 1.5 × TRK; the σ(γ,n) peak lies in [Sₙ + 1, E_hi + Γ_hi/2] (W3 or below it: for nuclei with low S₂ₙ the (γ,n) peak is cut off by (γ,2n), e.g. Ce-142 peaks at 13.0 MeV in TALYS); there are no NaN values; a smooth isotopic trend: the predicted ∫σ dE of each unmeasured isotope lies within the range of its measured neighbours ± 3σ_model, otherwise a WARNING is logged and it is listed in the report. |
| T3.9 | The baselines reproduce independent numbers: the analytic baseline's W1–W3 ln-RMS matches `gdr_source_comparison.csv` within 0.01. |

**Doc checks (Phase 3):**
- PyTorch (pinned): `softplus` numerics, AdamW's weight-decay convention (decoupled:
  Loshchilov & Hutter 2019), the determinism flags in use;
- Optuna (pinned): the TPE sampler's seeding, pruner behaviour with grouped CV, and that the
  study objective sees only inner-fold scores;
- the thesis's network (layers, activations, ranges, loss, held-out nucleus), checked
  against both `docs/sources/thesis.pdf` and the thesis code on `origin/main`, for the replica (3.1).
  Where they disagree (learning rate 0.1–0.3 in the text vs 1e-4–1e-2 in the code), the
  replica follows the code and records the discrepancy;
- the Wigner threshold law and the TRK sum rule used in T3.4/T3.8, cited (Blatt &
  Weisskopf; Berman & Fultz, RMP 47, 713 (1975)).

**V&V gate:**
- report `reports/bbnn_cv.md` with metrics per window, element-out and experiment-out
  results, CIs, the ablation table, and baseline comparisons;
- the thesis replica shows the leakage and optimism effects quantitatively;
- every claim in the report is backed by a paired test;
- plots exist for all 39 measured lanthanides as held-out predictions, and for the 16
  unmeasured ones.

---

### 3.4 Status (2026-12-08, 14:00): done, and what remains

**Nothing is committed yet.** All code below passes `ruff check`, `ruff format --check`
and `ty check`; the unit tests pass (251 + the new ones, run file by file during the
runs). The full `uv run pytest` (with the `data`/`slow` integration tests) has not been
run since, because of the machine load.

#### Done: code

- `models/nn.py` (`BBNNModel`, `ThesisMLP`), `models/hpo.py` (`TunedBBNN`,
  `ThesisReplica`), `models/gbt.py` (`GBTModel`), as described in the earlier status,
  plus:
  - the thesis replica tunes activation and dropout per layer, as the thesis code does
    (D16);
  - `route_optuna_logging`: Optuna stops propagating to our logs once it configures
    itself; its warnings now reach the log files (test);
  - each tuning trial is logged at DEBUG; `fold_winners`, `select_fixed_params` and
    `nnxs select-params` turn a tuned run into `configs/bbnn_core.toml` and
    `reports/bbnn_tuning_folds.csv`.
- `models/talys_baseline.py` (item 10, built early because `default`/`global` were
  complete): `TalysBaseline` (any variant, log-linear interpolation onto the data
  energies, `default`/`ldN` flagged LEAKY) and `AnalyticBaseline` (SMLO-sys σ_abs ×
  P_n, P_n = 1 below S₂ₙ, clipped TALYS `global` branching above). Model kinds `talys`
  and `analytic`.
- `models/training.py`:
  - every fold runs with one native thread (`threadpoolctl`): before this, each GBT
    worker used ~300 % CPU and the unit tests took 226 s instead of 30 s;
  - `nnxs train --scheme` overrides the split, so one config covers all three schemes;
  - ablation mechanics in `[data]`: `train_filter` (a point filter on the training rows
    only, so the model is scored on the same held-out points as the reference) and
    `train_on_raw` (train on un-normalised σ; `models/data.with_raw_targets`);
  - the default Z range no longer logs a spurious "beyond the built data" warning.
- `models/data.py`: point filter `fitted_ld_covered` (the covered subset of the
  `core+fitted_ld` ablation).
- `evaluation/report.py`, `nnxs report <spec>`: models = config name × scheme, seeds
  averaged per nucleus, median over nuclei with a bootstrap CI, seed mean ± std, paired
  difference against a reference (bootstrap CI + Wilcoxon), per-section references;
  writes Markdown and CSV. Spec: `configs/reports/bbnn_cv.toml` → `reports/bbnn_cv.md`.
- `models/predict.py`, `nnxs predict <config> --seeds`: refit a seed ensemble on all
  data, build a 0.05 MeV grid from Sₙ to 30 MeV for the 55 lanthanides (same feature
  code as the training points), write `predictions/<name>_<UTC>/` with the members, the
  mean and std, `checks.csv` (T3.4 continuity, T3.8 TRK ≤ 1.5, peak window, isotopic
  smoothness, finiteness, positivity) and one plot per nucleus (`plots.plot_prediction`).
- `scripts/phase3_runs.sh <stage>` (`baselines`, `ld`, `tune`, `select`, `bbnn`,
  `ablations`, `thesis`, `report`, `predict`) and `scripts/make_ablation_configs.py`
  (17 ablations of `bbnn_core`, each changing one thing).
- Configs: `bbnn_core_tuned`, `bbnn_core` (selected), `analytic_global`, `baseline_d1m`,
  `talys_default`, `talys_global`, `talys_global_lanthanides`, `talys_global_ld2`–`ld7`
  (Z 57–71), `thesis_mlp_leaky`, `thesis_mlp_core`, `configs/ablations/*.toml`.
- `threadpoolctl` declared as a dependency (`uv.lock`: only the declaration changed);
  `/predictions/` git-ignored.

#### Done: tests

| ID | Test |
|---|---|
| T3.1 | `test_overfit_three_nuclei` (χ²/N < 1.5 on training data) |
| T3.2 | `test_doubling_a_nucleus_does_not_change_its_weight` (hand value 13.75), `test_floors_enter_the_variance`, `test_gradient_is_finite_at_zero_cross_section`, `test_log_mse_ablation_loss_is_balanced_and_finite` |
| T3.3 | `test_outputs_are_positive_far_outside_the_training_range` |
| T3.4 | `test_prediction_is_exactly_zero_below_threshold` (mask); continuity on the final model is in `predict` checks (`ok_threshold`) |
| T3.5 | `test_early_stopping_monitors_the_validation_loss` (best epoch = argmin of the validation loss; restored weights reproduce it) |
| T3.6 | `test_tuning_touches_only_the_outer_training_rows` |
| T3.7 | `test_same_seed_gives_identical_predictions`; `test_jobs_do_not_change_predictions` (integration); **real run**: `bbnn_core_untuned` with `--jobs 3` and `--jobs 1`, all 14,561 predictions bit-identical |
| T3.8 | `test_nucleus_checks_flag_trk_peak_and_smoothness`, `test_grid_starts_at_threshold_and_ends_at_30_mev`; to be applied to the final ensemble |
| T3.9 | `test_analytic_baseline_matches_independent_gdr_comparison` (integration; below S₂ₙ the analytic baseline equals SMLO-sys exactly) |
| other | TALYS baselines and interpolation (incl. a Hypothesis property test), report, parameter selection, ablation mechanics, `--seeds`/`--scheme`, device errors, GBT, thesis search space per layer, AdamW decoupling, softplus stability, Optuna log routing, shipped configs (leaky only for `thesis_mlp`) |

**Doc checks (Phase 3)**, recorded in `docs/references.md` ("Phase 3"): softplus
(PyTorch 2.15.0), AdamW decoupled decay (Loshchilov & Hutter 2019; tested),
determinism across worker processes, threadpoolctl, Optuna 5.0.0 TPE seeding and
`MedianPruner` semantics, the thesis network against its code (D16, D17, learning-rate
discrepancy), Wigner law and TRK citations, log-linear interpolation.

#### Done: runs (in `runs/`, git-ignored; seeds 1–5 unless noted)

- **Smoke runs** `gbt_core` and `bbnn_core_untuned` (seed 1; T3.7 check above).
- **Baselines** on nucleus 5-fold, element-out and experiment-out: `baseline_smlo_sys`,
  `baseline_d1m`, `talys_default`, `talys_global`, `analytic_global` (75 runs).
- **Thesis replica**: `thesis_mlp_leaky` and `thesis_mlp_core` × {Sm-149 split,
  5-fold over the 10 thesis nuclei} (20 runs).
- **Nested tuning** `bbnn_core_tuned` (20 trials, 3 inner folds, 5 outer folds; 6 h 10 min
  with 3 workers under TALYS load). Fold winners (`reports/bbnn_tuning_folds.csv`):

  | Outer fold | Inner score | Hidden | Dropout | LR | Weight decay | r |
  |---|---|---|---|---|---|---|
  | 0 | **4.79** | 4 × 224 | 0.16 | 5.5e-3 | 2.1e-5 | 0.05 |
  | 1 | 6.23 | 3 × 160 | 0.08 | 2.3e-3 | 6.6e-6 | 0.03 |
  | 2 | 6.25 | 4 × 192 | 0.04 | 3.6e-3 | 5.6e-3 | 0.03 |
  | 3 | 6.93 | 3 × 128 | 0.11 | 7.6e-3 | 1.2e-5 | 0.03 |
  | 4 | 6.34 | 3 × 224 | 0.19 | 3.7e-3 | 2.4e-3 | 0.05 |

  Stable: 3–4 layers of 128–224 units, LR 2–8e-3, dropout 0.04–0.19. Weight decay
  varies over three decades (the score barely depends on it). `configs/bbnn_core.toml`
  = fold 0's winner (the planned rule). Fold 0's inner score is an outlier (easier
  inner nuclei, probably), but its parameters lie inside the others' range.
- A **partial report** `reports/bbnn_cv.md` (baselines, thesis replica, untuned BB-NN)
  was generated; it is regenerated at the end.

#### Results so far (provisional; median ln-RMS over nuclei, nucleus 5-fold)

| Model | W1 | W2 | W3 | W4 |
|---|---|---|---|---|
| **BB-NN tuned, nested** (1 seed) | 0.30 [0.27, 0.33] | 0.16 [0.13, 0.19] | 0.18 [0.16, 0.20] | 0.56 [0.46, 0.72] |
| BB-NN untuned (1 seed) | 0.31 | 0.18 | 0.20 | 0.58 |
| GBT (1 seed) | 0.27 | 0.18 | 0.16 | 0.54 |
| SMLO-sys σ_abs | 0.31 | 0.14 | 0.19 | 0.82 |
| TALYS `global` | 0.28 | 0.14 | 0.19 | 0.89 |
| analytic (σ_abs × TALYS P_n) | 0.31 | 0.14 | 0.18 | 0.91 |
| TALYS `default` (LEAKY) | 0.29 | 0.20 | 0.16 | 0.73 |
| D1M σ_abs | 0.33 | 0.21 | 0.19 | 0.95 |

Element-out and experiment-out give the same picture within a few hundredths.

Provisional reading (to be confirmed by the paired tests):
- below S₂ₙ the BB-NN is **not better** than the zero-parameter physics baselines
  (SMLO-sys and TALYS `global` are slightly better in W2); it is clearly better only
  above S₂ₙ, where those baselines fail;
- the trees match the network everywhere;
- the analytic baseline is *worse* than plain σ_abs above S₂ₙ, because TALYS's
  branching under-predicts there (D19);
- thesis replica, W1: Sm-149 held out 1.18 (core) vs 0.57 (leaky); 5-fold over the 10
  thesis nuclei 0.58 vs 0.54. The leaky feature makes the single held-out nucleus look
  far better, and the single-nucleus numbers vary strongly with the seed (per-seed W1
  0.43–0.83, leaky).

#### Remaining items, as done (2026-12-08 19:12 → 2026-12-09)

All runs: `runs/` and `predictions/` (git-ignored; `scripts/make_release_archive.py`
archives them). Logs: `logs/phase3_*_20261208*.log`, `logs/thermal_20261208.log`.

1. **Fixed BB-NN and GBT**: done (30 runs, 19:12–22:33, two parallel streams).
2. **Ablations**: done (85 runs, 19:12–22:47). The paired-difference caveat is under
   "Findings" below.
3. **TALYS LD baselines**: done. The final `talys-parse` (all 1,071 runs ok) passes with
   7 documented physics exceptions (D18, resolved). `ld` stage: 35 runs, 23:43–23:53.
4. **Report**: `reports/bbnn_cv.md` (regenerated 2026-12-08 23:58, all sections filled).
   Every claim in the README Phase 3 note is taken from a paired test in it.
5. **Final ensemble and predictions**: `predictions/bbnn_core_20261208T170014Z/`.
   Summary in `reports/bbnn_predict_checks.md` and `.csv`: 55/55 pass TRK, peak,
   finiteness and positivity; 4 threshold and 4 smoothness flags, analysed there.
6. **Gate**: see §3.5.
7. **D19**: diagnosed (D19 row): a 1n/2n sharing difference; the cause (data sorting vs
   TALYS pre-equilibrium) is not settled.
8. **EGSM TALYS variants**: done. 220 runs (23:42–01:28, 6 jobs, thermally throttled),
   all ok; parse passes with 19 new documented exceptions (D20); `egsm` stage (20 runs);
   report section "TALYS explicit collective enhancement". Results: README "Phase 3" and
   §1.0a.

#### Findings from the runs (details: `reports/bbnn_cv.md`, README "Phase 3")

- **Below S₂ₙ the BB-NN does not beat zero-parameter physics.** SMLO-sys and TALYS
  `global` tie in W1 and W3 and are better in W2, in all three schemes.
- **Above S₂ₙ the BB-NN beats the baselines** when elements or experiments are held out.
  In k-fold the difference is not significant.
- **GBT ≥ BB-NN** in k-fold and experiment-out; tied in element-out.
- **Heavy tail in W4.** `bbnn_core` (the tuned 4 × 224 configuration) fails above S₂ₙ on
  ~8 non-lanthanide nuclei (Pb-207 ln-RMS 3.1, Mo-92 2.5, Mo-100, Mo-94, Sn-119, Sn-124,
  Cs-133, Ce-140), in all 5 seeds. Every ablation avoids these failures, so the *mean*
  paired Δ in W4 and "all" favours every ablation (−0.15 to −0.29), while the *median*
  paired difference is ~−0.02. **Follow-ups:**
  - (a) the report should also show the median paired difference (Phase 6);
  - (b) W4 ablation verdicts are not interpreted;
  - (c) the W4 extrapolation of the selected configuration is fragile, to be revisited
    with the Phase 4 ensemble (epistemic variance should flag these nuclei).
- **Ablations in the physics windows:**
  - dropping point-wise LD makes W1 worse (+0.011);
  - dropping the GDR systematics improves W3 (−0.011);
  - adding D₀-fitted LD makes W1 worse (+0.06, covered subset).
- **TALYS LD models (W1):** ldmodel 1 is as good as or better than every other ldmodel.
  In W4, ld6 is better (−0.17) and ld3 worse (+0.12).
- **Thesis replica:** with Sm-149 held out, W1 is 0.57 (leaky) vs 1.18 (core); in 5-fold
  over the thesis nuclei, 0.54 vs 0.58.
- **Prediction checks:**
  - the threshold flags are physics-consistent (TALYS gives 0.09–0.10 for the same
    nuclei);
  - odd-A nuclei sit 10–20 % above their even neighbours, which TALYS does not show:
    mostly a network effect, to be checked with Phase 4 uncertainties.
- `baseline_smlo_sys` has 6 seeds in k-fold: the Phase 2 run
  `20261207T192453Z_baseline_smlo_sys` (seed 20261208) is indexed as a sixth seed. A
  parameter-free baseline differs between seeds only through the fold normalisation, so
  the medians are unaffected (seed spread 0.005). Delete or keep that run deliberately
  before the final report.

**Cost (measured, 2026-12-08).** Items 1, 2 and 5 took 3 h 35 min with 11 workers in two
streams (`bbnn_core` experiment-out alone: 2 h 16 min). With 6 TALYS jobs, the CPU
(Ryzen 7 7840HS) runs at 98–100 °C. The thermal guard pauses half the heavy processes at
≥ 97 °C for ≥ 5 min (`logs/thermal_20261208.log`).

---

### 3.5 Phase 3 result and gate (2026-12-09, 01:40)

**Gate: passed, except for the commit, which is left to the user.**

- **Tests:** `uv run pytest` (with the `data`, `slow` and `talys` integration tests and
  TALYS installed): **320 passed** in 84 s (log: `logs/phase3_gate_pytest_20261209*.log`).
  `ruff check`, `ruff format --check` and `ty check` are clean.
- **First full run: 2 failures, both fixed:**
  1. `test_rebuild_is_byte_identical_to_data_processed`. The Phase 4 code adds
     `norm_dataset_rel_unc` at build time, and the stored tables predated it. A scratch
     rebuild showed the same 14,561 rows, every existing column identical, and one added
     column. `nnxs build` was then rerun (the test's documented remedy). Old SHA-256
     (recorded in tonight's run provenance):
     - `bbnn_points.parquet` `2a47cf1d…64219`
     - `gamma_n_points.parquet` `f08feefb…4abe`

     New SHA-256:
     - `bbnn_points.parquet` `8cdec63b…f13f`
     - `gamma_n_points.parquet` `c9a76bc2…3ff`

     Tonight's runs therefore saw identical content.
  2. `test_talys_baselines_cover_every_measured_nucleus`. TALYS returns exactly 0 at
     its 8.500 MeV node for Sn-124 (13 keV above its own threshold of 8.488 MeV; 11 mb at
     8.537 MeV), and two Sn-124 data points sit at 8.500 MeV. This predates tonight: the
     full suite had not been run since Phase 3 began. The test now exempts points within
     0.05 MeV of Sₙ, documented in its docstring.
- **Tests changed (D20):**
  - `test_level_density_barely_changes_photoabsorption_with_global_psf` replaces the
    exact-identity test;
  - `test_physics_invariants_hold_for_every_run` asserts that no failure goes beyond
    the documented exceptions.
- **Reports:** `reports/bbnn_cv.md` / `.csv` (10 sections), `reports/bbnn_predict_checks.md`
  / `.csv`, `reports/talys_ld_sensitivity.csv`.
- **README:** "Phase 3: BB-NN (results)", in which every claim is taken from a paired
  test in `reports/bbnn_cv.md`.
- **Open follow-ups (none blocks Phase 4):**
  - the report should also show the median paired difference (W4 heavy tail; §3.4
    "Findings");
  - D19's cause (data sorting vs TALYS);
  - the odd-A smoothness flags;
  - whether to keep the Phase 2 `baseline_smlo_sys` run that is indexed as a sixth seed.

## Phase 4: Uncertainty quantification

**Approach:** see §B.

### 4.1 Implementation

- Heteroscedastic head: the network outputs (μ, log s²).
- Likelihood: the Gaussian NLL with total variance dσ² + s² + (floors)², plus the data-set
  normalisation random effect:
  - c_d is a learned per-data-set scalar with a log-normal prior centred on the facility
    factor, with width τ_g from `normalisation_groups.csv`; 10 % where unnormalised;
  - c_d is never used for prediction.
- Deep ensemble: M = 10, different seeds and a nucleus-level bootstrap. The predictive
  mixture is a mean and a total variance (the law of total variance gives epistemic +
  aleatoric).
- Comparisons on identical folds: MC-dropout (T = 100); last-layer Laplace (GGN, prior
  precision tuned on inner folds); optional NUTS on a small MLP (≤ 2 × 32 units, 4 chains,
  R̂ < 1.01, effective sample size > 400).
- Recalibration, if needed: fit a scalar variance temperature on inner folds. Alternatively,
  use split conformal over nuclei (with K nuclei held out, the quantile of per-nucleus
  normalised scores), which gives a finite-sample guarantee under exchangeability of nuclei.

### 4.2 Tests and V&V

| ID | Test |
|---|---|
| T4.1 | Synthetic calibration: on synthetic data generated with known heteroscedastic noise and known per-data-set offsets, the 68 / 95 % intervals cover 68 ± 3 / 95 ± 2 % of points. The fitted c_d recover the truth (correlation > 0.9). |
| T4.2 | Random-effect sanity: if one data set is scaled by 1.3 in the training data, its c_d is about 1.3 and the predicted μ for that nucleus moves by ≪ 30 %. |
| T4.3 | Ensemble variance increases away from the training data: predictions for Z outside the training range (a synthetic input) have a larger epistemic variance than those inside. |
| T4.4 | NUTS diagnostics are enforced (R̂, effective sample size, divergences = 0), or that run is rejected. |
| T4.5 | Conformal coverage on the toy data: the guarantee holds over 200 random splits. |

**Doc checks (Phase 4):**
- deep ensembles (Lakshminarayanan et al., NeurIPS 2017): the predictive mixture variance
  formula;
- `laplace-torch` (Daxberger et al., NeurIPS 2021; pinned version): the meaning of the
  GGN/last-layer options and how the prior precision is optimised;
- Pyro NUTS: the diagnostics' definitions (R̂, effective sample size, divergences);
- split conformal prediction with groups as exchangeable units (Angelopoulos & Bates,
  arXiv:2107.07511): the finite-sample quantile correction ⌈(n+1)(1−α)⌉/n. Test it on a
  toy example with a known coverage;
- the facility normalisation uncertainties τ_g: check their definition in
  `compute_normalisation` (1.253 · 1.4826·MAD / √n is the standard error of a median,
  valid for Gaussian spread) before using them as prior widths.

**V&V gate:**
- reliability diagrams and coverage tables per window, for nucleus-out *and* element-out;
- the chosen method has nucleus-level coverage within ±5 % (68 %) and ±3 % (95 %) of nominal
  on outer folds, after any recalibration fitted only on inner folds;
- the BNN-versus-ensemble decision is recorded with its evidence;
- the uncertainty budget per window (aleatoric / normalisation / epistemic) is reported.

---

### 4.3 Status (2026-12-08, 22:05): done, and what remains

Built in the worktree `../Neural_Network_Nuclear_CrossSection-phase4` (branch
`feature/phase4-uq`, from `2643973`) while the Phase 3 runs used the main checkout.
Nothing in it has been run on real data yet.

#### Done: code

- `models/uq.py`:
  - `HeteroscedasticBBNN` (kind `bbnn_hetero`): two softplus outputs, μ (mb, 0 below Sₙ)
    and the model-error sd s. Likelihood y ~ N(c_d μ, dy_stat² + s² + s0²), with
    log c_d ~ N(0, τ_d²) and one c_d per training data set.
  - `DeepEnsemble` (kind `bbnn_ensemble`): M members with seeds seed·1000 + m. Each member
    is fitted on a bootstrap over training nuclei, with the multiplicities as weights, and
    early-stopped on its out-of-bag nuclei. The mixture is summarised as `pred_mb`,
    `pred_sd_model`, `pred_sd_epistemic` and `pred_sd` (law of total variance).
  - `MeasurementModel`: the sd of a *measured* point of a new data set around μ,
    sd² = pred_sd² + dy_stat² + (τ_d μ)² + s0². Calibration is checked against this.
- `evaluation/calibration.py`:
  - coverage per point and per nucleus (each nucleus counts once), nucleus-balanced NLL
    and reliability curve;
  - variance temperature (closed form, T² = balanced mean of z²);
  - split conformal over nuclei. The score is the (1−α) quantile of |z| within a nucleus,
    with the finite-sample threshold ⌈(K+1)(1−α)⌉.
- `models/synthetic.py`: synthetic tables with known c_d, model error and statistical
  error.
- `datasets/photoneutron.apply_normalisation` adds `norm_dataset_rel_unc` (see the first
  decision below). `normalisation_check` drops it before renormalising.
- `configs/bbnn_ensemble.toml`: bbnn_core's network, 10 members, random effect on.

#### Decisions and findings (recorded in `docs/references.md`, "Phase 4")

1. **The prior width τ_d is not `norm_factor_rel_unc`.** That column is the standard
   error of the group median, 1.253·spread/√n: the uncertainty of the factor. One data
   set scatters around the group factor by the between-experiment spread itself, so
   τ_d = √(spread² + SE²). For example, (1USALRL)|ARAD has SE 5.6 % but τ_d ≈ 14 %.
   Using the SE would have made the prior ~√n too tight. This is the doc check of §4.2
   on τ_g, now resolved.
2. **The normalisation is counted once.** The likelihood uses dy_stat = d_σ · factor and
   not `dy`, which already contains the factor uncertainty. The normalisation enters
   only through c_d (or τ_d·μ for a new data set). Remaining approximation: EXFOR
   uncertainties sometimes include a systematic part.
3. **c_d is profiled (MAP), not marginalised.** The prior of c_d gets the weight of its
   data set's points, so within a data set the likelihood/prior balance is that of the
   unweighted posterior.
4. **Fixed widths.** τ_reference = 0.03 (LCS) is a choice, not yet checked against the
   LCS papers' systematic uncertainties. Group widths are floored at τ_reference.
   τ_unnormalised = 0.10 is the plan's value. **Check before the real runs:** the n = 1
   (unusable) groups in `normalisation_groups.csv` (16 groups) have ratios 0.77–1.41
   (log-sd 0.15; robust 0.07, so a few outliers): 10 % may be too narrow for some.
5. **β-NLL** (Seitzer et al., ICLR 2022) is implemented as an option, default β = 0
   (the plan's Gaussian NLL). On the synthetic data, β = 0 and 0.5 calibrate equally.
   On the real data it is chosen on inner folds.
6. **Conformal score per nucleus** = the (1−α) quantile of its |z|. Guarantee: with
   probability ≥ 1−α, a new nucleus has at least a fraction 1−α of its points covered.
   This is stronger, and more conservative, than marginal coverage.

#### Done: tests (single core; 274 unit tests pass in the worktree)

| ID | Test | Result |
|---|---|---|
| T4.1 | `test_synthetic_calibration`: 5 members on 45 synthetic nuclei; 44 new nuclei × 12 new data sets (7,920 points) | coverage 68.5 % / 94.3 % (68 ± 3 / 95 ± 2 required); model-error sd ratio to the truth 1.00; corr(log c_d, truth) 0.98 |
| T4.2 | `test_a_mis_normalised_data_set_is_absorbed_by_its_factor`: one data set × 1.3 | c_d ratio 1.3 ± 0.08; μ of that nucleus moves < 5 %. Without the random effect the curve moves more (tested) |
| T4.3 | `test_epistemic_variance_grows_outside_the_training_range` | relative epistemic sd at A = 260 > 2 × that at A = 150 |
| T4.5 | `test_conformal_coverage_over_random_splits` (t₃ errors, per-nucleus scales, 200 splits) | mean hit rate in [1−α, 1−α + 1/(K+1)] ± 0.02; covered nuclei have point coverage ≥ 1−α |
| other | law of total variance; bootstrap over nuclei (disjoint OOB, multiplicities, determinism); multiplicity doubles a nucleus's weight; zero below Sₙ; same seed gives the same predictions; τ_d rules and floor; dy_stat excludes the normalisation; parameter validation; shipped config builds the model; `norm_dataset_rel_unc` = spread ⊕ SE (by hand) | pass |

#### Decisions of 2026-12-09 (user)

1. **Inner-fold calibration = the bootstrap (out-of-bag) shortcut.** The variance
   temperature and the conformal scale are fitted on each outer fold's *out-of-bag*
   predictions: for every training nucleus, the mixture of the members whose bootstrap did
   not contain it (~M/e ≈ 3.7 of 10 members; Breiman 1996, Efron & Tibshirani 1997). No
   nested refits. **Stated explicitly wherever it is used** (report, README), with its two
   approximations: (i) the OOB mixture has fewer members than the full ensemble, so its
   epistemic part is noisier; (ii) each member early-stops on its own OOB nuclei, so its OOB
   error is slightly optimistic. **True nested CV stays possible later**: stage `nested` of
   `scripts/phase4_runs.sh` (the plan's original procedure, ~5× the cost); one check of the
   shortcut against it is run on nucleus k-fold, seed 1. Code: `DeepEnsemble` writes
   `oob_predictions.parquet` and `member_predictions.npz` per fold
   (`test_out_of_bag_*`).
2. **Experiment-out: seed 1 only** (10 members). Seeds 2–5 can be added later
   (`EXPERIMENT_SEEDS=2,3,4,5 scripts/phase4_runs.sh experiment`).
3. **Last-layer Laplace is hand-written** (GGN on the last layer, closed form), checked
   against `laplace-torch` on a fixed-noise case, which is added as a pinned dev dependency.
4. **NUTS is run** (not skipped): nucleus k-fold, seed 1, network ≤ 2 × 32. Diagnostics:
   rank-normalised split R̂ < 1.01 and rank-normalised ESS > 400 with ≥ 4 chains (Vehtari
   et al., Bayesian Analysis 16, 667 (2021), §2, read), divergences = 0. **Pyro's own
   `summary()` reports the classic split Gelman–Rubin R̂, not the rank-normalised one**
   (Pyro docs, `MCMC.summary`, read 2026-12-09), so the rank-normalised statistics are
   computed separately and tested against a reference implementation.
5. **Thermal limit:** at most 6 parallel workers (Phase 3 reached 100 °C with 7–8). With 5
   workers the CPU still reached 92–95 °C within ~5 min of every resume (3 throttles in the
   first 30 min, `logs/thermal_20261209.log`), so from 05:06 the runner uses **4 workers**
   and the guard pauses half the workers after **two** readings ≥ 88 °C (was three ≥ 90 °C),
   resuming at ≤ 80 °C after ≥ 5 min.

#### Decision 4 resolved: the normalisation widths (2026-12-09, `docs/references.md`)

- **τ_reference 0.03 → 0.05.** Two NewSUBARU budgets were read: 3 % flux, 3 % neutron
  efficiency, 0.25–0.5 % thickness (Gheorghe et al., arXiv:2609.25984, §III) and 3 % / 3 %
  / 1 % thickness and spectrum (Gheorghe et al., arXiv:2403.11547, §III.3), i.e. 4.3–4.4 %
  in quadrature. 42 of our 79 reference data sets quote statistical errors only, so
  τ_reference must carry the whole systematic; 3 % was below the published budget.
  Rounding up to 0.05 is a **choice**: 55 of the 79 sets predate 2016 (earlier detector
  set-ups, budgets not read) and a few are SLEGS or activation data. (A first reading of a
  search snippet suggested a further 5 % ring-ratio term; the paper shows it applies to the
  average neutron *energy* only, not to σ. Corrected before use.) Sensitivity evidence:
  the c_d posterior check below.
- **τ_unnormalised 0.10 → 0.15.** The 47 unnormalised data sets are mostly single
  bremsstrahlung experiments (32). Three estimates agree: the 16 single-experiment groups
  scatter around the reference with log-sd 0.15; facility offsets (log-sd 0.13) ⊕ the
  typical within-facility spread (median τ_d 0.17) gives ~0.21; IAEA-2019 §V.A gives
  Saclay/Livermore integrated ratios 0.76–1.34 over 19 nuclei and neutron-yield differences
  "by up to 10% on average" (Kawano et al., NDS 163, 109 (2020), read).
- **Posterior check** (in the calibration report): the fitted c_d of reference and
  unnormalised data sets should scatter with sd ≈ τ. Values far from it reopen this item.

#### Remains, in order (revised 2026-12-09)

1. ~~Check τ_unnormalised and τ_reference~~ **done** (above).
2. **Real-data CV** (`scripts/phase4_runs.sh`): `no_re` ablation (k-fold, 5 seeds),
   `kfold` and `element` (5 seeds), `experiment` (seed 1). Running since 04:34.
   Measured cost: a member fit takes seconds to a minute (early stop ~150–300 epochs), far
   below the ~10× bbnn_core estimate. **Check that the ensemble mean is as accurate as
   bbnn_core** (paired ln-RMS); if not, the NLL early stopping is too eager (patience).
3. **Calibration report** `reports/uq_calibration.md`: reliability diagrams, coverage per
   window at nucleus level for nucleus-out and element-out (and experiment-out, seed 1);
   temperature and conformal fitted on OOB predictions (decision 1); uncertainty budget per
   window; c_d posterior check; nested-CV check of the shortcut.
4. **Comparisons on identical folds:** MC-dropout (T = 100; Gal & Ghahramani, ICML 2016),
   last-layer Laplace (decision 3), NUTS (decision 4). Decision by the rule of §B.
5. `nnxs predict` for the ensemble (mean and sd on the grid, 55 lanthanides).
6. **Literature audit** (§R.4): "Phase 4: literature audit" and "Literature audit of
   Phases 0–3" in `docs/references.md`, closed before the gate.
7. Full test suite and the Phase 4 gate; README results note.

**Literature checks (Phase 4, §R.4), in addition to the doc checks above:**
- deep ensembles (Lakshminarayanan et al. 2017; Ovadia et al., NeurIPS 2019, calibration
  under shift); heteroscedastic Gaussian NLL (Nix & Weigend 1994; Seitzer et al. 2022);
- bootstrap over clusters (nuclei) and OOB estimates (Davison & Hinkley 1997; Field &
  Welsh, JRSSB 69, 369 (2007); Breiman 1996);
- multiplicative normalisation nuisance parameters and the d'Agostini bias (D'Agostini
  1994; Ball et al., JHEP 05 (2010) 075);
- variance (σ) scaling for regression recalibration (Kuleshov et al., ICML 2018; Laves et
  al., MIDL 2020); conformal with exchangeable groups (Angelopoulos & Bates; Dunn,
  Wasserman & Ramdas, JASA 118, 2491 (2023): our per-nucleus score is plain split conformal
  over nuclei, not one of their methods; its guarantee is per nucleus, see 4.3 decision 6);
- MC-dropout (Gal & Ghahramani 2016); last-layer Laplace (Kristiadi et al., ICML 2020;
  Daxberger et al., NeurIPS 2021; Immer et al., AISTATS 2021); NUTS (Hoffman & Gelman,
  JMLR 15, 1593 (2014)); R̂/ESS (Vehtari et al. 2021).

### 4.4 Phase 4 result and gate (2026-12-09, 17:15)

All runs done: k-fold and `no_re` locally; element-out (5 seeds), experiment-out (seed 1),
MC-dropout/Laplace (k-fold, element-out, 5 seeds), NUTS (k-fold, seed 1), nested check and the
grid predictions on GitHub Actions (run 48246910213, 68 shard jobs, 3 h 38 min, all passed;
artifact fetched with `scripts/download_artifact.sh`, CI element-out seeds 1–3 supersede the
local ones in RunIndex). Reports: `reports/uq_calibration.md` (+ `.csv`, reliability figures),
`reports/uq_accuracy_vs_bbnn_core.csv`, `reports/bbnn_ensemble_predict_checks.csv`.

- **Accuracy** (paired vs `bbnn_core`, mean Δ ln-RMS): ensemble k-fold W3 −0.019, W4 −0.328,
  all −0.117 (significant); experiment-out W2–W4 significant; element-out only W4 (−0.089).
  The W4 heavy tail of Phase 3 is gone (median gain 0.10).
- **Decision rule (§B)**: MC-dropout and Laplace lose on NLL (+0.044, +0.040 k-fold); NUTS
  passes T4.4 on all folds (R̂ ≤ 1.0065, ESS ≥ 2,090, 0 divergences) but ΔNLL +0.52 (a 2×32
  net underfits). **No BNN adopted.** The `no_re` ensemble *wins* the rule on k-fold (ΔNLL
  −0.047 [−0.077, −0.020], Δcov-err −0.035): recorded; element-out of `no_re` is open; the
  Phase 5 models keep the random effect and repeat the comparison.
- **Calibration**: 95 % calibrated everywhere raw (0.957–0.966). 68 %: k-fold 0.765,
  experiment 0.743, element 0.685. Quantile recalibration (Kuleshov 2018, added to
  `calibration.quantile_interval` and the report) passes k-fold (0.684/0.954) and experiment
  (0.662/0.945) but not element-out (0.601/0.935); raw passes element-out. **Gate passed
  conditionally**; documented choice for the unmeasured lanthanides (all 16 have measured
  isotopes of their element: k-fold-like): quantile recalibration, with the element-out
  under-coverage as a stated limitation.
- **Nested check**: OOB vs nested T within 0.05 per fold; coverage within 0.013 / 0.003.
  Decision 1 confirmed.
- **τ check**: sd(log c_d / τ_d) 0.83 / 0.90 / 0.94 (group / reference / unnormalised): widths
  consistent.
- **Grid predictions**: all finite, ≥ 0, ≤ 1.5 TRK, peak in window; threshold sanity bound
  fails for 13 nuclei (0.10–0.15), smoothness flags La-138, Dy-164, Lu-176.
- Open: `no_re` element-out; experiment-out seeds 2–5; recalibration under element shift.

---

## Phase 5: Recommended approach (README §4)

### 5.1 TALYS-residual model (primary)

- **Model:** σ(E) = σ_TALYS,global(E) · exp(g_θ(x, E)), with **g → 0 as the prior**.
  - Weight decay on g, plus an explicit penalty λ·mean(g²).
  - So for a nucleus far from the data, the prediction falls back to physics.
  - Positivity and the Sₙ threshold come from TALYS automatically.
- **Baseline used:** `global` (`psfglobal y`), never `default`, so there is no leakage
  (A.2-5).
  - σ_TALYS is interpolated onto the EXFOR energies **log-linearly in σ** on the refined grid.
  - Points where σ_TALYS < 0.5 mb (just above Sₙ) carry the ratio only through the χ² loss in
    σ-space. The loss is the same as Phase 3/4, so ln of a near-zero value is never taken.
- **Inputs to g:** a deliberately *smaller* set than the BB-NN (the residual should be smooth):
  E − Sₙ, E − S₂ₙ, β₂, A, the SMLO-sys parameters, and LD per point.
  - Ablation: the full `core` set.
- **Energy-shift caveat:** a small GDR energy offset in TALYS produces a large ln-ratio on the
  flanks. As an ablation, include a learned per-nucleus energy shift ΔE(x), with a
  |ΔE| ≲ 0.5 MeV prior: σ(E) = σ_TALYS(E − ΔE)·exp(g).
- **Uncertainty:** as in Phase 4 (ensemble + normalisation random effect).
- **Additional baseline:** TENDL-2023 photonuclear as a fallback/cross-check, if obtained
  (pinned, like the other sources).

### 5.2 Parametric-output model (secondary)

- The network predicts per-nucleus parameters of a two-component SMLO:
  - (E₁, Γ₁, σ₁, E₂, Γ₂, σ₂), with spherical nuclei constrained to σ₂ = 0 via a gate on |β₂|
    or the SMLO-sys S₂ = 0;
  - parametrised as positive offsets from the systematics: E_k = E_k,sys + ΔE_k, and so on,
    with priors centred on 0.
- **Assembly:** σ(γ,n)(E) = σ_abs,SMLO(E; θ̂) · P_n^TALYS(E).
  - P_n^TALYS = clip(σ_TALYS(γ,n)/σ_TALYS,abs, 0, 1) from the `global` run (A.2-10).
  - P_n = 0 below Sₙ; it falls above S₂ₙ as (γ,2n) opens.
  - Optional: a learned near-threshold correction to P_n, with a prior of 1.
- **Soft TRK constraint:** penalise ∫σ_abs dE (to 30 MeV) outside
  [1.0, 1.4] × 60·NZ/A mb·MeV. The range is fixed beforehand from the training nuclei' SMLO-sys
  integrals, not from the target data.
- **Output:** about 6 interpretable numbers per nucleus with uncertainties, directly
  comparable with GDR atlases. That comparison is made **only after** training, as
  validation; the atlases are never used as inputs.

### 5.3 "Which LD model?" done properly (README §4.2)

- **Direct TALYS study:**
  - χ²/N and ln-RMS against EXFOR (`reference_quality` filter), per nucleus, in W1 and W3;
  - for `global` (= ldmodel 1) and `global_ld2` … `global_ld7` (all with the same,
    data-independent PSF; σ_abs equal across them to within 0.3 % in W1, D20). Legacy is
    harmless (T1.3), so ld3/4/6 are included; ld8 does not exist in this build.
  - **Not** the `ldN` (default-PSF) runs for the ranking: their PSF width changes with
    `ldmodel` (D9). Show them only to explain the thesis-era numbers.
  - **Explicit collective enhancement / EGSM** (§1.0a; set up, to run): `global_egsm`
    vs `global_ld3` (EGSM-like vs effective GSM), `global_ld3_col` vs `global_ld3`
    (K_vib choice), and `global_ld{1,2}_egsmcol` vs `global`/`global_ld2` (does the
    ranking survive explicit enhancement?). Same statistics as below. Report the
    smaller D₀-fitted coverage of the `colenhance y` tables next to the results.
  - Optional cross-check with EMPIRE (native EGSM) on 2–3 nuclei if the above shows that
    the LD choice matters (§1.0a).
- **Statistics:** paired bootstrap over nuclei. Report the ranking with CIs. "No significant
  difference" is a valid result.
- **Optionally:** train the residual model on each LD baseline, using the same folds and
  seeds, and compare held-out error.
- **Physics expectation to test:** with σ_abs fixed, LD can only change how the absorbed
  flux is shared between the γ, n and 2n channels. So differences should concentrate in
  W1 (γ/n competition) and near S₂ₙ ((γ,n)/(γ,2n) sharing), and be small at the peak below
  S₂ₙ. If they appear mainly at the peak, investigate before claiming anything.

### 5.4 Tests (Phase 5)

| ID | Test |
|---|---|
| T5.1 | With g ≡ 0, the residual model reproduces σ_TALYS,global at the data energies to interpolation precision (< 0.5 % on the grid points). |
| T5.2 | Log-linear interpolation: exact at nodes; monotone between monotone nodes; σ = 0 handled (linear fallback). |
| T5.3 | Fallback: for synthetic inputs far outside the training range, \|g\| → small and σ → σ_TALYS (prior dominance). |
| T5.4 | Parametric assembly: with the systematics parameters and P_n ≡ 1, it reproduces `physics.gdr` SMLO σ_abs. The TRK integral of an SLO component equals the analytic value within 1 %. Two-component gating for spherical nuclei. |
| T5.5 | P_n^TALYS after clipping ∈ [0, 1] at every energy, with clipped excess ≤ 2 % (A.2-10); it is 0 below Sₙ; it decreases above S₂ₙ for every target. |
| T5.6 | The LD-study script reproduces the A.2-11 sensitivity numbers from the parsed TALYS table. |
| T5.7 | All the Phase 3 physics-sanity tests (T3.3, T3.4, T3.8) also pass for the residual and parametric models. |

**Doc checks (Phase 5):**
- the TALYS Output chapter, for the exact meaning of the exclusive (γ,n) file used as the
  prior, and §10.6 for σ_abs (P_n = σ(γ,n)/σ_abs);
- the SMLO formula and the RIPL convention for the peak cross section (Plujko et al.,
  ADNDT 123–124 (2018); RIPL-4 readme): re-use the existing verified implementation; do
  not re-derive it;
- the TRK enhancement range used in the soft constraint: cite the source of [1.0, 1.4]
  (Berman & Fultz 1975 systematics, or measured from the training nuclei' SMLO integrals
  with the command recorded);
- TENDL-2023 photonuclear, if it is added: release notes, the TALYS version and the
  parameter set it used, so it is not mistaken for an independent physics baseline.

**Literature checks (Phase 5, §R.4):**
- residual-on-physics-prior modelling (physics-informed / "delta" learning): cite and read
  the precedent used to justify g → 0 as a prior, and compare our residual sizes with
  published TALYS-vs-data deviations for lanthanide (γ,n) (IAEA-2019 evaluation figures);
- the parametric SMLO fit: compare fitted E, Γ, σ with the RIPL-4 / Plujko et al. (2018)
  experimental GDR table *after* training (validation only, never as input);
- LD-model ranking: compare with published LD-model comparisons for photoneutron or
  capture data (RIPL-3 §5, TALYS/EMPIRE LD studies), and report agreement or discrepancy;
- every Phase 5 decision and result is in the "Phase 5: literature audit" table.

**V&V gate:**
- report `reports/model_comparison.md`: BB-NN against residual against parametric against
  TALYS variants against analytic, for every split type and window, with CIs and coverage;
- the residual model **must beat `global` TALYS** on held-out nuclei in at least W1 or W3
  with significance. If it does not, report that honestly;
- the LD-model ranking is reported with uncertainty;
- predictions are given for the 16 unmeasured lanthanides with bands, and sanity checks are
  passed.

### 5.5 Phase 5 result and gate (2026-12-10, 11:16)

All runs local (4 workers, thermal guard; peak 86 °C on 10 Dec, no pauses); timings in the
report's runs table. Reports: `reports/model_comparison.md` (`uv run nnxs phase5-report`),
`reports/model_comparison_tables.md` (`uv run nnxs report configs/reports/model_comparison.toml`);
grid predictions `predictions/residual_talys_global_20261210T054234Z/`. PDF record: chapter 10.

- **Step A (prior strength, OOB NLL, rule fixed in advance):** λ = 0 (4.494) over 0.1 (4.501)
  and 1 (4.517); ΔNLL vs λ = 1 −0.023 [−0.034, −0.013]. All residual configs now
  `residual_penalty = 0.0` (weight decay and the |g| < 4 soft clip remain). Added after the
  first run showed W4 shrunk by the prior (problem 5.1).
- **Step B (base):** TALYS `global` kept and lowest outright: analytic +0.033, GBT +0.053,
  ensemble +0.046 (all intervals above 0). On GBT/ensemble bases the correction is ~0.03–0.06
  RMS in every window: nothing left to learn.
- **Gate (beat TALYS `global` in W1 or W3, interval < 0): PASS on all three schemes.** k-fold
  W1 −0.022, W3 −0.015, W4 −0.336; element-out W1 −0.019 (W3 n.s.); experiment-out W1 −0.020,
  W3 −0.014. Cost: W2 slightly worse (+0.016 significant on experiment-out).
- **Vs Phase 3/4:** ties the ensemble (W1–W3 n.s. everywhere; W4 +0.039 worse on k-fold only);
  beats GBT in W4. Threshold check fails for 3 nuclei (ensemble 13).
- **Calibration (quantile):** 0.688/0.953 k-fold, **0.684/0.947 element-out** (the ensemble
  failed here, 0.601), 0.702/0.960 experiment-out: all pass.
- **Correction size:** RMS g 8 % (W1), 4 % (W2), 7 % (W3), inside the IAEA 20–50 % tuning
  range; W4 mean +0.50 (×1.65): learns D19.
- **Ablations (λ = 1 reference):** core features ≈ same; NCP worse in W4; β-NLL = λ alone.
- **Parametric:** beats TALYS at W1 (k-fold) and W4, worse in W2; ties the ensemble below
  S₂ₙ. GDR validation (fixed to compare only matching component counts): parameters move
  *away* from the RIPL experimental fits except σ₁ — they absorb the 1n/2n sharing. Not to be
  read as GDR measurements.
- **LD study (26 reference-quality lanthanides):** spread W1 0.027, W3 0.006, W4 0.272; no
  model beats ldmodel 1 at W1; ld2, ld3, ld7, ld3_col worse. Agrees with RIPL-3 §VI,
  Koning & Goriely 2025 and Goriely et al. PRC 106, 044315 (2022) (CT best on Oslo data).
- **Predictions:** smoothness check flags 10 nuclei; traced to TALYS's own falling (γ,n)
  integral along each chain (model = TALYS × 1.1–1.26, smooth); a check limitation.
- **Literature:** all Phase 5 rows in `references.md`, plus a recency check of older
  references (2026-12-10).
- Open → Phase 5C (close-out): D19 W4 test on sorting-free/(γ,xn) targets (planned in 5.1, not run); D8;
  σ₁ offset in the GDR validation; smoothness check vs base trend; ldmodel 8; prospective test
  on the 2025–26 SLEGS lanthanide data; two unread 2025 BNN photoneutron papers.

### 5.6 Next steps

Moved to Phase 5C (close-out), Phase 6 and Phase 7 (exploration) below (2026-12-10).

---

## Phase 5C: Close-out (Part I; proposed 2026-12-10)

Goal: finish what Phases 3–5 started, so that the thesis work has no untested plan item and no
unexplained number. Each item states the result that closes it. Estimates: agent working time
(coding, analysis, writing), compute (local with 4 workers and the thermal guard / GitHub
Actions wall-clock), and search/reading. Agent time is a rough guide, not a commitment.

### 5C.0 Starting point: how much room is there above TALYS?

A first estimate of the noise floor
(2026-12-10, command below): for every nucleus with ≥ 2 data sets (≥ 5 points each),
normalised cross sections of each pair of data sets are compared on their common energy range
(linear interpolation), ln-RMS per window, median over pairs per nucleus, then median over
nuclei. If two sets have independent errors of equal size, one set's error is that value /√2.

| window | nuclei | data-vs-data ln-RMS | one-set floor (÷√2) | TALYS `global` | residual model | headroom left (residual − floor) |
|---|---|---|---|---|---|---|
| W1 threshold | 60 | 0.275 | ≈ 0.19 | 0.282 | 0.269 | ≈ 0.08 |
| W2 flank | 30 | 0.152 | ≈ 0.11 | 0.138 | 0.165 | ≈ 0.05 (TALYS ≈ 0.03) |
| W3 peak | 50 | 0.159 | ≈ 0.11 | 0.187 | 0.149 | ≈ 0.04 |
| W4 above S₂ₙ | 24 | 0.707 | ≈ 0.50 | 0.887 | 0.476 | ≈ 0 |

(model columns: median per-nucleus ln-RMS, nucleus k-fold, `reports/model_comparison.md`).
Reading: below S₂ₙ TALYS is within ~0.1 of what the data allow; the residual model took about
half of the peak headroom and a sixth of the threshold headroom; above S₂ₙ the models are
already at the data's own disagreement. Caveats: √2 assumes independent, equal errors
(same-laboratory pairs are correlated, so the floor may be lower); only nuclei with several
data sets enter; the floor is an estimate, not a bound. Command:
first estimate with an inline script, now superseded by `evaluation/noise_floor.py` (C1; section 8 of `reports/model_comparison.md`).

| Item | What closes it | Agent time | Compute (local / CI) | Search |
|---|---|---|---|---|
| **C1. Noise floor, done properly** | `evaluation/noise_floor.py` + test; per-facility pairs (LCS–LCS, LCS–Livermore, Livermore–Saclay); bootstrap interval over nuclei; the floor on the same rows as the model metrics; a reference line in every comparison table | 2–3 h | < 5 min / – | 0.5 h (IAEA-2019 on inter-laboratory scatter) |
| **C2. D19: physics or sorting?** (planned in 5.1, not run) | (a) the frozen residual model's W4 correction scored separately on LCS (sorting-free) and positron-annihilation points of held-out nuclei; (b) retrain with W4 restricted to sorting-free data, and with a (γ,xn) target where measured (needs a (γ,2n)/(γ,xn) data build); (c) compared with Gheorghe 2026. Pre-declared reading: a correction that survives on sorting-free data = a TALYS 1n/2n deficit; one that vanishes = sorting bias dominates W4 | (a) 1 h; (b) 5–7 h incl. the data build | (a) minutes; (b) data build ~0.5 h, 3 variants × k-fold 5 seeds ≈ 30 min, element-out ≈ 25 min each / CI not needed | 1–2 h (multiplicity sorting, Varlamov criteria, recent LCS (γ,2n) data) |
| **C3. Prospective test** | frozen residual model and TALYS scored on lanthanide data published after the snapshot (SLEGS ¹⁶⁹Tm, ¹⁴¹Pr; ¹⁵⁹Tb if available); first check that none is in the pinned EXFOR snapshot. Closes "does the W1 gain hold on unseen modern data?" | 2–3 h (+2 h if the data must be digitised from figures) | ~2 min / – | 1–2 h (EXFOR entries, tables in the papers) |
| **C4. What does the correction depend on?** | partial dependence / attribution of g on β₂, distance to shell closures, A, E − Sₙ; TALYS residuals against the same variables; compared with known TALYS/SMLO deficiencies. Closes "physics or noise in the correction" | 3–4 h | ~15 min / – | 1–2 h |
| **C5. W2 degradation** | cause found (correction smoothness across windows vs a few data sets); a window-aware variant tested only if the cause calls for it | 2–3 h | 10–30 min / – | – |
| **C6. Laboratory scale factors** | Livermore / Saclay / LCS relative scales with intervals from the fitted c_d, compared with Berman & Fultz (Saclay ~10 % above Livermore), Gheorghe 2026 (Livermore ~10 % low) and SLEGS ²⁰⁹Bi (Livermore 18 % low at the peak) | 2 h | none (existing runs) | 0.5 h |
| **C7. Loose ends** | D8 traced in the TALYS source; the −0.3 offset in ln σ₁ of the GDR validation explained (RIPL table conventions); smoothness check compares with the base's trend (+ re-run predict); `no_re` element-out; experiment-out seeds 2–5 for the residual and parametric models (the ensemble's optional); ldmodel 8 availability checked; the physics-informed BNN paper read when obtained | 6–9 h | `no_re` element-out ~5–6 h / ~1 h; residual + parametric experiment-out seeds 2–5 ~2.5 h / ~0.5 h; ensemble experiment-out seeds 2–5 (optional) ~20 h / ~1.5 h | 1 h (ldmodel 8, TALYS releases) |
| **C8. Results into the record** | report ch. 10/11, README, plan §5.5 updated; every close-out number regenerated by a command | 3–4 h | ~10 min (reports, LaTeX) | – |

**Totals (5C):** agent ~3–4 working days; compute ≈ 9–10 h local (≈ 30 h with the optional
ensemble experiment-out), or ≈ 1–2 h of local short runs plus ≈ 2–3 h on CI for the long
ensemble runs; search ≈ 6–9 h. Order: C1 → C2 (decides part of Phase 7) → C3, C6 → C4, C5 →
C7 (CI jobs can run in parallel with C1–C6) → C8.

**Gate (5C):** every item closed with its stated evidence or recorded as open with a reason;
the discrepancy register and the report's "remaining work" chapter list nothing that was
planned but not run.


### 5C.9 Close-out results (2026-12-10)

Numbers: section 8 of `reports/model_comparison.md` (`evaluation/noise_floor.py`) and the
commands named per item; report §"Close-out" in chapter 10.

- **C1 (closed).** `evaluation/noise_floor.py` + `tests/unit/models/test_noise_floor.py`; section 8
  of the Phase 5 report. Pair floor W1 0.275 [0.237, 0.315], W2 0.152, W3 0.159 [0.135, 0.203],
  W4 0.63 (one set ≈ 0.19 / 0.11 / 0.11 / 0.45). Residual − oracle: W1 +0.079 [+0.021, +0.144],
  W3 −0.028 [−0.057, −0.001]. LCS–LCS pairs: 0.117 (W1, 13 nuclei), 0.075 (W3, 4 nuclei).
  **LCS-only scoring (new):** residual vs TALYS W1 −0.026 [−0.079, +0.008], W3 −0.019 [−0.033,
  −0.004]; ensemble vs TALYS W1 **+0.102 [+0.042, +0.172]**, W2 +0.033 [+0.008, +0.061]: the black
  box is worse than physics at threshold on modern data.
- **C2 (closed, reading: physics).** (a) Held-out median ln(data/TALYS) by E − S₂ₙ (0–2, 2–4,
  4–8, 8–20 MeV): sorting-free (LCS + activation, 10 nuclei) 0.05, 0.65, 1.13, 2.54;
  positron-annihilation (59 nuclei) 0.11, 0.48, 1.13, 2.20. (b) `configs/ablations/
  residual_talys_global_w4free.toml` (train filter `w4_sorting_free`): W4 correction median mean g 0.50 → 0.11, still better than TALYS on held-out sorting-free points (−0.060 [−0.117, −0.010], 10 nuclei) and positron points (−0.109); W1/W3 unchanged. Direction of the deficit established without sorted data; size not (sparse sorting-free data near S₂ₙ). (γ,xn) target:
  not built; the Phase 3 D19 diagnosis (TALYS reproduces (γ,xn), 20–35 % high in (γ,2n)) and (a)
  answer it; the joint model is Phase 7 X2.
- **C3 (closed, one nucleus).** ¹⁶⁹Tm SLEGS 2026 (vendored); held-out k-fold predictions on 14
  points: W1 TALYS 0.415 / residual 0.471 / ensemble 0.296; W3 0.229 / 0.165 / 0.177. ¹⁴¹Pr
  (A&A 2026) not fetchable (HTTP 403) at the time; **done in Phase 6** after a manual download
  (22 points; W1 TALYS 0.187 / residual 0.181 / ensemble 0.270; W3 0.285 / 0.290 / 0.277;
  report §C3).
- **C4 (closed).** Regression of per-nucleus held-out residuals on A, |β₂|, d_N (standardised):
  W1 TALYS offset +0.107, d_N term −0.090 [−0.160, −0.023], still −0.074 after the correction;
  W3 A +0.043 and d_N +0.044 for TALYS, n.s. after the correction.
- **C5 (closed).** W2 loss +0.008 from 5 near-magic nuclei (Nd-142, Sm-144, Mo-92, I-127,
  Sm-148); +0.002 without them; same cause as C4; no window-aware variant needed.
- **C6 (closed).** Raw pairs at W3: Livermore ln −0.21 vs LCS (8 nuclei), Saclay +0.10 vs
  Livermore; at W1 Saclay +0.24 vs Livermore. Group factors Saclay ×0.917, Livermore ×1.037;
  residual-model c_d medians within ±0.03 per facility. Agrees with SLEGS ²⁰⁹Bi, Berman & Fultz,
  Gheorghe 2026 at the peak; scales are energy-dependent.
- **C7.** D8 resolved (TALYS exclusive-channel imbalance, `binary.f90:318`, `channels.f90` §9;
  median +0.17 %, max 1.1 %). ln σ₁ offset explained (experimental S₁/S median 0.53 vs 1/3).
  Smoothness check uses prediction/TALYS ratios (`predict.talys_reference_integrals`, tests);
  predictions re-run: 2 smoothness flags (La-138, Dy-156) instead of 10. ldmodel 8: still rejected upstream (2026-12-09). Residual/parametric experiment-out
  seeds 2–5: done locally (13:02–15:08); experiment-out residual vs TALYS W1 −0.019 [−0.038, −0.001], W3 −0.013, quantile coverage 0.695/0.958. PIBNN paper read. **CI:** `no_re_element` and ensemble experiment-out seeds 2–5 ran on GitHub Actions (run 48500937221, 1 h 28 min, all passed): `no_re` element-out ΔNLL −0.067 [−0.154, −0.007], Δ coverage error +0.009 [−0.048, +0.041] → does not win the §B rule (random effect kept, consistent with k-fold + element-out); ensemble experiment-out 5 seeds raw 0.735/0.957, quantile 0.658/0.944 (pass). `uq_report.METHODS` now lists element-out for `no_re`.
- **C8 (closed).** Report v0.3 (chapter 10 close-out, outlook, front matter), README, this plan;
  `docs/references.md` "Phase 5C close-out" table. 337 unit tests, ruff, ty clean.

---

## Phase 6: Clean-up, tightening, final verification

1. **Code:**
   - remove dead code and the `exploration/` leftovers that were promoted into modules;
   - one public function per concept;
   - docstrings checked against §0.2;
   - no magic numbers outside `config/`;
   - `ruff` (ALL, with the existing ignores), `ty`, zero warnings.
2. **Tests:**
   - coverage ≥ 85 % for `src/` excluding `exploration/` (77 % on 2026-12-10, 372 tests);
   - mutation-test spot check (`mutmut`) on `physics/`, `models/splits.py` and
     `evaluation/metrics.py`;
   - add Hypothesis property tests where they are missing (splits, metrics, interpolation);
   - integration markers: `data`, `talys`, `slow`. CI runs the unit tests; a documented manual
     job runs `data`.
3. **Reproducibility audit:**
   - a fresh clone: `uv sync && nnxs all && nnxs talys-parse && nnxs train configs/final_*.toml`
     (final models: `residual_talys_global` as reported, `bbnn_ensemble` as the black-box
     reference); the TALYS runs either re-run in full (1,291 runs) or a pre-declared subset
     (the 55 `global` runs) with the rest checked by checksum;
   - processed tables are byte-identical;
   - model metrics are equal within the seed spread (CPU determinism).
4. **Leakage audit (checklist, signed off in the README):**
   - no experimental GDR fit in any reported model;
   - no `psfglobal n` TALYS output used as a model input or prior;
   - scalers and normalisation are fold-aware;
   - HPO never saw outer-test nuclei;
   - evaluation windows are data-independent.
5. **Physics audit:**
   - every plotted σ(E) has an energy axis (not an index) and is 0 below Sₙ;
   - integrals are within TRK bounds;
   - the thesis errata of README §2.3 are corrected in the write-up;
   - the p-process framing is corrected (README §2.2-6).
6. **Logging audit:**
   - run `nnxs all` and `nnxs train` at INFO: a new user's walkthrough in
     `docs/walkthrough.md` must follow from the log alone;
   - DEBUG logs are free of per-point spam (that belongs at TRACE).
7. **Documentation:**
   - README: final results tables, how to reproduce, known limitations (BREMS weighting,
     unnormalised 8 %, 0.25 MeV TALYS grid outside the threshold window);
   - `docs/llm-plan.md`: mark each phase done or open, with links to reports.
8. **References audit:**
   - every row of `docs/references.md` is `verified` or has a documented resolution;
   - the §R.4 literature-audit tables of all phases are complete: no decision or reported
     result rests on an `unverified` or memory-only citation;
   - every citation in code, README and plan resolves (DOI or URL checked);
   - every **[checked]** number in the README and plan is regenerated by its named command
     and still matches. A script, `scripts/verify_claims.py`, re-computes the numbers
     quoted in the README from the built data and fails on any mismatch.
9. **Final gate:**
   - all tests green on a clean environment;
   - all reports regenerated from commands;
   - a reviewer (not the author) re-runs one fold end to end and matches the reported metric.


**Progress (2026-12-10, while the 5C runs finish):**
- item 4 leakage audit and item 5 physics audit: written, all pass (`docs/review/audit.md`;
  P4: 3 of 55 predictions at a threshold fraction 0.100–0.103, recorded);
- item 7 README: "Results at a glance", "Reproducing the results", "Known limitations" added;
- item 8 references: 13 rows raised from abstract to full-text reading (UQ methods, residual
  learning, TPE, GBT, LD comparison; `docs/references.md`); `scripts/verify_claims.py` (13 README
  claims; 12 confirmed, 1 waits for the regenerated Phase 5 report; later 14/14, see "Phase 6 result and gate");
- report regeneration test `tests/integration/test_reports_real.py` (Phase 5 selection and k-fold
  gate, Phase 4 k-fold calibration rows regenerate exactly from `runs/`); it found and fixed a
  bug in the new noise-floor section;
- item 9: reviewer brief `docs/review/reviewer-brief.md`;
- item 1: dead-code candidates listed (9, vulture incl. tests); clean-up after the local runs;
- references: Roberts 2017, Varma & Simon 2006, Field & Welsh 2007, Tofallis 2015 read in full
  (PDFs supplied by the user); the remaining abstract-level rows (Nix & Weigend, MacKay,
  Wolpert, Breiman 1996, Penfold & Leiss, Prechelt, Neal) are definitional citations: documented
  resolution "standard reference, abstract-level", no decision rests on a detail beyond it;
- item 1 code clean-up: `accept_n_plus_np_sum` wired into the selection (it was declared but
  never read; default unchanged), DropReason constants used instead of duplicated strings,
  unused `COMPARATORS`, `Candidate.base_run` and `ripl.read_smlo_table` removed; rebuild
  byte-identical (all `data/processed/*.parquet` checksums unchanged); 2 new tests;
- item 2 coverage: **85.9 %** on the full suite (385 tests, unit + integration on the local
  data and runs), target met; mutation spot checks: done locally, see below;
- **incident and fix (2026-12-10):** `nnxs all` on this machine ran the EXFOR checkout's git
  commands against the *project* repository (the nested `data/raw/exfor_json/.git` had lost its
  `refs/`, so git searched upwards): it changed `origin` to the IAEA URL and enabled
  sparse-checkout settings; fetch/checkout never ran. Restored (remote, config.worktree removed,
  `ls-remote` matches). Fix: `GIT_CEILING_DIRECTORIES` confines every git call to the checkout,
  a damaged checkout is re-initialised in place; regression tests
  `tests/unit/sources/test_download_git.py`; re-run leaves `.git/config` unchanged;
- item 6 logging audit: `nnxs all` and `nnxs train` at INFO read stage by stage
  (`docs/walkthrough.md`); DEBUG file has no per-point output (~1,560 lines for `nnxs all`);
  the handled git probe now logs at DEBUG; finding: unit tests wrote into `logs/nn_nuclear_xs.log`
  — fixed (`tests/conftest.py` logs to a temporary directory; project log unchanged by a test run);
- item 3 partial: a fresh re-run of fold 0 (seed 1) reproduces the original predictions
  bit-for-bit (3,632 points, max |Δ ln| = 0); `nnxs all` rebuild byte-identical; full fresh
  clone still open;
- item 9 prep: `reports/review/checksums.json`, `reports/review/kfold_seed1_reference.csv`,
  TALYS asset `ci-out/review/talys-results.zip` (7 MB); brief task C uses a full seed-1 k-fold
  (a single shard cannot be merged);
- item 2 mutation spot check (mutmut 3.8.1, `[tool.mutmut]` in pyproject; physics/, splits,
  metrics; local, ~15 min, no CI needed): first run 746/918 killed (81 %); survivors inspected —
  ~20 change only log messages, most others are equivalent (dtype flags, `strict=`, message
  text); the real gaps (bootstrap percentile and median branch, significance and positivity
  boundaries of `point_residuals`, the Wilcoxon minimum, the spherical β₂ boundary, the level
  floor) got tests (`tests/unit/models/test_mutation_gaps.py`); second run 758/916 (83 %).
  Danos–Okamoto coefficients and `SPHERICAL_BETA2_MAX` moved to `physics/constants.py` (the
  deferred Phase 6 move);
- item 3 fresh clone (tag `phase6-review`, commit c2e10ff, cloned from GitHub into an empty
  folder, 2026-12-10 15:59–16:04): `uv sync --locked`, ruff/ty clean, 348 unit tests pass,
  `nnxs all` from the pinned sources in 3.5 min, and `bbnn_points`, `targets`, `gamma_n_points`
  and (from the release asset) `talys_xs` parquet files byte-identical to
  `reports/review/checksums.json`; the clone's `origin` untouched. Model reproduction: fold 0
  of seed 1 bit-identical on this machine (above); across machines: reviewer task C;
- item 9 independent review (2026-12-10): `docs/review/REVIEW.md` (tag `phase6-review`) —
  tasks A–E reproduced (tables byte-identical, TALYS re-run of two nuclei identical, seed-1 k-fold
  bit-identical in all 449 nucleus × window rows); 9 issues, answered in `docs/review/response.md`
  (issue 1, nested λ/base selection, fixed as `reports/model_comparison.md` §1c).

### Phase 6 result and gate (2026-12-10, tag `v1.0`)

All items pass (report chapter 11, Table "Phase 6 gate"):

| Item | Evidence | Status |
|---|---|---|
| 1. Code clean-up | byte-identical rebuild; ruff and strict ty clean | pass |
| 2. Tests | coverage 85.9 %; mutation 83 % (758/916); 368 unit, 414 full-suite tests pass | pass |
| 3. Reproducibility | fresh clone byte-identical; models bit-identical (same platform; cross-CPU not tested) | pass |
| 4. Leakage audit | `docs/review/audit.md`; L4 after the nested analysis | pass |
| 5. Physics audit | `docs/review/audit.md` | pass |
| 6. Logging audit | `docs/walkthrough.md`; no per-point DEBUG output | pass |
| 7. Documentation | README results, reproduction, limitations; report v1.0 | pass |
| 8. References | register complete; `scripts/verify_claims.py` 14/14 | pass |
| 9. Independent review | all tasks reproduced; issues fixed or documented (`docs/review/response.md`) | pass |

Effect of the review on the results: with λ and the base chosen inside each outer fold (nested),
the gain over TALYS is unchanged below S₂ₙ (W1 −0.022, W3 −0.015) and smaller above it (W4
−0.249 instead of −0.336). Also done in Phase 6: the ¹⁴¹Pr prospective data (§5C.9, C3).
Main project (Part I) closed; Phases 7 and 8 are proposed, not decided.

**Estimates (Phase 6):**

| Item | Agent time | Compute (local / CI) | Search |
|---|---|---|---|
| 1. Code clean-up | 4–6 h | – | – |
| 2. Tests: 77 → 85 % coverage, Hypothesis, `mutmut` spot checks | 8–12 h | mutmut 1–3 h / ~1 h (CI preferred: CPU-heavy) | – |
| 3. Reproducibility (fresh clone, byte-identical tables, retrain final models) | 3–4 h (+1–2 h to set up TALYS on a CI runner, if the full re-run is chosen) | data build 0.5–1 h; final models ~1.5 h / ~20 min; TALYS full re-run ~14 h on 6 cores / ~1–2 h sharded, or the 55 `global` runs ~40 min | – |
| 4. Leakage audit | 2–3 h | – | – |
| 5. Physics audit | 2–3 h | – | 0.5 h |
| 6. Logging audit, `docs/walkthrough.md` | 3 h | ~1 h (INFO runs) | – |
| 7. Documentation | 3 h | – | – |
| 8. References audit, `scripts/verify_claims.py` | 5–6 h | minutes | 6–10 h (rows still at abstract level; some need PDFs from the user) |
| 9. Final gate | 1 h | ~1 h (full test suite, reports) | – |

**Totals (Phase 6):** agent ~5–7 working days; compute ≈ 4–6 h local without the full TALYS
re-run (≈ 18–20 h with it), or ≈ 3–5 h on CI including TALYS; search ≈ 6–10 h. Needs from the
user: CI triggers, any paywalled PDFs the references audit turns up, and a reviewer other than
the author for item 9.

---

## Phase 7: Exploration (Part II; proposed 2026-12-10)

Goal: decide, with evidence, where the machinery built here (pinned data, held-out nuclei and
elements, a physics base with a learned correction, calibrated uncertainties) is most likely
to give a result well above the data's noise floor. Experiments and scoping only; the phase
ends with a decision note, not a new model line. Phase 5C.0 shows the room above TALYS for
σ(γ,n) below S₂ₙ is ≲ 0.1 in ln-RMS, so this phase looks elsewhere or at the 1n/2n sharing.

| Item | What it decides | Agent time | Compute (local / CI) | Search |
|---|---|---|---|---|
| **X1. Headroom survey (scoping, no training)** | for each candidate observable: TALYS `global` error, the data floor (C1 method), number of nuclei with data, data availability (RIPL-3/4 D₀ and Γ_γ files are local; MACS from KADoNiS/ASTRAL; Oslo PSF/LD), and prior ML work (novelty). Candidates: s-wave spacing D₀ (global LD f_rms 1.7–2.3, RIPL-3 §VI), Γ_γ, MACS (F_rms up to ~2, Koning & Goriely 2025), photon strength below Sₙ, (γ,2n)/(γ,xn) | 4–6 h | none for published TALYS errors; optional TALYS neutron-capture runs for ~300 nuclides ~5–10 h / ~1 h sharded | 6–10 h |
| **X2. 1n/2n sharing with UQ** (only if C2 points to physics) | (γ,n) and (γ,2n) modelled jointly as corrections to TALYS with σ_abs fixed and a learned sharing; how large TALYS's sharing error is, with intervals, on held-out nuclei | 1–1.5 days | k-fold + element-out ~1–2 h / ~0.5 h | 2–3 h |
| **X3. Pilot on the best X1 candidate** | a small held-out pilot (TALYS base + correction, same protocol) on the observable with the largest headroom × data × novelty; whether the gain over TALYS is many times the noise floor | 3–5 days (new data pipeline, configs, tests) | 2–6 h / < 1 h | 2–4 h |
| **X4. Decision note** | direction chosen: X2, the X3 observable, or stop; with the numbers behind it | 2 h | – | – |

**Totals (Phase 7):** X1 + X4 ≈ 1–1.5 working days and 6–10 h of search; X2 and X3 add
1–1.5 and 3–5 days. Compute is small except the optional TALYS neutron runs (CI).

**Rules carried over:** the same verification rules (§R), held-out nuclei and elements,
selection on training data only, and a pre-declared reading for every test.

---

## Phase 8 (potential, not decided): re-evaluating published ML results under this protocol

Proposed 2026-12-10 as an alternative or complement to Phase 7. The user has not decided
whether to do it.

**Question.** Do published machine-learning predictions of photonuclear data hold up on unseen
nuclei and elements, against a physics code, within the data's own noise floor, with calibrated
uncertainties? None of the works found so far uses that protocol (literature scan 2026-12-10,
`docs/references.md` "Recency check" and "Phase 5C close-out" tables): most report training-set
fits or random point splits; the closest (Besnard-Vauterin 2025, Bai 2021) hold out random
isotopes without a physics baseline or calibration.

**Design (each method twice).** (1) Replicate the paper's own protocol and recover its reported
number (evidence that the re-implementation is faithful; ask the authors for code or data where
possible); (2) evaluate under this project's protocol: nucleus and element hold-out, TALYS
`global` and SMLO-systematics baselines, the noise floor (`evaluation/noise_floor.py`),
calibration where the method gives uncertainties. The finding is the gap between the two.

**Candidates.**

| Group | Papers | In our scope? | Agent time |
|---|---|---|---|
| σ(γ,n) curves | Sun et al., NST 36, 52 (2025) (read); Sun et al., Nucl. Tech. 48, 050001 (2025) (read); Li, Zhang & Su, NST 33, 135 (2022) (read); Besnard-Vauterin et al., NIM B 566, 165771 (2025) (read) | partly (they include Z < 40) | 0.5–1 day each, plus 1–2 days once to extend the data scope and use the systematics baseline where TALYS was not run |
| GDR parameters | Bai et al., PLB 815, 136147 (2021) (read); Wang et al., arXiv:2011.03869 (BNN with physics guides); Akkoyun et al. (Sn/U energies, 2017); LogitBoost + ANN (2022); Dag, KBS (2026) | yes (RIPL experimental table is local) | ~0.5 day each; extra value: propagate the parameters to σ(γ,n) on held-out nuclei |
| light nuclei | Akkoyun et al. (p-shell, Ca); dipole strength in light nuclei, arXiv:2608.26988 | no ((γ,p) competition) | medium–high; not recommended |
| dipole strength / moments | arXiv:2412.02876 (global dipole strength ANN); actinide σ₀ (EPJ Plus 2024) and E1 moments (Phys. Scr. 2025) | IAEA PSF database needed; actinides outside scope | 1–1.5 days; optional |

**Effort.** Focused study (Sun 2025, Li 2022, Besnard-Vauterin 2025, Bai 2021, Wang et al.):
agent ~1.5–2 weeks, reading 1–2 days, compute a few hours (small models). Broad study (8–10
methods): ~3 weeks. Papers to obtain: `docs/paywalled-tracker.md`.

**Risks.** Re-implementation fidelity (step 1 addresses it; some papers may not give enough
detail); several papers from the same groups (keep the comparison constructive: what each
method achieves under a fair protocol); scope differences (Z range, (γ,xn) yields vs (γ,n)) need
like-for-like comparisons.

**Decision point.** Read the not-yet-read candidates in full first (1–2 days), then confirm the
list and the replication targets before any implementation.

---

## Appendix: physics reference used by the tests

| Quantity | Statement used | Reference |
|---|---|---|
| Threshold | σ(γ,n) = 0 for E < Sₙ; near threshold σ ∝ (E−Sₙ)^(ℓ+½) (Wigner law), with ℓ the lowest allowed neutron orbital angular momentum | Blatt & Weisskopf |
| (γ,2n) | opens at S₂ₙ = Sₙ(A) + Sₙ(A−1); above it, flux moves from (γ,n) to (γ,2n) | – |
| TRK sum rule | ∫σ_E1 dE = 60·NZ/A·(1+κ) mb·MeV; measured 1.05 ± 0.07 TRK to ~28 MeV for 100 < A < 200 (κ ≈ 0.05), ≈ 1.2 TRK extrapolated (κ ≈ 0.2); older "1.4 or more" not confirmed (corrected 2026-12-10, see references.md) | Berman & Fultz, RMP 47, 713 (1975), §IV.A.1, §IV.C |
| GDR centroid | E ≈ 31.2 A^(−1/3) + 20.6 A^(−1/6) MeV (about 15.0 MeV at A = 140 down to 14.3 MeV at A = 175); used only as a sanity range | Berman & Fultz (1975) |
| Deformed GDR | two components for \|β₂\| ≳ 0.15; for prolate nuclei the lower (K = 0) component carries about ⅓ of the strength and the upper (K = 1) about ⅔ | Danos–Okamoto |
| Photoabsorption in TALYS | σ_abs = σ_GDR + σ_QD (Chadwick quasi-deuteron, Levinger L = 6.5) | TALYS-2.2 manual §10.6 |
| Level density role | ρ_A (compound = target for photons) governs γ competition; ρ_{A−1}(E−Sₙ) governs the open neutron phase space | Hauser–Feshbach |
| Facility discrepancies | Livermore/Saclay (γ,1n) differ by about 10 % | Varlamov et al. |

## Open decisions (owner: project team)

1. Use of BREMS and flagged data sets in the final model: decided by the Phase 3 ablation.
2. Whether TENDL-2023 is added as a pinned source (Phase 5.1).
3. Whether to adopt a BNN: decided by the Phase 4 decision rule.
4. The final reported model (BB-NN, residual or parametric): decided by the Phase 5 comparison.
   The recommendation going in is the residual model.
