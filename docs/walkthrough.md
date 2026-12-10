# Walkthrough: from a fresh clone to a model result, by reading the log

Every command prints its progress at INFO; this page explains what those lines mean, in the
order they appear. The full DEBUG log is always in `logs/nn_nuclear_xs.log`. Numbers below are
from a run on 2026-12-10 (`nnxs all`, then one training run).

## 1. `uv run nnxs all` (about 15 s once the sources are downloaded)

Each step is a *stage* (`[stage=fetch.exfor_json]`, …) that logs "Started", "Finished in … s
(peak memory …)", or "Failed".

**fetch.** Downloads every external input at a pinned version and checks it against
`data/sources.lock.json` ("Lock file … holds 281 checksums").
- `fetch.exfor_json`: a sparse git checkout of the IAEA EXFOR JSON files, areas G, K, L, M (the
  photonuclear areas) at a fixed commit. "checked out at the pinned commit" means the files are
  exactly those of that commit. If the checkout is damaged, you see a WARNING "is not a valid
  git checkout; re-initialising it" and it is repaired.
- `fetch.ripl4`: 52 RIPL-4 files (masses, deformations, GDR parameters, level densities),
  "checksum-verified".
- `fetch.vendored`: two RIPL-3 files that cannot be fetched automatically, kept in the
  repository and checked against the lock.

**build.** Turns the raw files into the modelling tables.
- `build.exfor`: "Parsed 63,643 points in 912 subentries from 1734 EXFOR entries", split by
  quantity: `gn` (σ(γ,n)), `gn+gnp` (the "(γ,1n)" of positron-annihilation experiments),
  `xn` and `sn` (neutron yields), `g2n` (σ(γ,2n), used only for consistency checks).
- `build.nuclides`: the nuclide table (178 targets, 280 nuclides with the (γ,n) residuals),
  with masses, deformations, GDR systematics and level densities.
- `build.selection`: which points are kept and why. The "group … ratio to reference … factor
  … -> applied / not applied" lines are the facility normalisation: each laboratory group is
  scaled to the laser-Compton (LCS) reference where it overlaps it in at least two experiments
  with a spread below 15 %. "normalisation status unnormalised: 8.1 %" is the part that could not
  be normalised. The "Drop reasons" table counts every removed point by reason; the line
  "kept 14,561 of 63,643 points, 333 data sets, 107 targets" is the final selection.
- `build.features`: the 67 data-independent features per point; "16 lanthanides without usable
  data" lists the nuclei the predictions are for.
- `build.reports`: CSV summaries in `data/processed/reports/` and `manifest.json` (code revision,
  checksums). "Build complete" repeats the headline counts.

**validate.** An independent re-extraction of the shared data sets with the IAEA
`exfortables_py` tables: "all 143 data sets shared … agree (largest relative difference
4.43e-05)".

## 2. `uv run nnxs train configs/residual_talys_global.toml --seeds 1`

- "Run directory runs/<UTC time>_<name>_s<seed>": everything of this run goes there
  (configuration, provenance with git revision and data checksums, log, predictions, metrics).
- "Training table: 14,561 points, 107 nuclei (39 lanthanides), 15 features": the rows and the
  feature set named in the configuration.
- "5 folds; every fold checked: no nucleus on both sides": the split holds out whole nuclei.
- "Running 5 folds in N worker processes": folds run in parallel; their detailed progress goes
  to the run's `run.log` (DEBUG), not the terminal.
- "Finished train": the run directory now holds `metrics_per_nucleus.csv` (per nucleus and
  energy window) and `predictions.parquet`.

## 3. From runs to results

`uv run nnxs phase5-report` and `uv run nnxs uq-report` read every run directory and write the
comparison and calibration reports in `reports/`. `uv run python scripts/verify_claims.py`
checks that the numbers quoted in the README match them.
