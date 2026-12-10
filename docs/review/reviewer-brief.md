# Independent review: brief for the reviewer (plan Phase 6, item 9)

You are reviewing a finished research code base: a neural-network correction to the TALYS
nuclear-reaction code for photoneutron cross sections σ(γ,n) of lanthanides. Your job is to
check, independently, that **one reported result can be reproduced from a fresh clone** and
that **the claims about data leakage hold in the code**. You are not asked to improve
anything. Do not edit code in the repository; write your findings in `REVIEW.md`.

## What you are given

- The repository, at a fixed tag: `git clone <repo URL>` then `git checkout <TAG>` (the
  project owner gives you both).
- The report as a PDF (`report.pdf`, given separately; not in git).
- One release asset with the TALYS results (`talys-results.zip`: the parsed TALYS tables
  `data/processed/talys/` and the raw outputs of the `global` runs; the project owner gives you
  the `gh release download` command). TALYS itself needs a 5 GB nuclear-structure database,
  so running it is optional (task B).
- This brief.

You are **not** given, and should not look for: the authors' run directories (`runs/`), their
notes or conversation history, or any file outside the repository and the items above. The
reference numbers you compare against are in the repository under `reports/review/`; open
them **only after** you have produced your own numbers (task C).

## Environment

Linux or macOS, Python via `uv` (https://docs.astral.sh/uv/), about 10 GB of disk, network
access to GitHub (data sources are fetched from pinned commits). No GPU needed. If the
machine overheats easily, use `--jobs 2`.

## Tasks

**A. Set up and test (about 30 min).**
1. `uv sync`, then `uv run pytest -q` (unit tests), `uv run ruff check src tests main.py`,
   `uv run ty check`. Record pass/fail counts.
2. `uv run nnxs all` (fetches the pinned sources and builds the tables; 0.5–1 h). Then compare
   the SHA-256 of `data/processed/bbnn_points.parquet` and `data/processed/targets.parquet`
   with `reports/review/checksums.json`. Record match / mismatch.

**B. TALYS results (about 15 min; optional re-run).**
1. Unpack `talys-results.zip` into the repository root. Compare the SHA-256 of
   `data/processed/talys/talys_xs.parquet` with `reports/review/checksums.json`.
2. Spot-check the parsing: for two nuclei of your choice, compare `xs100000.tot` of the
   `global` run in `talys_runs/global/<nucleus>/` with the `global` rows of `talys_xs.parquet`
   (columns `energy_mev`, `xs_gn_mb`).
3. Optional, only if you can install TALYS-2.2 (https://github.com/arjankoning1/talys) with its
   database: re-run those two nuclei from their `talys.inp` and compare `xs100000.tot` (they
   should agree to the printed precision).

**C. Reproduce the headline comparison for one seed (about 20–40 min).**
1. `uv run nnxs train configs/talys_global.toml --seeds 1`
2. `uv run nnxs train configs/residual_talys_global.toml --seeds 1 --jobs 2` (nucleus 5-fold:
   every nucleus is predicted once by a model that did not see it).
3. From the two new run directories (`runs/*_s1/metrics_per_nucleus.csv`), compute for each
   window (W1_threshold, W2_flank, W3_peak, W4_above_s2n, all) the median per-nucleus `ln_rms` of
   both models and the mean per-nucleus difference residual − TALYS.
4. Only now open `reports/review/kfold_seed1_reference.csv` (the authors' seed-1 run, per
   nucleus and window) and compare. TALYS values must agree exactly (no training). The
   residual model is trained with fixed seeds on CPU; agreement to about 1e-3 per nucleus is
   expected on the same platform, a few 1e-3 on another CPU or BLAS. State the largest
   difference and whether the medians and the sign of every window's difference agree.

**D. Leakage audit (about 1–2 h, reading code).** For each statement, answer yes/no with
file:line evidence:
1. No input feature of any reported model is derived from the photonuclear data of the
   nucleus being predicted. In particular, experimentally fitted GDR parameters (the RIPL
   "exp" table) are not used as inputs except in a feature set marked leaky, which the code
   refuses unless explicitly allowed.
2. The TALYS base used by the residual model comes from runs with `psfglobal y`
   (data-independent photon strength), and the leaky `default` variants are refused as a base.
3. Facility normalisation factors are refitted inside each cross-validation fold on training
   nuclei only.
4. The choice of the prior strength and of the base (report, Decision 10.3) uses out-of-bag
   predictions of training nuclei only, never the outer test nuclei.
5. Energy windows are computed from data-independent quantities only (separation energies,
   systematics), never from measured cross sections.

**E. Claims check (about 30 min).** Pick five numbers from the report's Phase 5 chapter (the
gate table and the close-out section) and find the command or file that produces each. You
cannot regenerate the full tables (they need all runs); say for each claim whether its source
is identified and whether its definition in the code matches the text.

## What to write in REVIEW.md

For each task: what you ran (exact commands), what you got, and a verdict (reproduced /
not reproduced / could not run, with the reason). Then a list of issues, each with severity
(blocking / important / minor), the evidence, and nothing else. Do not propose or make fixes.
