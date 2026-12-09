# Logging guide

Every command logs what it does, so a new user can follow a run from the terminal alone.
This page explains how to control the amount of detail and what each level means. The
example lines are copied from a real `nnxs build`, except the WARNING one, which is the
message the code emits when the lock file is missing.

## Quick reference

| You want | Command |
|---|---|
| normal progress (default) | `uv run nnxs build` |
| every decision with its numbers | `uv run nnxs -v build` (DEBUG) |
| row-by-row detail (slow: ~5× longer, ~10⁵ lines) | `uv run nnxs -vv build` (TRACE) |
| only warnings and errors | `uv run nnxs -q build` |
| detail for one part only | `uv run nnxs build --log-filter nn_nuclear_xs.datasets=DEBUG` |
| silence one part | `uv run nnxs build --log-filter nn_nuclear_xs.physics=WARNING` |
| machine-readable log | `uv run nnxs build --log-json` (writes `logs/nn_nuclear_xs.jsonl`) |

The logging options work before or after the command: `nnxs -v build` and `nnxs build -v`
are the same. `--log-level LEVEL` sets a level by name. It cannot be combined with `-v`/`-q`.

## Where logs go

- **Terminal:** level INFO by default, with the time, level, function, context and
  source line.
- **`logs/nn_nuclear_xs.log`:** level DEBUG by default (`--log-file-level` changes it).
  The file keeps the detail even when the terminal is quiet, so after a run you can open
  it to see why something happened. It is appended to, not overwritten.
- **`logs/nn_nuclear_xs.jsonl`:** only with `--log-json`. One JSON object per line, with
  the context in `record.extra`.

`--log-dir DIR` moves both files.

## What each level means in this project

| Level | Used for | Example |
|---|---|---|
| TRACE | per point, row or file; inner loops | `G0033-002-0 row 3: E=10.3 MeV, sigma=115.9 +- 11.6 mb (data-err)` |
| DEBUG | per nucleus or data set decisions with numbers; files read and written; table summaries | `M0273-009-0 (51-121): integral 3287 mb MeV = 1.86 x TRK (> 1.5 x TRK)` |
| INFO | start and end of each stage (with time and memory); counts in and out; key decisions | `(gamma,n) data: kept 14,561 of 63,643 points, 333 data sets, 107 targets` |
| SUCCESS | a stage finished *and* its checks passed | `Schema of the (gamma,n) points holds: ...` |
| WARNING | something unexpected that the run can recover from (a fallback, missing input for one nucleus) | `Lock file data/sources.lock.json not found: every checksum will be recorded anew` |
| ERROR | the run is about to fail; always says which stage | `Failed build.exfor after 1.20 s` |

A clean `nnxs build` on the pinned inputs logs **no WARNING or ERROR**. This is checked by
`tests/integration/test_build_logging.py::test_no_unexpected_warnings`.

## Context in square brackets

Records carry their context, e.g. `[command=build stage=build.selection]`. Stages nest:

```
build
├── build.exfor       parse exfor_json, reaction census
├── build.nuclides    thresholds, deformations, GDR systematics, level densities
├── build.selection   selection rules, consistency checks, normalisation, schema
├── build.features    BB-NN point table, prediction targets, schema
└── build.reports     CSV reports, manifest.json
```

Each stage logs `Started <stage>` and `Finished <stage> in <s> (peak memory <MB>)`. To read
one stage only, grep the log file for `stage=build.selection`.

## Environment variables

They are useful in scripts and CI. Command-line options take precedence over them.

| Variable | Meaning |
|---|---|
| `NNXS_LOG_LEVEL` | terminal level |
| `NNXS_LOG_FILE_LEVEL` | file level |
| `NNXS_LOG_FILTER` | per-module levels, `module=LEVEL,module=LEVEL` |
| `NNXS_LOG_JSON` | `1` to write the JSON-lines file |
| `NNXS_LOG_DIR` | directory of the log files |
| `NNXS_LOG_LIBRARY_LEVEL` | level of third-party libraries (default WARNING) |

`-v`/`-q` step from the level set by the environment. So `NNXS_LOG_LEVEL=WARNING nnxs -v build`
logs at INFO.

## Third-party libraries

Libraries that use Python's standard `logging` module (optuna, matplotlib, urllib3, ...)
are routed into the same terminal and files. They are shown at WARNING and above by
default; set `NNXS_LOG_LIBRARY_LEVEL=INFO` to see more.

## For developers: how to log

```python
from loguru import logger as log

from nn_nuclear_xs.utils.logging_helpers import log_df_summary, log_stage

with log_stage("train.fold", fold=k, seed=seed):     # start/end/time + context
    log.info("Training on {} nuclei, validating on {}", n_train, n_val)
    log.debug("Hyper-parameters: {}", params)
    log_df_summary(frame, "training table", key_columns=("energy_mev",))
    log.opt(lazy=True).trace("weights: {}", lambda: model.state_dict())  # lazy: only if shown
```

Rules:
- **Use the message's placeholders**: write `log.info("x={}", x)`, not f-strings. The values
  are formatted only if the record is shown.
- **Pick the level from the table above.** If an INFO line would repeat for every nucleus,
  it belongs at DEBUG.
- **Never log inside vectorised physics functions** (they run on arrays and must stay fast).
  Log once around the call.
- **Before raising, log at ERROR with context.** The CLI then logs the traceback once.
- **Importing a module must not log or configure anything.** Only `setup_logging()`
  (called by the CLI) adds sinks.
- **Print a result table** (as in `exploration/gdr_source_comparison.py`). It is output,
  not a log message.

Tests can capture records with the `log_records` fixture (`tests/conftest.py`).
