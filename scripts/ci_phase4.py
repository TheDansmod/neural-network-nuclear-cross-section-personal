#!/usr/bin/env python3
# Copyright (C) 2026 Danish Mohammad
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
# more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

"""Phase 4 and 5 runs split into shards: one plan for GitHub Actions and a local machine.

The stages are those of ``scripts/phase4_runs.sh`` and ``scripts/phase5_runs.sh`` (``p5_*``,
workflow ``.github/workflows/phase5.yml``); each cross-validation run is split
into shards of whole outer folds (``nnxs train --shard I/N``), and ``nnxs merge-shards``
turns the shards back into ordinary runs, identical to unsharded ones.

Modes:
* ``full``: the real configurations.
* ``trial``: the same stages, folds and sharding with tiny models (2 members, a few
  epochs, a 2-chain NUTS of 10 draws), seed 1 only. It checks the whole machinery
  (data, training, shards, artifacts, merging, the calibration report) in minutes; its
  numbers mean nothing. Trial configurations are written to ``configs/ci_trial/``.

Commands (``uv run python scripts/ci_phase4.py <command> --help``):
* ``matrix``: the GitHub Actions job matrix (JSON) for the chosen mode and stages;
* ``trial-configs``: write the trial configurations;
* ``run-local``: run the plan on this machine, shard by shard, then merge (the local
  alternative to the workflow; the plain local route stays ``scripts/phase4_runs.sh``);
* ``selftest``: run one small configuration unsharded and in shards on this machine and
  check that the merged run is identical (predictions and metrics);
* ``check-data``: check that the built training table is the one the local runs used.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRIAL_DIR = ROOT / "configs" / "ci_trial"
POINTS = ROOT / "data" / "processed" / "bbnn_points.parquet"
# Content fingerprint of the training table every local Phase 4 run used (SHA-256
# 8cdec63b...f13f, rebuild of 2026-12-09, plan 3.5); written by `fingerprint --write`.
# A build on another CPU can differ in the last bits of floating-point features (SIMD
# maths), so the check compares contents, not bytes: exact for non-float columns (in row
# order), relative 1e-9 (of the column's sum of |values|) for float sums, extremes and
# four order-sensitive weighted sums. A float check by rounding was tried and rejected:
# measured values that sit on a rounding boundary flip under last-bit noise.
FINGERPRINT = ROOT / "scripts" / "ci_phase4_data_fingerprint.json"
FLOAT_RTOL = 1e-9
MAX_MATRIX = 256  # GitHub Actions: jobs per matrix


@dataclass(frozen=True)
class Run:
    """One cross-validation run (config x scheme x seed) and how many shards it gets."""

    stage: str
    config: str  # name in configs/ (without .toml)
    scheme: str
    seed: int
    shards: int
    jobs_per_shard: int  # 0 = all cores of the machine

    @property
    def key(self) -> str:
        """A short unique identifier (artifact names)."""
        return f"{self.config.replace('/', '_')}-{self.scheme}-s{self.seed}"


# Shards per run: about four folds per shard, so a 4-core runner fits a shard in one round.
# NUTS and the nested check run one fold per shard on one core (their folds are long and
# sequential inside; see models/nuts.py and models/nested_check.py).
# Phase 5 (scripts/phase5_runs.sh): the base screen on nucleus k-fold, then the final models
# on element-out and experiment-out. The residual networks are small (2 x 64), so a run fits
# on one runner; the ensemble-stacked residual needs the exported Phase 4 predictions
# (`nnxs export-base`), so it is planned only when those are available (with_ensemble_base).
P5_SCREEN = (
    "residual_talys_global",
    "residual_analytic",
    "residual_gbt",
    "residual_ensemble",
    "parametric_smlo",
    "ablations/residual_talys_global_core",
    "ablations/residual_talys_global_ncp",
    "ablations/residual_talys_global_nopen",
    "ablations/residual_talys_global_lam1",
    "ablations/residual_talys_global_lam01",
    "ablations/residual_talys_global_beta05",
)
P5_FINAL_DEFAULT = ("residual_talys_global", "parametric_smlo")


def plan(  # noqa: C901, PLR0912 - one branch per stage
    stages: list[str],
    seeds: list[int],
    experiment_seeds: list[int],
    *,
    p5_models: tuple[str, ...] = P5_FINAL_DEFAULT,
    with_ensemble_base: bool = True,
) -> list[Run]:
    """Return the runs of the selected stages (scripts/phase4_runs.sh, scripts/phase5_runs.sh)."""
    runs: list[Run] = []

    def p5(names: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(n for n in names if with_ensemble_base or n != "residual_ensemble")

    for stage in stages:
        if stage == "p5_screen":
            runs += [Run(stage, n, "nucleus_kfold", s, 1, 0) for n in p5(P5_SCREEN) for s in seeds]
            continue
        if stage == "p5_element":
            runs += [Run(stage, n, "element_out", s, 2, 0) for n in p5(p5_models) for s in seeds]
            continue
        if stage == "p5_experiment":
            runs += [
                Run(stage, n, "experiment_out", s, 3, 0)
                for n in p5(p5_models)
                for s in experiment_seeds
            ]
            continue
        if stage == "no_re":
            runs += [
                Run(stage, "ablations/bbnn_ensemble_no_re", "nucleus_kfold", s, 2, 0)
                for s in seeds
            ]
        elif stage == "no_re_element":  # Phase 5C, C7: no-random-effect ensemble, element-out
            runs += [
                Run(stage, "ablations/bbnn_ensemble_no_re", "element_out", s, 4, 0) for s in seeds
            ]
        elif stage == "kfold":
            runs += [Run(stage, "bbnn_ensemble", "nucleus_kfold", s, 2, 0) for s in seeds]
        elif stage == "element":
            runs += [Run(stage, "bbnn_ensemble", "element_out", s, 4, 0) for s in seeds]
        elif stage == "experiment":
            runs += [
                Run(stage, "bbnn_ensemble", "experiment_out", s, 18, 0) for s in experiment_seeds
            ]
        elif stage == "compare":
            runs += [
                Run(stage, name, scheme, s, 1, 0)
                for name in ("bbnn_mcdropout", "bbnn_laplace")
                for scheme in ("nucleus_kfold", "element_out")
                for s in seeds
            ]
        elif stage == "nuts":
            runs.append(Run(stage, "bnn_nuts", "nucleus_kfold", 1, 5, 1))
        elif stage == "nested":
            runs.append(Run(stage, "bbnn_ensemble_nested", "nucleus_kfold", 1, 5, 1))
        elif stage not in {"predict", "p5_predict"}:  # one unsharded job each
            msg = f"unknown stage {stage!r}"
            raise SystemExit(msg)
    return runs


# ---- trial configurations -------------------------------------------------------------
TRIAL_PARAMS = {
    "bbnn_ensemble": {"hidden": [16], "max_epochs": 5, "patience": 2, "n_members": 2},
    "bbnn_ensemble_nested": {"hidden": [16], "max_epochs": 5, "patience": 2, "n_members": 2},
    "bbnn_mcdropout": {"hidden": [16], "max_epochs": 5, "patience": 2, "n_samples": 5},
    "bbnn_laplace": {"hidden": [16], "max_epochs": 5, "patience": 2},
    "residual_ensemble": {"hidden": [8], "max_epochs": 5, "patience": 2, "n_members": 2},
    "parametric_ensemble": {"hidden": [8], "max_epochs": 5, "patience": 2, "n_members": 2},
    "bnn_nuts": {
        "hidden": [4],
        "num_chains": 2,
        "warmup": 10,
        "samples": 10,
        "max_tree_depth": 3,
        "init_steps": 20,
        "n_probe": 10,
        "keep_draws": 10,
    },
}


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return repr(value)


def write_trial_configs() -> None:
    """configs/ci_trial/<name>.toml: the real config with tiny model parameters.

    The run names stay those of the real configs (so the calibration report finds them);
    trial outputs therefore must never be mixed into the real runs/ directory.
    """
    sources = [
        "bbnn_ensemble",
        "bbnn_ensemble_nested",
        "bbnn_mcdropout",
        "bbnn_laplace",
        "bnn_nuts",
        "ablations/bbnn_ensemble_no_re",
        *P5_SCREEN,
    ]
    for name in sources:
        with (ROOT / "configs" / f"{name}.toml").open("rb") as fh:
            raw = tomllib.load(fh)
        kind = raw["model"]["kind"]
        raw["model"]["params"].update(TRIAL_PARAMS.get(kind, TRIAL_PARAMS["bbnn_ensemble"]))
        raw.setdefault("evaluation", {})["n_boot"] = 200
        lines = [f"name = {_toml(raw.pop('name'))}", f"seed = {_toml(raw.pop('seed', 0))}"]
        for section, values in raw.items():
            flat = {k: v for k, v in values.items() if not isinstance(v, dict)}
            lines += ["", f"[{section}]", *(f"{k} = {_toml(v)}" for k, v in flat.items())]
            for sub, table in ((k, v) for k, v in values.items() if isinstance(v, dict)):
                lines += [
                    "",
                    f"[{section}.{sub}]",
                    *(f"{k} = {_toml(v)}" for k, v in table.items()),
                ]
        out = TRIAL_DIR / f"{name}.toml"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "# generated by scripts/ci_phase4.py trial-configs: TRIAL ONLY\n"
            + "\n".join(lines)
            + "\n"
        )
    print(f"trial configurations written to {TRIAL_DIR.relative_to(ROOT)}")


def config_path(name: str, mode: str) -> str:
    """Path (relative to the repository) of a run's configuration in this mode."""
    base = "configs/ci_trial" if mode == "trial" else "configs"
    return f"{base}/{name}.toml"


# ---- commands --------------------------------------------------------------------------
def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def cmd_matrix(args: argparse.Namespace) -> None:
    """Print {"include": [...]} for the shard jobs (and the run count) as JSON."""
    seeds = [1] if args.mode == "trial" else _ints(args.seeds)
    exp_seeds = [1] if args.mode == "trial" else _ints(args.experiment_seeds)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    models = tuple(m.strip() for m in args.p5_models.split(",") if m.strip())
    include = [
        {
            "id": f"{run.key}-{i}of{run.shards}",
            "config": config_path(run.config, args.mode),
            "scheme": run.scheme,
            "seed": run.seed,
            "shard": f"{i}/{run.shards}",
            "jobs": run.jobs_per_shard,
        }
        for run in plan(
            stages, seeds, exp_seeds, p5_models=models, with_ensemble_base=args.ensemble_base
        )
        for i in range(run.shards)
    ]
    if len(include) > MAX_MATRIX:
        msg = f"{len(include)} shard jobs: more than GitHub's 256 per matrix"
        raise SystemExit(msg)
    print(json.dumps({"include": include}))


def _nnxs(*args: str) -> None:
    command = ["uv", "run", "nnxs", "-q", *args]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)  # noqa: S603


def cmd_run_local(args: argparse.Namespace) -> None:
    """Run every shard of the plan here, one after another, then merge into --runs."""
    if args.mode == "trial":
        write_trial_configs()
    seeds = [1] if args.mode == "trial" else _ints(args.seeds)
    exp_seeds = [1] if args.mode == "trial" else _ints(args.experiment_seeds)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    shards_dir = Path(args.work) / "shards"
    models = tuple(m.strip() for m in args.p5_models.split(",") if m.strip())
    for run in plan(
        stages, seeds, exp_seeds, p5_models=models, with_ensemble_base=args.ensemble_base
    ):
        n_shards = 1 if args.single_shard else run.shards
        for i in range(n_shards):
            _nnxs(
                "train",
                config_path(run.config, args.mode),
                "--seeds",
                str(run.seed),
                "--scheme",
                run.scheme,
                "--shard",
                f"{i}/{n_shards}",
                "--jobs",
                str(args.jobs),
                "--runs",
                str(shards_dir),
            )
    if any(shards_dir.glob("*/")):
        _nnxs("merge-shards", str(shards_dir), "--runs", args.runs)
    if "p5_predict" in stages:
        _nnxs(
            "predict",
            config_path(models[0], args.mode),
            "--seeds",
            ",".join(map(str, seeds)),
            "--jobs",
            str(args.jobs),
            "--out",
            str(Path(args.work) / "predictions"),
        )
    if "predict" in stages:
        _nnxs(
            "predict",
            config_path("bbnn_ensemble", args.mode),
            "--seeds",
            ",".join(map(str, seeds)),
            "--jobs",
            str(args.jobs),
            "--out",
            str(Path(args.work) / "predictions"),
        )


def cmd_selftest(args: argparse.Namespace) -> None:
    """Unsharded vs 3 shards of a tiny ensemble (element-out, 14 folds): must be identical."""
    import pandas as pd  # noqa: PLC0415 - only this command needs the project environment

    write_trial_configs()
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    config = config_path("bbnn_ensemble", "trial")
    common = ["--seeds", "1", "--scheme", "element_out", "--jobs", str(args.jobs)]
    _nnxs("train", config, *common, "--runs", str(work / "whole"))
    for i in range(3):
        _nnxs("train", config, *common, "--shard", f"{i}/3", "--runs", str(work / "shards"))
    _nnxs("merge-shards", str(work / "shards"), "--runs", str(work / "merged"))
    (whole,), (merged,) = (list((work / d).glob("*/")) for d in ("whole", "merged"))
    problems = []
    for name in ("predictions.parquet",):
        a, b = pd.read_parquet(whole / name), pd.read_parquet(merged / name)
        if not a.equals(b):
            problems.append(f"{name} differs")
    problems += [
        f"{name} differs"
        for name in ("metrics_per_nucleus.csv", "metrics_summary.csv")
        if (whole / name).read_bytes() != (merged / name).read_bytes()
    ]
    folds_a = sorted(p.name for p in (whole / "model").iterdir())
    folds_b = sorted(p.name for p in (merged / "model").iterdir())
    if folds_a != folds_b:
        problems.append("model/ fold directories differ")
    for fold in folds_a:
        oob = whole / "model" / fold / "oob_predictions.parquet"
        if oob.is_file() and not pd.read_parquet(oob).equals(
            pd.read_parquet(merged / "model" / fold / "oob_predictions.parquet")
        ):
            problems.append(f"{fold}: out-of-bag predictions differ")
    if problems:
        print("SELFTEST FAILED:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print(
        f"selftest passed: {len(folds_a)} folds; sharded + merged == unsharded "
        "(predictions, out-of-bag predictions, metrics)"
    )


def fingerprint(path: Path) -> dict[str, object]:
    """Row count, column types, exact hashes, and float statistics of a parquet table."""
    import numpy as np  # noqa: PLC0415 - project environment only
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(path)
    # order-sensitive, deterministic projections: a change of one value by more than
    # ~FLOAT_RTOL x (number of rows) of the column's typical size shows in at least one
    index = np.arange(len(frame), dtype=np.float64) + 1.0
    projections = [np.sin(k * index) for k in (1.0, 0.37, 2.71, 5.03)]
    columns: dict[str, object] = {}
    for name in frame.columns:
        col = frame[name]
        entry: dict[str, object] = {"dtype": str(col.dtype)}
        if pd.api.types.is_float_dtype(col):
            v = col.to_numpy(dtype=np.float64)
            ok = np.isfinite(v)
            w = np.where(ok, v, 0.0)
            entry |= {
                "n_finite": int(ok.sum()),
                "sum": float(w.sum()),
                "sum_abs": float(np.abs(w).sum()),
                "weighted": [float((w * p).sum()) for p in projections],
                "min": float(v[ok].min()) if ok.any() else None,
                "max": float(v[ok].max()) if ok.any() else None,
            }
        else:
            text = col.astype(str).str.cat(sep="\x1f")
            entry["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        columns[name] = entry
    return {"n_rows": len(frame), "columns": columns}


def compare_fingerprints(expected: dict, actual: dict) -> list[str]:  # type: ignore[type-arg]  # noqa: C901 - one check per field
    """Human-readable differences beyond FLOAT_RTOL (empty when the contents agree)."""
    problems = []
    if expected["n_rows"] != actual["n_rows"]:
        problems.append(f"rows: {actual['n_rows']} != {expected['n_rows']}")
    exp_cols, act_cols = expected["columns"], actual["columns"]
    if list(exp_cols) != list(act_cols):
        problems.append(
            f"columns differ: missing {sorted(set(exp_cols) - set(act_cols))}, "
            f"extra {sorted(set(act_cols) - set(exp_cols))}"
        )
    for name in (c for c in exp_cols if c in act_cols):
        e, a = exp_cols[name], act_cols[name]
        if e["dtype"] != a["dtype"]:
            problems.append(f"{name}: dtype {a['dtype']} != {e['dtype']}")
        elif "sha256" in e:
            if e["sha256"] != a["sha256"]:
                problems.append(f"{name}: values differ (exact column)")
        else:
            if e["n_finite"] != a["n_finite"]:
                problems.append(f"{name}: {a['n_finite']} finite values != {e['n_finite']}")
            scale = max(abs(e["sum_abs"]), 1e-300)
            pairs = [
                ("sum", e["sum"], a["sum"]),
                ("min", e["min"], a["min"]),
                ("max", e["max"], a["max"]),
            ]
            pairs += [
                (f"weighted[{i}]", ev, av)
                for i, (ev, av) in enumerate(zip(e["weighted"], a["weighted"], strict=True))
            ]
            for key, ev, av in pairs:
                if (ev is None) != (av is None):
                    problems.append(f"{name}.{key}: {av} != {ev}")
                elif ev is not None and abs(av - ev) > FLOAT_RTOL * scale:
                    problems.append(
                        f"{name}.{key}: {av!r} != {ev!r} (rel {abs(av - ev) / scale:.1e})"
                    )
    return problems


def cmd_fingerprint(args: argparse.Namespace) -> None:
    """Print the fingerprint of the built table, or write it as the reference."""
    fp = fingerprint(POINTS)
    if args.write:
        FINGERPRINT.write_text(json.dumps(fp, indent=1) + "\n")
        print(f"reference written to {FINGERPRINT.relative_to(ROOT)}")
    else:
        print(json.dumps(fp, indent=1))


def cmd_check_data(_args: argparse.Namespace) -> None:
    """Fail unless the built training table has the contents of the local one."""
    digest = hashlib.sha256(POINTS.read_bytes()).hexdigest()
    expected = json.loads(FINGERPRINT.read_text())
    actual = fingerprint(POINTS)
    problems = compare_fingerprints(expected, actual)
    if problems:
        print(f"DATA MISMATCH ({POINTS.name}, sha256 {digest}):\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    exact = sum(
        1
        for c, e in expected["columns"].items()
        if "sum" in e
        and (e["sum"], e["weighted"])
        != (actual["columns"][c]["sum"], actual["columns"][c]["weighted"])
    )
    print(
        f"data ok: {POINTS.name} ({actual['n_rows']} rows, {len(actual['columns'])} columns) "
        f"matches the reference; sha256 {digest}; float columns differing in the last bits "
        f"(within {FLOAT_RTOL:g}): {exact}"
    )


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    stages_help = (
        "comma-separated: no_re,no_re_element,kfold,element,experiment,compare,nuts,nested,"
        "predict (Phase 4); "
        "p5_screen,p5_element,p5_experiment,p5_predict (Phase 5)"
    )
    for name in ("matrix", "run-local"):
        p = sub.add_parser(name)
        p.add_argument("--mode", choices=("trial", "full"), default="trial")
        p.add_argument(
            "--stages", default="element,experiment,compare,nuts,nested,predict", help=stages_help
        )
        p.add_argument("--seeds", default="1,2,3,4,5", help="seeds (full mode)")
        p.add_argument("--experiment-seeds", default="1", help="experiment-out seeds (full)")
        p.add_argument(
            "--p5-models",
            default=",".join(P5_FINAL_DEFAULT),
            help="Phase 5 configs for p5_element / p5_experiment / p5_predict (first predicts)",
        )
        p.add_argument(
            "--ensemble-base",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="plan residual_ensemble (needs the exported Phase 4 predictions)",
        )
        if name == "run-local":
            p.add_argument("--jobs", type=int, default=4, help="folds in parallel per shard")
            p.add_argument("--work", default="ci-out", help="shard and prediction directory")
            p.add_argument(
                "--single-shard",
                action="store_true",
                help="one shard per run (quick local check of the stages)",
            )
            p.add_argument(
                "--runs",
                default="ci-out/runs",
                help="where merged runs go (use runs/ only in full mode)",
            )
    sub.add_parser("trial-configs")
    st = sub.add_parser("selftest")
    st.add_argument("--jobs", type=int, default=1)
    st.add_argument("--work", default="ci-out/selftest")
    sub.add_parser("check-data")
    fp = sub.add_parser("fingerprint")
    fp.add_argument("--write", action="store_true", help="write the reference file")
    args = parser.parse_args()
    {
        "matrix": cmd_matrix,
        "run-local": cmd_run_local,
        "trial-configs": lambda _a: write_trial_configs(),
        "selftest": cmd_selftest,
        "check-data": cmd_check_data,
        "fingerprint": cmd_fingerprint,
    }[args.command](args)
    sys.exit(0)


if __name__ == "__main__":
    main()
