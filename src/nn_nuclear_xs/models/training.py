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

"""Cross-validated training and evaluation: ``nnxs train`` and ``nnxs evaluate``.

:func:`train` builds the training table, makes the outer folds, and for each fold fits
a model on the training nuclei and predicts the held-out nuclei. The out-of-fold
predictions are written to the run directory, then :func:`evaluate` computes the
metrics and plots from them. ``nnxs evaluate <run_dir>`` repeats only the evaluation.

Models implement :class:`Model`: ``fit(table, rows)`` and ``predict(table, rows)``. The
Phase 2 models are physics baselines without trainable parameters:

* ``smlo_sys``: sigma(gamma,n) = sigma_abs from the SMLO systematics (deflib
  deformation). Between S_n + 1 MeV and S_2n almost every absorbed photon emits one
  neutron, so this is the natural zero-parameter baseline there; above S_2n it
  overestimates (gamma,n) because (gamma,2n) takes part of the flux.
* ``smlo_sys_frdm``, ``d1m``: the same with FRDM2012 deformation or D1M+QRPA strength.
"""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log
from threadpoolctl import threadpool_limits

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.evaluation import plots
from nn_nuclear_xs.evaluation.metrics import per_nucleus_metrics, summarise
from nn_nuclear_xs.models.data import (
    POINT_FILTERS,
    TrainingTable,
    build_training_table,
    drop_feature_groups,
    load_points,
    total_uncertainty,
    with_raw_targets,
)
from nn_nuclear_xs.models.normalisation_check import fold_normalised_points
from nn_nuclear_xs.models.run_record import (
    DataSelection,
    RunConfig,
    create_run_dir,
    load_run_config,
    missing_files,
    provenance,
)
from nn_nuclear_xs.models.splits import Fold, check_fold, make_folds
from nn_nuclear_xs.utils.logging_helpers import format_count, log_stage
from nn_nuclear_xs.utils.seeding import seed_everything

IntArray = npt.NDArray[np.int64]
PRED_COLUMN = "pred_mb"
# a shard run (``nnxs train --shard I/N``) writes these instead of predictions.parquet;
# ``nnxs merge-shards`` (models.shards) turns a complete set into one normal run
SHARD_FILE = "shard.json"
SHARD_PREDICTIONS = "shard_predictions.parquet"
# lanthanide plots per run (one per nucleus); all lanthanides with data fit in this
MAX_NUCLEUS_PLOTS = 60


class Model(Protocol):
    """What :func:`train` needs from a model."""

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Fit on ``table.frame.iloc[rows]`` only."""
        ...

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Return a frame with ``pred_mb`` (and optionally ``pred_lo``/``pred_hi``)."""
        ...

    def save(self, directory: Path) -> None:
        """Write whatever is needed to reuse the fitted model."""
        ...


class ColumnBaseline:
    """Predict sigma(gamma,n) as an existing physics column (no fitted parameters)."""

    def __init__(self, column: str) -> None:
        """Remember which column is the prediction."""
        self.column = column

    def fit(self, table: TrainingTable, rows: IntArray) -> None:  # noqa: ARG002 - protocol
        """Nothing to fit (logged so the run log shows the fold was processed)."""
        log.debug("{}: no parameters to fit ({} training rows ignored)", self.column, len(rows))

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Return the physics column at the requested rows."""
        return pd.DataFrame({PRED_COLUMN: table.frame[self.column].to_numpy()[rows]})

    def save(self, directory: Path) -> None:
        """Record what the baseline is."""
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(json.dumps({"column": self.column}) + "\n")


def _columns(config: RunConfig, table: TrainingTable) -> tuple[str, ...]:
    """Feature columns of the run: the feature set minus ablated groups."""
    groups = list(config.model.params.get("drop_groups", []))
    return (
        drop_feature_groups(table.feature_set.columns, groups)
        if groups
        else table.feature_set.columns
    )


def make_model(config: RunConfig, table: TrainingTable) -> Model:  # noqa: PLR0911 - one return per kind
    """Instantiate the configured model (``config.seed`` seeds its randomness).

    Kinds: ``smlo_sys``, ``smlo_sys_frdm``, ``d1m`` (physics columns, no fit), ``bbnn``
    (corrected BB-NN; nested tuning when ``params.n_trials`` > 0), ``thesis_mlp`` (thesis
    replica; ``params.n_trials``, default 15), ``gbt`` (gradient-boosted trees), and the
    Phase 4 ``bbnn_hetero`` (one heteroscedastic BB-NN with data-set factors) and
    ``bbnn_ensemble`` (deep ensemble of those; models.uq), and their comparisons
    ``bbnn_mcdropout`` and ``bbnn_laplace`` (models.uq_compare), and ``bnn_nuts`` (models.nuts);
    Phase 5 ``residual_ensemble`` (a base corrected by exp(g); models.residual) and
    ``parametric_ensemble`` (per-nucleus SMLO parameters; models.parametric).
    """
    from nn_nuclear_xs.models.gbt import GBTModel, GBTParams  # noqa: PLC0415
    from nn_nuclear_xs.models.hpo import ThesisReplica, TunedBBNN  # noqa: PLC0415
    from nn_nuclear_xs.models.nn import BBNNModel, BBNNParams  # noqa: PLC0415

    kind, params = config.model.kind, dict(config.model.params)
    columns = _columns(config, table)
    column_baselines = {
        "smlo_sys": "sigma_abs_smlo_deflib",
        "smlo_sys_frdm": "sigma_abs_smlo_frdm",
        "d1m": "sigma_abs_d1m",
    }
    if kind in column_baselines:
        return ColumnBaseline(column_baselines[kind])
    if kind == "bbnn":
        n_trials = int(params.get("n_trials", 0))
        base = BBNNParams.from_dict({**params, "seed": config.seed})
        if n_trials > 0:
            return TunedBBNN(
                base, columns, n_trials=n_trials, inner_k=int(params.get("inner_k", 3))
            )
        return BBNNModel(base, columns)
    if kind == "thesis_mlp":
        return ThesisReplica(columns, n_trials=int(params.get("n_trials", 15)), seed=config.seed)
    if kind == "gbt":
        return GBTModel(GBTParams.from_dict({**params, "seed": config.seed}), columns)
    if kind in PHASE4_KINDS:
        return _uq_model(kind, params, columns, config.seed)
    if kind in PHASE5_KINDS:
        return _phase5_model(kind, params, columns, config.seed)
    if kind in {"talys", "analytic"}:
        return _talys_model(kind, params)
    known = [
        *column_baselines,
        "bbnn",
        "thesis_mlp",
        "gbt",
        *PHASE4_KINDS,
        *PHASE5_KINDS,
        "talys",
        "analytic",
    ]
    msg = f"unknown model kind {kind!r}; choose one of {sorted(known)}"
    raise KeyError(msg)


PHASE4_KINDS = frozenset(
    {
        "bbnn_hetero",
        "bbnn_ensemble",
        "bbnn_ensemble_nested",
        "bbnn_mcdropout",
        "bbnn_laplace",
        "bnn_nuts",
    }
)


def _uq_model(kind: str, params: dict[str, Any], columns: tuple[str, ...], seed: int) -> Model:
    """Build a Phase 4 uncertainty model (models.uq, uq_compare, nuts, nested_check)."""
    if kind == "bnn_nuts":
        from nn_nuclear_xs.models.nuts import NUTSBNN, NUTSParams  # noqa: PLC0415

        return NUTSBNN(NUTSParams.from_dict({**params, "seed": seed}), columns)
    from nn_nuclear_xs.models.uq import DeepEnsemble, HeteroscedasticBBNN, UQParams  # noqa: PLC0415
    from nn_nuclear_xs.models.uq_compare import (  # noqa: PLC0415
        LastLayerLaplaceBBNN,
        MCDropoutBBNN,
    )

    extra = {
        k: params.pop(k) for k in ("n_samples", "likelihood_weighting", "inner_k") if k in params
    }
    uq = UQParams.from_dict({**params, "seed": seed})
    if kind == "bbnn_ensemble_nested":
        from nn_nuclear_xs.models.nested_check import NestedEnsembleCheck  # noqa: PLC0415

        return NestedEnsembleCheck(uq, columns, inner_k=int(extra.get("inner_k", 4)))
    if kind == "bbnn_hetero":
        return HeteroscedasticBBNN(uq, columns)
    if kind == "bbnn_ensemble":
        return DeepEnsemble(uq, columns)
    if kind == "bbnn_mcdropout":
        return MCDropoutBBNN(uq, columns, n_samples=int(extra.get("n_samples", 100)))
    return LastLayerLaplaceBBNN(
        uq, columns, likelihood_weighting=str(extra.get("likelihood_weighting", "nucleus"))
    )


PHASE5_KINDS = frozenset({"residual_ensemble", "parametric_ensemble"})


def _phase5_model(kind: str, params: dict[str, Any], columns: tuple[str, ...], seed: int) -> Model:
    """Build a Phase 5 model: the residual (models.residual) or parametric (models.parametric)."""
    if kind == "residual_ensemble":
        from nn_nuclear_xs.models.residual import ResidualModel, ResidualParams  # noqa: PLC0415

        return ResidualModel(ResidualParams.from_dict({**params, "seed": seed}), columns)
    from nn_nuclear_xs.models.parametric import ParametricModel, ParametricParams  # noqa: PLC0415

    return ParametricModel(ParametricParams.from_dict({**params, "seed": seed}), columns)


def _talys_model(kind: str, params: dict[str, object]) -> Model:
    """TALYS (``params.variant``, required) or analytic (``variant``, default ``global``).

    ``params.talys_xs`` (optional) is the path of the parsed TALYS table; the default is
    ``data/processed/talys/talys_xs.parquet``.
    """
    from nn_nuclear_xs.models.talys_baseline import (  # noqa: PLC0415
        AnalyticBaseline,
        TalysBaseline,
        load_talys_xs,
    )

    unknown = sorted(set(params) - {"variant", "talys_xs"})
    if unknown:
        msg = f"unknown {kind} parameter(s): {unknown}"
        raise ValueError(msg)
    path = params.get("talys_xs")
    talys_xs = load_talys_xs(path=Path(str(path)) if path else None)
    if kind == "analytic":
        return AnalyticBaseline(talys_xs, str(params.get("variant", "global")))
    if "variant" not in params:
        msg = "model kind 'talys' needs [model.params] variant, e.g. 'global'"
        raise ValueError(msg)
    return TalysBaseline(str(params["variant"]), talys_xs)


def _fold_table(table: TrainingTable, fold: Fold, data_config: DataConfig) -> TrainingTable:
    """Renormalise the table's targets without the fold's test nuclei."""
    renormalised = fold_normalised_points(table.frame, fold, data_config)
    renormalised["dy"] = total_uncertainty(renormalised)
    return TrainingTable(renormalised, table.feature_set, table.point_filter)


def _training_rows(config: RunConfig, table: TrainingTable, fold: Fold) -> IntArray:
    """Return the fold's training rows, restricted by ``data.train_filter`` if set."""
    if not config.data.train_filter:
        return fold.train
    keep = POINT_FILTERS[config.data.train_filter](table.frame).to_numpy(dtype=bool)
    rows = fold.train[keep[fold.train]]
    log.info(
        "Training filter {!r}: {} of {} training points kept",
        config.data.train_filter,
        format_count(len(rows)),
        format_count(len(fold.train)),
    )
    return rows


def _run_fold(  # noqa: PLR0913, PLR0917 - everything a worker process needs (picklable)
    config: RunConfig,
    table: TrainingTable,
    fold: Fold,
    data_config: DataConfig,
    run_dir: Path,
    in_worker: bool,  # noqa: FBT001
) -> pd.DataFrame:
    """Fit on the fold's training nuclei and predict its test nuclei.

    In a worker process logging goes to the run's ``run.log`` only and the seed is set
    again. Every fold (worker or not) runs with one native thread: PyTorch via
    seed_everything, OpenMP/BLAS (scikit-learn's boosting, NumPy) via threadpoolctl. So
    results do not depend on ``jobs``, and N workers use N cores (without the limit each
    boosting worker spread over all cores, oversubscribing the machine).
    """
    if in_worker:
        log.remove()
        log.add(run_dir / "run.log", level="DEBUG", encoding="utf-8")
        seed_everything(config.seed)
    with threadpool_limits(limits=1), log_stage("train.fold", fold=fold.name):
        check_fold(table.frame, fold)
        fold_table = (
            _fold_table(table, fold, data_config) if config.data.fold_normalisation else table
        )
        train_rows = _training_rows(config, fold_table, fold)
        fit_table = fold_table
        if config.data.train_on_raw:
            fit_table = replace(fold_table, frame=with_raw_targets(fold_table.frame, train_rows))
        model = make_model(config, fit_table)
        model.fit(fit_table, train_rows)
        pred = model.predict(fold_table, fold.test)
        model.save(run_dir / "model" / fold.name)
        rows = fold_table.frame.iloc[fold.test].reset_index(drop=True)
        log.info(
            "{}: predicted {} points of {} held-out nuclei",
            fold.name,
            format_count(len(fold.test)),
            len(fold.test_nuclei),
        )
        return pd.concat([rows, pred], axis=1).assign(fold=fold.name)


def selected_z_range(config: RunConfig) -> tuple[int, int] | None:
    """Return the configured Z range, or None for the default (everything built)."""
    default = DataSelection()
    selected = (config.data.z_min, config.data.z_max)
    return None if selected == (default.z_min, default.z_max) else selected


def parse_shard(value: str) -> tuple[int, int]:
    """Parse ``"I/N"`` (0 <= I < N) into ``(I, N)``."""
    try:
        index_text, count_text = value.split("/")
        index, count = int(index_text), int(count_text)
    except ValueError as exc:
        msg = f"shard must look like I/N (e.g. 0/4), got {value!r}"
        raise ValueError(msg) from exc
    if count < 1 or not 0 <= index < count:
        msg = f"shard {value!r}: need N >= 1 and 0 <= I < N"
        raise ValueError(msg)
    return index, count


def select_shard(folds: list[Fold], index: int, count: int) -> list[Fold]:
    """Return shard ``index`` of ``count``: every ``count``-th fold, starting at ``index``.

    Round robin rather than contiguous blocks, so each shard gets a mix of the folds (in
    experiment-out, neighbouring folds tend to be similar in size).
    """
    selected = [f for i, f in enumerate(folds) if i % count == index]
    if not selected:
        msg = f"shard {index}/{count} is empty: only {len(folds)} folds"
        raise ValueError(msg)
    return selected


def train(
    config: RunConfig,
    data_config: DataConfig,
    runs_root: Path = Path("runs"),
    *,
    jobs: int = 1,
    shard: tuple[int, int] | None = None,
) -> Path:
    """Cross-validate ``config`` and write a complete run directory; returns its path.

    With ``jobs`` > 1 the folds run in parallel processes (spawned, one PyTorch thread
    each); predictions are identical to ``jobs = 1``.

    With ``shard = (I, N)`` only the folds of shard I (``select_shard``) are run and the
    directory is a *shard run*: ``shard.json`` and ``shard_predictions.parquet`` instead
    of ``predictions.parquet``, and no evaluation. ``nnxs merge-shards`` combines the N
    shards into one run that equals the unsharded run (each fold is fitted the same way
    whichever process runs it; tested).
    """
    label = f"shard{shard[0]}of{shard[1]}" if shard else None
    run_dir = create_run_dir(config, runs_root, label=label)
    sink = log.add(run_dir / "run.log", level="DEBUG", encoding="utf-8")
    try:
        with log_stage("train", run=run_dir.name):
            seed_state = seed_everything(config.seed)
            (run_dir / "provenance.json").write_text(
                json.dumps(provenance(config, data_config, asdict(seed_state)), indent=2) + "\n"
            )
            table = build_training_table(
                load_points(data_config),
                feature_set=config.data.feature_set,
                point_filter=config.data.point_filter,
                allow_leaky=config.data.allow_leaky,
                config=data_config,
                z_range=selected_z_range(config),
            )
            folds = make_folds(
                table.frame, config.split.scheme, k=config.split.k, seed=config.seed
            )
            all_names = [f.name for f in folds]
            if shard is not None:
                folds = select_shard(folds, *shard)
                log.info(
                    "Shard {}/{}: {} of {} folds: {}",
                    shard[0],
                    shard[1],
                    len(folds),
                    len(all_names),
                    ", ".join(f.name for f in folds),
                )
            if jobs > 1:
                log.info("Running {} folds in {} worker processes", len(folds), jobs)
                context = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
                    futures = [
                        pool.submit(_run_fold, config, table, f, data_config, run_dir, True)  # noqa: FBT003
                        for f in folds
                    ]
                    predictions = [future.result() for future in futures]
            else:
                predictions = [
                    _run_fold(config, table, f, data_config, run_dir, False)  # noqa: FBT003
                    for f in folds
                ]
            combined = pd.concat(predictions, ignore_index=True)
            if shard is not None:
                combined.to_parquet(run_dir / SHARD_PREDICTIONS)
                record = {
                    "index": shard[0],
                    "count": shard[1],
                    "folds": [f.name for f in folds],
                    "all_folds": all_names,
                }
                (run_dir / SHARD_FILE).write_text(json.dumps(record, indent=2) + "\n")
                log.success("Shard {}/{} complete: {}", shard[0], shard[1], run_dir)
            else:
                combined.to_parquet(run_dir / "predictions.parquet")
                evaluate(run_dir)
    finally:
        log.remove(sink)
    return run_dir


def fold_averaged_metrics(predictions: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    """Per (nucleus, window) metrics; averaged over folds where folds overlap.

    For disjoint folds (k-fold, element-out) each nucleus is predicted once and this is
    the plain per-nucleus metric. With experiment-out, a nucleus held out by several
    experiments' folds counts once, with the mean of its per-fold metrics.
    """
    per_fold = [
        per_nucleus_metrics(
            grp, PRED_COLUMN, min_significance=config.evaluation.min_significance
        ).assign(fold=fold)
        for fold, grp in predictions.groupby("fold")
    ]
    combined = pd.concat(per_fold, ignore_index=True)
    numeric = [c for c in combined.columns if c not in {"nucleus", "window", "fold"}]
    out = combined.groupby(["nucleus", "window"], as_index=False)[numeric].mean()
    out["n_folds"] = combined.groupby(["nucleus", "window"]).size().to_numpy()
    return out


def evaluate(run_dir: Path) -> pd.DataFrame:
    """Compute metrics and plots of a run from its predictions; returns the summary."""
    config = load_run_config(run_dir / "config.toml")
    with log_stage("evaluate", run=run_dir.name):
        predictions = pd.read_parquet(run_dir / "predictions.parquet")
        per_nucleus = fold_averaged_metrics(predictions, config)
        per_nucleus.to_csv(run_dir / "metrics_per_nucleus.csv", index=False)
        summary = summarise(per_nucleus, n_boot=config.evaluation.n_boot, seed=config.seed)
        summary.to_csv(run_dir / "metrics_summary.csv", index=False)
        for row in summary[summary["metric"] == "ln_rms"].to_dict("records"):
            log.info(
                "{}: median ln-RMS over {} nuclei = {:.3f} [{:.3f}, {:.3f}]",
                row["window"],
                row["n_nuclei"],
                row["median"],
                row["median_lo"],
                row["median_hi"],
            )
        if config.evaluation.plots:
            _plots(run_dir, predictions, per_nucleus)
        absent = missing_files(run_dir)
        if absent:
            msg = f"run directory {run_dir} is incomplete: {absent}"
            raise RuntimeError(msg)
        log.success("Run {} evaluated; record complete", run_dir.name)
    return summary


def _plots(run_dir: Path, predictions: pd.DataFrame, per_nucleus: pd.DataFrame) -> None:
    plots.save(
        plots.plot_residual_heatmap(per_nucleus, "ln_bias"),
        run_dir / "plots" / "ln_bias_heatmap.png",
    )
    lanthanides = predictions[predictions["is_lanthanide"]]
    for i, ((nucleus, fold), grp) in enumerate(lanthanides.groupby(["nucleus", "fold"])):
        if i >= MAX_NUCLEUS_PLOTS:
            break
        fig = plots.plot_cross_section(
            grp, f"{nucleus} (held out in {fold})", pred_column=PRED_COLUMN
        )
        plots.save(fig, run_dir / "plots" / "nuclei" / f"{nucleus}_{fold}.png")
    log.info("Plots written to {}", run_dir / "plots")


def train_from_file(  # noqa: PLR0913 - keyword-only CLI options
    config_path: Path,
    data_config: DataConfig,
    runs_root: Path = Path("runs"),
    *,
    seeds: list[int] | None = None,
    jobs: int = 1,
    scheme: str | None = None,
    shard: tuple[int, int] | None = None,
) -> list[Path]:
    """``nnxs train <config.toml> [--seeds 1,2,3] [--jobs N] [--scheme S] [--shard I/N]``.

    One run per seed (with ``shard``: one shard run per seed, see :func:`train`).

    ``scheme`` replaces the configured split scheme; the run name is kept, and reports
    tell runs apart by the scheme recorded in each run's ``config.toml``.
    """
    config = load_run_config(config_path)
    if scheme is not None:
        # replace() re-runs RunConfig.__post_init__, which validates the scheme name
        config = replace(config, split=replace(config.split, scheme=scheme))
    if not seeds:
        return [train(config, data_config, runs_root, jobs=jobs, shard=shard)]
    return [
        train(
            replace(config, name=f"{config.name}_s{seed}", seed=seed),
            data_config,
            runs_root,
            jobs=jobs,
            shard=shard,
        )
        for seed in seeds
    ]
