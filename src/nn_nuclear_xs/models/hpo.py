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

"""Hyper-parameter optimisation *inside* each outer fold (nested cross-validation).

:class:`TunedBBNN` is a model whose ``fit(table, rows)`` receives only the rows of the
outer training fold. It

1. splits those rows into ``inner_k`` nucleus folds (models/splits.inner_folds);
2. runs an Optuna TPE search (seeded): each trial trains on the inner-training nuclei,
   early-stops on the inner-validation nuclei, and is scored there by the balanced chi^2
   with *fixed* floors (r = 5 %, s0 = 1 mb), so trials with different loss floors are
   comparable. The trial's objective is the mean over inner folds (median pruning after
   each inner fold);
3. refits the best configuration on all outer-training rows, early-stopping on 20 % of
   those nuclei.

The outer test nuclei never enter any of this (they are not in ``rows``), which is the
point of nested CV: the outer score is an honest estimate for unseen nuclei. Using the
same inner-validation nuclei for early stopping and for the trial score makes the *inner*
score slightly optimistic; it does not affect the outer estimate.

:class:`ThesisReplica` reproduces the thesis's search instead (diagnostic): 15 trials over
its Keras space, selected by the **training** loss. The thesis used KerasTuner's
Gaussian-process ``BayesianOptimization``; Optuna's TPE is used here (a different
sampler over the same space and budget; the flaw being measured is the selection on
training loss, not the sampler).
"""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import optuna
import pandas as pd
import torch
from loguru import logger as log

from nn_nuclear_xs.models.data import TrainingTable
from nn_nuclear_xs.models.nn import (
    BBNNModel,
    BBNNParams,
    ThesisMLP,
    ThesisParams,
    balanced_chi2,
    nucleus_weights,
)
from nn_nuclear_xs.models.splits import Fold, inner_folds

IntArray = npt.NDArray[np.int64]
SCORE_REL_FLOOR = 0.05
SCORE_ABS_FLOOR_MB = 1.0


def route_optuna_logging() -> None:
    """Send Optuna's warnings through our logging; drop its per-trial INFO lines.

    On first use Optuna attaches its own stderr handler to the ``optuna`` logger and
    stops propagation (Optuna 5.0.0 ``optuna.logging``), so its records would bypass the
    InterceptHandler and never reach the log files. Trial results are logged by
    :class:`TunedBBNN` itself.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    optuna.logging.disable_default_handler()
    optuna.logging.enable_propagation()


def score(table: TrainingTable, rows: IntArray, pred_mb: npt.ArrayLike) -> float:
    """Balanced chi^2 with fixed floors: the objective of every tuning trial."""
    frame = table.frame.iloc[rows]
    return float(
        balanced_chi2(
            torch.tensor(np.asarray(pred_mb), dtype=torch.float64),
            torch.tensor(frame["sigma_norm_mb"].to_numpy(), dtype=torch.float64),
            torch.tensor(frame["dy"].to_numpy(), dtype=torch.float64),
            torch.tensor(nucleus_weights(frame["nucleus"]), dtype=torch.float64),
            rel_floor=SCORE_REL_FLOOR,
            abs_floor_mb=SCORE_ABS_FLOOR_MB,
        )
    )


def suggest_bbnn(trial: optuna.trial.BaseTrial, base: BBNNParams) -> BBNNParams:
    """Sample from the plan 3.2 search space (activation fixed to SiLU)."""
    depth = trial.suggest_int("depth", 2, 4)
    width = trial.suggest_int("width", 32, 256, step=32)
    return replace(
        base,
        hidden=[width] * depth,
        dropout=trial.suggest_float("dropout", 0.0, 0.2),
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        rel_floor=trial.suggest_categorical("rel_floor", [0.03, 0.05, 0.1]),
    )


class TunedBBNN:
    """BB-NN with nested Optuna tuning inside ``fit`` (implements training.Model)."""

    def __init__(
        self, base: BBNNParams, columns: tuple[str, ...], *, n_trials: int, inner_k: int
    ) -> None:
        """Remember the search settings."""
        self.base = base
        self.columns = columns
        self.n_trials = n_trials
        self.inner_k = inner_k
        self.best: BBNNParams | None = None
        self.trials: pd.DataFrame | None = None
        self.model: BBNNModel | None = None
        self.seen_rows: set[int] = set()  # every row any trial touched (for T3.6)

    def _objective(self, table: TrainingTable, folds: list[Fold]) -> Any:  # noqa: ANN401
        def objective(trial: optuna.Trial) -> float:
            params = suggest_bbnn(trial, self.base)
            scores = []
            for step, inner in enumerate(folds):
                self.seen_rows.update(inner.train.tolist())
                self.seen_rows.update(inner.test.tolist())
                model = BBNNModel(params, self.columns)
                model.fit(table, inner.train, validation_rows=inner.test)
                scores.append(
                    score(table, inner.test, model.predict_frame(table.frame.iloc[inner.test]))
                )
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    log.debug("Trial {} pruned after inner fold {}", trial.number, step)
                    raise optuna.TrialPruned
            value = float(np.mean(scores))
            log.debug("Trial {}: inner score {:.4g} with {}", trial.number, value, trial.params)
            return value

        return objective

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Tune on the inner folds of ``rows``, then refit the best on all of ``rows``."""
        route_optuna_logging()
        outer = Fold("outer", rows, np.array([], dtype=np.int64), ())
        folds = inner_folds(table.frame, outer, k=self.inner_k, seed=self.base.seed)
        sampler = optuna.samplers.TPESampler(seed=self.base.seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
        study.optimize(self._objective(table, folds), n_trials=self.n_trials)
        self.trials = study.trials_dataframe()
        self.best = suggest_bbnn(optuna.trial.FixedTrial(study.best_params), self.base)
        log.info(
            "Tuning: {} trials ({} pruned); best inner score {:.4g} with {}",
            len(study.trials),
            sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
            study.best_value,
            study.best_params,
        )
        self.model = BBNNModel(self.best, self.columns)
        self.model.fit(table, rows)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Predictions of the refitted best model."""
        if self.model is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        return self.model.predict(table, rows)

    def save(self, directory: Path) -> None:
        """Write the refitted model, the best parameters and all trials."""
        if self.model is not None:
            self.model.save(directory)
        if self.best is not None:
            (directory / "best_params.json").write_text(
                json.dumps(asdict(self.best), indent=2) + "\n"
            )
        if self.trials is not None:
            self.trials.to_csv(directory / "trials.csv", index=False)


# --------------------------------------------------------------------------------------
# thesis replica
# --------------------------------------------------------------------------------------


def suggest_thesis(trial: optuna.trial.BaseTrial, seed: int) -> ThesisParams:
    """Sample from the thesis's Keras search space.

    As in ``origin/main:Training_Codes/train_ld_egsm.py``: 2-5 layers of 64-256 units
    (step 64); per layer an activation from relu/elu/swish (= SiLU) and optional dropout
    0.1-0.3 (step 0.1); Adam learning rate 1e-4 to 1e-2 (log).
    """
    depth = trial.suggest_int("num_layers", 2, 5)
    hidden, activation, dropout = [], [], []
    for i in range(depth):
        hidden.append(trial.suggest_int(f"units_{i}", 64, 256, step=64))
        activation.append(trial.suggest_categorical(f"activation_{i}", ["relu", "elu", "silu"]))
        use = trial.suggest_categorical(f"dropout_{i}", [False, True])
        dropout.append(trial.suggest_float(f"drop_rate_{i}", 0.1, 0.3, step=0.1) if use else 0.0)
    return ThesisParams(
        hidden=hidden,
        activation=activation,
        dropout=dropout,
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        seed=seed,
    )


class ThesisReplica:
    """The thesis's tuner: N trials, the best chosen by **training** loss (its flaw)."""

    def __init__(self, columns: tuple[str, ...], *, n_trials: int, seed: int) -> None:
        """Remember the search settings."""
        self.columns = columns
        self.n_trials = n_trials
        self.seed = seed
        self.model: ThesisMLP | None = None

    def fit(self, table: TrainingTable, rows: IntArray) -> None:
        """Search and keep the model with the lowest training loss."""
        models: list[ThesisMLP] = []

        def objective(trial: optuna.Trial) -> float:
            model = ThesisMLP(suggest_thesis(trial, self.seed), self.columns)
            model.fit(table, rows)
            models.append(model)
            return model.final_train_loss

        route_optuna_logging()
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.optimize(objective, n_trials=self.n_trials)
        self.model = models[study.best_trial.number]
        log.info("Thesis replica: best training loss {:.4g}", study.best_value)

    def predict(self, table: TrainingTable, rows: IntArray) -> pd.DataFrame:
        """Predictions of the selected model."""
        if self.model is None:
            msg = "predict called before fit"
            raise RuntimeError(msg)
        return self.model.predict(table, rows)

    def save(self, directory: Path) -> None:
        """Write the selected model."""
        if self.model is not None:
            self.model.save(directory)


# --------------------------------------------------------------------------------------
# from a tuned run to a fixed configuration (plan 3.4 item 4)
# --------------------------------------------------------------------------------------

# fields of BBNNParams that describe the network and training, not the run
_RUN_FIELDS = frozenset({"seed", "device"})


def fold_winners(run_dir: Path) -> pd.DataFrame:
    """One row per outer fold of a tuned run: its best inner score and parameters."""
    rows = []
    for fold_dir in sorted((run_dir / "model").iterdir()):
        trials_path, best_path = fold_dir / "trials.csv", fold_dir / "best_params.json"
        if not (trials_path.is_file() and best_path.is_file()):
            continue
        trials = pd.read_csv(trials_path)
        complete = trials[trials["state"] == "COMPLETE"]
        best = json.loads(best_path.read_text())
        rows.append(
            {
                "fold": fold_dir.name,
                "best_inner_score": float(complete["value"].min()),
                "n_trials": len(trials),
                "n_pruned": int((trials["state"] == "PRUNED").sum()),
                **{k: v for k, v in best.items() if k not in _RUN_FIELDS},
            }
        )
    if not rows:
        msg = f"{run_dir} has no tuned folds (model/<fold>/best_params.json)"
        raise FileNotFoundError(msg)
    table = pd.DataFrame(rows)
    table["hidden"] = table["hidden"].map(lambda h: "x".join(str(u) for u in h))
    return table


def select_fixed_params(run_dir: Path) -> dict[str, Any]:
    """Return the fold winner with the lowest inner score as ``[model.params]``."""
    winners = fold_winners(run_dir)
    best_fold = winners.loc[winners["best_inner_score"].idxmin(), "fold"]
    params = json.loads((run_dir / "model" / str(best_fold) / "best_params.json").read_text())
    log.info(
        "Fixed BB-NN configuration from {} (inner score {:.4g}): {}",
        best_fold,
        winners["best_inner_score"].min(),
        {k: v for k, v in params.items() if k not in _RUN_FIELDS},
    )
    return {k: v for k, v in params.items() if k not in _RUN_FIELDS}


def write_fixed_config(run_dir: Path, name: str, out: Path, folds_csv: Path) -> Path:
    """``nnxs select-params``: write the fixed configuration and the per-fold winners.

    The new config is the tuned run's config with ``[model.params]`` replaced by the
    selected parameters (keeping ``drop_groups`` if any) and the given name.
    """
    from nn_nuclear_xs.models.run_record import (  # noqa: PLC0415 - avoids an import cycle
        dump_toml,
        load_run_config,
    )

    config = load_run_config(run_dir / "config.toml")
    tuned = {k: v for k, v in config.model.params.items() if k == "drop_groups"}
    params = {**select_fixed_params(run_dir), **tuned}
    fixed = replace(config, name=name, model=replace(config.model, params=params))
    header = (
        f"# {name}: corrected BB-NN with fixed hyper-parameters, selected by `nnxs "
        f"select-params` from the\n# nested-tuning run {run_dir.name} (the outer-fold "
        f"winner with the best inner score;\n# per-fold winners in {folds_csv}).\n"
        f"# Run: uv run nnxs train configs/{name}.toml --seeds 1,2,3,4,5 "
        "[--scheme element_out|experiment_out]\n"
    )
    out.write_text(header + dump_toml(fixed), encoding="utf-8")
    folds_csv.parent.mkdir(parents=True, exist_ok=True)
    fold_winners(run_dir).to_csv(folds_csv, index=False)
    log.info("Wrote {} and {}", out, folds_csv)
    return out
