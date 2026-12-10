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

"""Command-line interface: ``uv run nnxs [logging options] <command> [options]``.

Commands:

* ``fetch``         download all external inputs at their pinned versions
* ``build``         build interim/processed tables and reports from the raw data
* ``validate``      cross-check the extracted EXFOR data against exfortables_py
* ``all``           fetch, build and validate
* ``talys-inputs``  write TALYS input decks (all variants, all targets)
* ``talys-run``     run TALYS on the decks (parallel, resumable), then check them
* ``talys-check``   check every TALYS run (TALYS exits 0 even after an error)
* ``talys-parse``   parse the runs into data/processed/talys/, check their physics
* ``normalisation-check``  does the facility normalisation leak held-out nuclei?
* ``train``         cross-validate a model configuration (configs/*.toml) into runs/
* ``evaluate``      recompute the metrics and plots of a run directory
* ``select-params`` turn a nested-tuning run into a fixed configuration
* ``report``        compare runs (seeds, paired tests) into a Markdown report
* ``uq-report``     Phase 4 calibration report (reports/uq_calibration.md) from runs/
* ``export-base``   export the Phase 4 ensemble's predictions as a Phase 5 base
* ``phase5-report`` Phase 5 model comparison and LD study (reports/model_comparison.md)
* ``predict``       predict sigma(gamma,n) on an energy grid with trained models
* ``misc``          run the exploration scratchpad

Logging options (accepted before or after the command; see ``docs/logging.md``):

* ``--log-level LEVEL`` or ``-v``/``-vv``/``-q``/``-qq``: terminal verbosity
  (default INFO; ``-v`` DEBUG, ``-vv`` TRACE, ``-q`` WARNING, ``-qq`` ERROR);
* ``--log-file-level LEVEL``: level of ``logs/nn_nuclear_xs.log`` (default DEBUG);
* ``--log-filter mod=LEVEL,...``: per-module levels, e.g.
  ``nn_nuclear_xs.physics=WARNING``;
* ``--log-json``: also write ``logs/nn_nuclear_xs.jsonl``;
* ``--log-dir DIR``: directory of the log files.

The same settings can come from ``NNXS_LOG_*`` environment variables; command-line
options win. Exit status: 0 on success, 1 when the command fails, 2 for invalid usage.
"""

import argparse
import os
import platform
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from loguru import logger as log

from nn_nuclear_xs.config.app_config import cfg
from nn_nuclear_xs.config.logs import (
    LOG_LEVELS,
    LogConfig,
    LogConfigError,
    level_from_verbosity,
    log_config_from_env,
    normalise_level,
    parse_module_levels,
)
from nn_nuclear_xs.utils.logger_setup import setup_logging
from nn_nuclear_xs.utils.logging_helpers import log_stage

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2


def _level_argument(value: str) -> str:
    """Parse a level name for argparse: case-insensitive, with a clear error message."""
    try:
        return normalise_level(value)
    except LogConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _logging_options(*, for_subcommand: bool) -> argparse.ArgumentParser:
    """Parent parser holding the logging options.

    It is attached to the main parser *and* to every sub-command, so both
    ``nnxs -v build`` and ``nnxs build -v`` work. On the sub-commands the defaults are
    ``SUPPRESS``: an option not given after the command does not overwrite one given
    before it.
    """
    default: object = argparse.SUPPRESS if for_subcommand else None
    parser = argparse.ArgumentParser(add_help=False)
    group = parser.add_argument_group("logging")
    verbosity = group.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--log-level",
        type=_level_argument,
        default=default,
        metavar="LEVEL",
        help=f"terminal log level: {', '.join(LOG_LEVELS)} (default INFO)",
    )
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=argparse.SUPPRESS if for_subcommand else 0,
        help="more detail: -v DEBUG, -vv TRACE",
    )
    verbosity.add_argument(
        "-q",
        "--quiet",
        action="count",
        default=argparse.SUPPRESS if for_subcommand else 0,
        help="less detail: -q WARNING, -qq ERROR",
    )
    group.add_argument(
        "--log-file-level",
        type=_level_argument,
        default=default,
        metavar="LEVEL",
        help="level of the log file (default DEBUG)",
    )
    group.add_argument(
        "--log-filter",
        default=default,
        metavar="MOD=LEVEL,...",
        help="per-module levels, e.g. nn_nuclear_xs.physics=WARNING",
    )
    group.add_argument(
        "--log-json",
        action="store_true",
        default=argparse.SUPPRESS if for_subcommand else False,
        help="also write a JSON-lines log file",
    )
    group.add_argument("--log-dir", default=default, metavar="DIR", help="log directory")
    return parser


def _int_list(value: str) -> list[int]:
    """Parse "1,2,3" into [1, 2, 3]."""
    try:
        return [int(v) for v in value.split(",") if v.strip()]
    except ValueError as exc:
        msg = f"expected comma-separated integers, got {value!r}"
        raise argparse.ArgumentTypeError(msg) from exc


def _shard(value: str) -> tuple[int, int]:
    """Parse "I/N" for ``train --shard``."""
    from nn_nuclear_xs.models.training import parse_shard  # noqa: PLC0415

    try:
        return parse_shard(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _name_list(value: str) -> list[str]:
    """Parse "a,b,c" into ["a", "b", "c"] and check each is a TALYS variant name."""
    from nn_nuclear_xs.sources.talys import VARIANTS_BY_NAME  # noqa: PLC0415

    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in VARIANTS_BY_NAME]
    if unknown:
        msg = f"unknown variant(s) {unknown}; known: {', '.join(VARIANTS_BY_NAME)}"
        raise argparse.ArgumentTypeError(msg)
    return names


def _parser() -> argparse.ArgumentParser:  # noqa: PLR0915 - one flat list of sub-commands
    parser = argparse.ArgumentParser(
        prog="nnxs",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[_logging_options(for_subcommand=False)],
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = [_logging_options(for_subcommand=True)]
    sub.add_parser(
        "fetch", parents=common, help="download all external inputs at their pinned versions"
    )
    sub.add_parser(
        "build", parents=common, help="build interim/processed tables and reports from raw data"
    )
    sub.add_parser(
        "validate", parents=common, help="cross-check extracted EXFOR data against exfortables_py"
    )
    sub.add_parser("all", parents=common, help="fetch, build and validate")
    runs_dir = str(cfg.talys.runs_dir)
    talys = sub.add_parser(
        "talys-inputs", parents=common, help="write TALYS input decks for the target nuclei"
    )
    talys.add_argument("--out", default=runs_dir, help=f"run directory (default {runs_dir})")
    talys.add_argument("--lanthanides-only", action="store_true", help="only 57 <= Z <= 71")
    talys.add_argument("--variants", type=_name_list, help="comma-separated variant names")
    run = sub.add_parser("talys-run", parents=common, help="run TALYS on the decks, then check")
    run.add_argument("--root", default=runs_dir, help=f"run directory (default {runs_dir})")
    run.add_argument("--talys", help="TALYS executable (default: $NNXS_TALYS)")
    run.add_argument("--jobs", type=int, help=f"parallel runs (default {cfg.talys.jobs})")
    run.add_argument("--variants", type=_name_list, help="only these variants")
    run.add_argument("--force", action="store_true", help="re-run complete runs too")
    check = sub.add_parser("talys-check", parents=common, help="check every TALYS run")
    check.add_argument("--root", default=runs_dir, help=f"run directory (default {runs_dir})")
    parse = sub.add_parser(
        "talys-parse", parents=common, help="parse TALYS runs into data/processed/talys"
    )
    parse.add_argument("--root", default=runs_dir, help=f"run directory (default {runs_dir})")
    parse.add_argument(
        "--allow-incomplete", action="store_true", help="parse the ok runs even if some are not"
    )
    norm = sub.add_parser(
        "normalisation-check", parents=common, help="fold-wise normalisation leakage report"
    )
    norm.add_argument("--k", type=int, default=5, help="folds of the nucleus k-fold scheme")
    norm.add_argument("--seed", type=int, default=0, help="seed of the nucleus k-fold scheme")
    train = sub.add_parser("train", parents=common, help="cross-validate a run configuration")
    train.add_argument("config", type=Path, help="run configuration (TOML), e.g. configs/*.toml")
    train.add_argument("--runs", type=Path, default=Path("runs"), help="runs directory")
    train.add_argument(
        "--seeds", type=_int_list, help="comma-separated seeds: one run per seed (e.g. 1,2,3,4,5)"
    )
    train.add_argument(
        "--jobs", type=int, default=1, help="folds in parallel processes (results unchanged)"
    )
    train.add_argument(
        "--scheme",
        help="override [split] scheme (nucleus_kfold, element_out, experiment_out, thesis)",
    )
    train.add_argument(
        "--shard",
        type=_shard,
        metavar="I/N",
        help="fit only every N-th fold starting at I (0-based); combine with merge-shards",
    )
    merge = sub.add_parser(
        "merge-shards", parents=common, help="merge shard runs (train --shard) into runs"
    )
    merge.add_argument("shards", type=Path, help="directory holding shard runs (any depth)")
    merge.add_argument("--runs", type=Path, default=Path("runs"), help="runs directory")
    merge.add_argument(
        "--partial", action="store_true", help="merge complete groups even if others are not"
    )
    select = sub.add_parser(
        "select-params", parents=common, help="fixed configuration from a tuned run"
    )
    select.add_argument("run_dir", type=Path, help="a tuned BB-NN run directory")
    select.add_argument("--name", default="bbnn_core", help="name of the new configuration")
    select.add_argument("--out", type=Path, default=Path("configs/bbnn_core.toml"))
    select.add_argument("--folds-csv", type=Path, default=Path("reports/bbnn_tuning_folds.csv"))
    report = sub.add_parser("report", parents=common, help="compare runs into a report")
    report.add_argument(
        "spec", type=Path, help="report specification (TOML), e.g. configs/reports/*"
    )
    uq = sub.add_parser("uq-report", parents=common, help="Phase 4 calibration report")
    uq.add_argument("--runs", type=Path, default=Path("runs"), help="runs directory")
    uq.add_argument("--out", type=Path, default=Path("reports/uq_calibration.md"))
    export = sub.add_parser(
        "export-base", parents=common, help="export an ensemble's predictions as a Phase 5 base"
    )
    export.add_argument("--runs", type=Path, default=Path("runs"), help="runs directory")
    export.add_argument("--name", default="bbnn_ensemble", help="run name (default bbnn_ensemble)")
    export.add_argument(
        "--out", type=Path, default=Path("data/processed/phase5/bbnn_ensemble_base.parquet")
    )
    p5 = sub.add_parser(
        "phase5-report", parents=common, help="Phase 5 model comparison and LD-model study"
    )
    p5.add_argument("--runs", type=Path, default=Path("runs"), help="runs directory")
    p5.add_argument("--out", type=Path, default=Path("reports/model_comparison.md"))
    p5.add_argument("--n-boot", type=int, default=10_000, help="bootstrap resamples")
    predict = sub.add_parser(
        "predict", parents=common, help="predict on an energy grid (final models, plan 3.2)"
    )
    predict.add_argument("config", type=Path, help="run configuration of the final model")
    predict.add_argument(
        "--seeds", type=_int_list, default=[1, 2, 3, 4, 5], help="ensemble seeds (default 1-5)"
    )
    predict.add_argument("--out", type=Path, default=Path("predictions"), help="output directory")
    predict.add_argument("--jobs", type=int, default=1, help="ensemble members in parallel")
    evaluate = sub.add_parser("evaluate", parents=common, help="re-evaluate a run directory")
    evaluate.add_argument("run_dir", type=Path, help="a directory under runs/")
    sub.add_parser("misc", parents=common, help="run exploration.misc.miscellaneous_function")
    return parser


def resolve_log_config(
    args: argparse.Namespace, base: LogConfig, env: Mapping[str, str] | None = None
) -> LogConfig:
    """Combine defaults, environment variables and command-line options (CLI wins).

    ``-v``/``-q`` step from the level that applies without them (environment or
    default), so ``NNXS_LOG_LEVEL=WARNING nnxs -v build`` logs at INFO.
    """
    config = log_config_from_env(base, env)
    console_level: str | None = args.log_level
    if console_level is None and (args.verbose or args.quiet):
        console_level = level_from_verbosity(args.verbose, args.quiet, config.console_level)
    return config.with_overrides(
        console_level=console_level,
        file_level=args.log_file_level,
        json=True if args.log_json else None,
        module_levels=parse_module_levels(args.log_filter) if args.log_filter else None,
        log_dir=Path(args.log_dir) if args.log_dir else None,
    )


def _package_version() -> str:
    try:
        return version("nn-nuclear-xs")
    except PackageNotFoundError:  # running from a source tree without installation
        return "unknown"


def _run_data(args: argparse.Namespace) -> None:
    """Run a data command: fetch, build, validate or all."""
    from nn_nuclear_xs import pipeline  # noqa: PLC0415

    if args.command in {"fetch", "all"}:
        pipeline.fetch(cfg.data)
    if args.command in {"build", "all"}:
        pipeline.build(cfg.data)
    if args.command in {"validate", "all"}:
        pipeline.validate(cfg.data)


def _run_talys(args: argparse.Namespace) -> None:
    """Run a TALYS command: talys-inputs, talys-run, talys-check or talys-parse."""
    from nn_nuclear_xs import pipeline  # noqa: PLC0415
    from nn_nuclear_xs.sources.talys import write_talys_inputs  # noqa: PLC0415

    if args.command == "talys-inputs":
        with log_stage("talys-inputs"):
            write_talys_inputs(
                cfg.data,
                cfg.talys,
                args.out,
                variants=args.variants,
                lanthanides_only=args.lanthanides_only,
            )
    elif args.command == "talys-run":
        pipeline.talys_run(
            cfg.talys,
            Path(args.root),
            executable=args.talys,
            jobs=args.jobs,
            variants=args.variants,
            force=args.force,
        )
    elif args.command == "talys-check":
        pipeline.talys_check(cfg.talys, Path(args.root))
    elif args.command == "talys-parse":
        pipeline.talys_parse(
            cfg.data, cfg.talys, Path(args.root), allow_incomplete=args.allow_incomplete
        )


def _run_models(args: argparse.Namespace) -> None:  # noqa: C901 - one branch per command
    """Run a modelling command (normalisation-check ... predict)."""
    from nn_nuclear_xs import pipeline  # noqa: PLC0415
    from nn_nuclear_xs.models.training import evaluate, train_from_file  # noqa: PLC0415

    if args.command == "normalisation-check":
        pipeline.normalisation_check(cfg.data, k=args.k, seed=args.seed)
    elif args.command == "train":
        train_from_file(
            args.config,
            cfg.data,
            args.runs,
            seeds=args.seeds,
            jobs=args.jobs,
            scheme=args.scheme,
            shard=args.shard,
        )
    elif args.command == "merge-shards":
        from nn_nuclear_xs.models.shards import merge_shards  # noqa: PLC0415

        with log_stage("merge-shards"):
            merge_shards(args.shards, args.runs, partial=args.partial)
    elif args.command == "evaluate":
        evaluate(args.run_dir)
    elif args.command == "select-params":
        from nn_nuclear_xs.models.hpo import write_fixed_config  # noqa: PLC0415

        with log_stage("select-params"):
            write_fixed_config(args.run_dir, args.name, args.out, args.folds_csv)
    elif args.command == "report":
        from nn_nuclear_xs.evaluation.report import write_report  # noqa: PLC0415

        with log_stage("report"):
            write_report(args.spec)
    elif args.command == "uq-report":
        from nn_nuclear_xs.evaluation.uq_report import write_uq_report  # noqa: PLC0415

        with log_stage("uq-report"):
            write_uq_report(args.runs, args.out)
    elif args.command == "export-base":
        from nn_nuclear_xs.evaluation.report import RunIndex  # noqa: PLC0415
        from nn_nuclear_xs.models.residual import export_base_predictions  # noqa: PLC0415

        index = RunIndex.scan(args.runs)
        runs = {
            (scheme, seed): path
            for (name, scheme), by_seed in index.runs.items()
            if name == args.name
            for seed, path in by_seed.items()
        }
        with log_stage("export-base"):
            export_base_predictions(runs, args.out)
    elif args.command == "phase5-report":
        from nn_nuclear_xs.evaluation.phase5_report import write_phase5_report  # noqa: PLC0415

        with log_stage("phase5-report"):
            write_phase5_report(args.runs, args.out, n_boot=args.n_boot)
    elif args.command == "predict":
        from nn_nuclear_xs.models.predict import predict_from_file  # noqa: PLC0415

        predict_from_file(args.config, cfg.data, args.out, seeds=args.seeds, jobs=args.jobs)


def _run_misc(_args: argparse.Namespace) -> None:
    """Run the exploration scratchpad."""
    from nn_nuclear_xs.exploration.misc import miscellaneous_function  # noqa: PLC0415

    with log_stage("misc"):
        miscellaneous_function()


_DISPATCH = {
    **dict.fromkeys(("fetch", "build", "validate", "all"), _run_data),
    **dict.fromkeys(("talys-inputs", "talys-run", "talys-check", "talys-parse"), _run_talys),
    **dict.fromkeys(
        (
            "normalisation-check",
            "train",
            "merge-shards",
            "evaluate",
            "select-params",
            "report",
            "uq-report",
            "export-base",
            "phase5-report",
            "predict",
        ),
        _run_models,
    ),
    "misc": _run_misc,
}


def _run(args: argparse.Namespace) -> None:
    """Dispatch to the command's handler (modules imported lazily: ``--help`` stays fast)."""
    _DISPATCH[args.command](args)


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Run the requested command; returns the process exit code.

    The exit codes let scripts and CI check whether a run succeeded. ``env`` defaults
    to ``os.environ`` (tests pass a dict).
    """
    args = _parser().parse_args(argv)
    try:
        log_config = resolve_log_config(args, cfg.log_config, env)
    except LogConfigError as exc:
        # logging is not set up yet: report on stderr, like argparse does for bad usage
        print(f"nnxs: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    setup_logging(log_config)

    with log.contextualize(command=args.command):
        log.info("nnxs {} (nn-nuclear-xs {})", args.command, _package_version())
        log.debug(
            "Python {} on {}; working directory {}; arguments {}",
            platform.python_version(),
            platform.platform(),
            Path.cwd(),
            list(sys.argv[1:] if argv is None else argv),
        )
        log.debug("Process id {}", os.getpid())
        try:
            _run(args)
        except Exception:  # noqa: BLE001 - top-level handler: log the traceback, exit non-zero
            log.exception("Command {} failed", args.command)
            return EXIT_FAILURE
        log.info("Command {} completed", args.command)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
