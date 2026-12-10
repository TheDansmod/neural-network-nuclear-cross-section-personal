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

"""Data pipeline steps: fetch -> build -> validate.

* fetch:    pinned downloads into ``data/raw`` (verified against ``data/sources.lock.json``)
* build:    raw -> ``data/interim`` -> ``data/processed`` (+ reports)
* validate: independent cross-check of the extracted EXFOR data

Each step and each sub-step is wrapped in :func:`log_stage`, so at INFO level the log
shows what is being done, how long it took and how many rows came out; DEBUG adds table
summaries and the per-source details logged by the modules that are called.
"""

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import LANTHANIDES_Z, DataConfig
from nn_nuclear_xs.config.talys import TalysConfig
from nn_nuclear_xs.datasets.photoneutron import GammaNDataset, build_gamma_n_dataset
from nn_nuclear_xs.datasets.schemas import bbnn_table_schema, gamma_n_points_schema
from nn_nuclear_xs.datasets.validation import cross_check_exfortables
from nn_nuclear_xs.features.bbnn import EnergyDependentSources, add_point_features, feature_columns
from nn_nuclear_xs.features.nuclides import NuclideSources, build_nuclide_table, mass_table
from nn_nuclear_xs.physics.level_density import LevelDensityTable
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.sources import ripl
from nn_nuclear_xs.sources.download import LockFile
from nn_nuclear_xs.sources.exfor_json import (
    fetch_exfor_json,
    reaction_census,
    read_exfor_photoneutron,
)
from nn_nuclear_xs.utils.logging_helpers import format_count, log_df_summary, log_stage

# EXFOR values carry ~4 significant digits
CROSS_CHECK_REL_TOLERANCE = 1e-3


def fetch(config: DataConfig) -> None:
    """Download every external input at its pinned version.

    Every file is checked against its SHA-256 in the lock file; a mismatch raises
    instead of silently using changed data. The lock file is saved even when a download
    fails, so checksums recorded for new files are not lost.
    """
    with log_stage("fetch"):
        lock = LockFile(config.paths.lock_file)
        log.info("Lock file {} holds {} checksums", config.paths.lock_file, len(lock.entries))
        try:
            with log_stage("fetch.exfor_json"):
                fetch_exfor_json(config)
            with log_stage("fetch.ripl4"):
                ripl.fetch_ripl4(config, lock)
            with log_stage("fetch.vendored"):
                ripl.verify_vendored(config, lock)
        finally:
            lock.save()
        log.success("All sources fetched into {} and verified against the lock", config.paths.raw)


def _write(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` as CSV or Parquet (chosen by the file suffix), without the index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)
    log.info("Wrote {} ({} rows x {} columns)", path, format_count(len(frame)), frame.shape[1])


def _git_revision() -> str:
    """Commit hash of the working tree, recorded in the manifest ("unknown" without git).

    The read-only ``rev-parse`` trusts the current directory for this call only
    (``safe.directory``), so a checkout on a file system that reports another owner (NTFS
    mounts: git's "dubious ownership") still records its revision (independent review, issue 9).
    """
    git = shutil.which("git")
    if git is None:
        return "unknown"
    try:
        return subprocess.run(  # noqa: S603 - fixed arguments
            [git, "-c", f"safe.directory={Path.cwd().resolve()}", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        log.warning("Could not determine the git revision; manifest records 'unknown'")
        return "unknown"


def _level_density_tables(config: DataConfig) -> dict[Nuclide, LevelDensityTable]:
    """Microscopic level-density tables of every nucleus with Z in scope (one file per Z)."""
    tables: dict[Nuclide, LevelDensityTable] = {}
    for z in range(config.scope.z_min, config.scope.z_max + 1):
        tables.update(ripl.load_level_density_tables(config, z))
    log.info(
        "Loaded microscopic level densities for {} nuclei (Z = {}-{})",
        len(tables),
        config.scope.z_min,
        config.scope.z_max,
    )
    return tables


@dataclass(frozen=True)
class _NuclideStage:
    """Outputs of ``build.nuclides`` needed by later stages."""

    table: pd.DataFrame  # per-nuclide properties (targets and residuals)
    targets: frozenset[Nuclide]  # measured or stable targets (the prediction candidates)
    ld_tables: dict[Nuclide, LevelDensityTable]


def _build_exfor(config: DataConfig) -> pd.DataFrame:
    """Stage ``build.exfor``: every photoneutron point of exfor_json, plus the census."""
    paths = config.paths
    raw_points = read_exfor_photoneutron(config)
    log_df_summary(raw_points, "raw EXFOR points", key_columns=("z", "energy_mev", "sigma_mb"))
    _write(raw_points, paths.interim / "exfor_photoneutron_points.parquet")
    _write(reaction_census(config), paths.interim / "exfor_reaction_census.parquet")
    return raw_points


def _build_nuclides(config: DataConfig, raw_points: pd.DataFrame) -> _NuclideStage:
    """Stage ``build.nuclides``: properties of every target and its (gamma,n) residual.

    Targets are all nuclei with extracted EXFOR points (before selection) plus every
    stable nucleus in scope (candidates for prediction). The residual A-1 of each target
    is added because the BB-NN features describe both nuclei.
    """
    masses = mass_table(ripl.load_ame2020(config))
    abundances = ripl.load_abundances(config)
    stable = abundances[
        (abundances["z"].between(config.scope.z_min, config.scope.z_max))
        & (abundances["abundance"] > 0)
    ]
    measured_raw = {
        Nuclide(int(z), int(a))
        for z, a in raw_points[["z", "a"]].drop_duplicates().itertuples(index=False)
    }
    stable_set = {Nuclide(int(z), int(a)) for z, a in stable[["z", "a"]].itertuples(index=False)}
    targets = measured_raw | stable_set
    nuclides = targets | {t.gamma_n_residual() for t in targets}
    log.info(
        "Targets: {} with EXFOR points, {} stable, {} in total; "
        "{} nuclides including the (gamma,n) residuals",
        len(measured_raw),
        len(stable_set),
        len(targets),
        len(nuclides),
    )

    ld_tables = _level_density_tables(config)
    sources = NuclideSources(
        masses=masses,
        frdm=ripl.load_frdm2012(config),
        deflib=ripl.load_deflib_deformations(config),
        abundances=abundances,
        ld_tables=ld_tables,
        egsm=ripl.load_egsm_ripl4(config),
        bsfg=ripl.load_ripl3_bsfg(config),
        ct=ripl.load_ripl3_ct(config),
    )
    table = build_nuclide_table(nuclides, sources)
    log_df_summary(table, "nuclide table", key_columns=("z", "a", "s_n", "beta2_deflib"))
    _write(table, config.paths.interim / "nuclides.parquet")
    return _NuclideStage(table=table, targets=frozenset(targets), ld_tables=ld_tables)


def _build_selection(
    config: DataConfig, raw_points: pd.DataFrame, nuclide_table: pd.DataFrame
) -> tuple[GammaNDataset, pd.DataFrame]:
    """Stage ``build.selection``: selection, consistency checks, normalisation, schema."""
    result = build_gamma_n_dataset(raw_points, nuclide_table[["z", "a", "s_n", "s_2n"]], config)
    gamma_n = gamma_n_points_schema(config).validate(result.points)
    log.success(
        "Schema of the (gamma,n) points holds: no point below S_n, yields only below S_2n, "
        "no exact duplicates ({} rows)",
        format_count(len(gamma_n)),
    )
    _write(result.all_points, config.paths.interim / "gamma_n_all_points_with_reasons.parquet")
    _write(gamma_n, config.paths.processed / "gamma_n_points.parquet")
    return result, gamma_n


def _build_features(
    config: DataConfig, gamma_n: pd.DataFrame, nuclides: _NuclideStage
) -> pd.DataFrame:
    """Stage ``build.features``: the BB-NN point table and the list of prediction targets.

    Returns the target list (one row per target, with ``has_gamma_n_data`` and
    ``is_lanthanide``).
    """
    zs = range(config.scope.z_min, config.scope.z_max + 1)
    energy_sources = EnergyDependentSources(
        d1m=ripl.load_d1m_psf(config, zs), ld_tables=nuclides.ld_tables
    )
    bbnn = add_point_features(gamma_n, nuclides.table, energy_sources)
    cols = feature_columns(include_fitted_ld=False)
    bbnn_table_schema(cols).validate(bbnn)
    log.success(
        "Schema of the BB-NN table holds: all {} data-independent features finite for {} points",
        len(cols),
        format_count(len(bbnn)),
    )
    _write(bbnn, config.paths.processed / "bbnn_points.parquet")

    measured = set(map(tuple, gamma_n[["z", "a"]].drop_duplicates().to_numpy()))
    table = nuclides.table
    target_list = table[
        table.apply(lambda r: Nuclide(int(r.z), int(r.a)) in nuclides.targets, axis=1)
    ].copy()
    target_list["has_gamma_n_data"] = [
        (z, a) in measured for z, a in target_list[["z", "a"]].to_numpy()
    ]
    target_list["is_lanthanide"] = target_list["z"].between(*LANTHANIDES_Z)
    unmeasured = target_list[target_list["is_lanthanide"] & ~target_list["has_gamma_n_data"]]
    log.info(
        "Prediction targets: {} nuclei, {} with usable (gamma,n) data; "
        "{} lanthanides without usable data: {}",
        len(target_list),
        int(target_list["has_gamma_n_data"].sum()),
        len(unmeasured),
        ", ".join(Nuclide(int(z), int(a)).label for z, a in unmeasured[["z", "a"]].to_numpy()),
    )
    _write(target_list, config.paths.processed / "targets.parquet")
    return target_list


def _build_reports(
    config: DataConfig, result: GammaNDataset, gamma_n: pd.DataFrame, target_list: pd.DataFrame
) -> dict[str, int]:
    """Stage ``build.reports``: CSV reports and ``manifest.json``; returns the counts."""
    paths = config.paths
    reports = paths.reports
    reasons = result.all_points.assign(
        drop_reason=result.all_points["drop_reason"].replace("", "kept")
    )
    _write(
        reasons.groupby(["drop_reason", "quantity"]).agg(n_points=("row", "size")).reset_index(),
        reports / "drop_reasons.csv",
    )
    _write(result.datasets, reports / "datasets.csv")
    _write(result.normalisation.group_factors, reports / "normalisation_groups.csv")
    _write(result.normalisation.dataset_ratios, reports / "normalisation_ratios.csv")
    coverage = target_list[["z", "a", "abundance_pct", "has_gamma_n_data", "is_lanthanide"]]
    _write(coverage, reports / "target_coverage.csv")

    measured = set(map(tuple, gamma_n[["z", "a"]].drop_duplicates().to_numpy()))
    counts = {
        "points_kept": len(gamma_n),
        "datasets_kept": int(gamma_n["dataset_id"].nunique()),
        "targets_with_data": len(measured),
        "lanthanide_targets_with_data": int(
            sum(LANTHANIDES_Z[0] <= z <= LANTHANIDES_Z[1] for z, _ in measured)
        ),
    }
    manifest = {
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_git_revision": _git_revision(),
        "config": json.loads(json.dumps(asdict(config), default=str)),
        "source_checksums": LockFile(paths.lock_file).entries,
        "counts": counts,
    }
    manifest_path = paths.processed / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote {} (code revision {})", manifest_path, manifest["code_git_revision"])
    return counts


def build(config: DataConfig) -> None:
    """Build the interim and processed tables from the fetched raw data.

    Stages (each logged with start, end and elapsed time):

    1. ``build.exfor``: parse every photoneutron point from exfor_json, and the census of
       all photonuclear reactions in scope (with the reason each rejected one is not used);
    2. ``build.nuclides``: per-nuclide properties for every target and its (gamma,n)
       residual (thresholds, deformations, GDR systematics, level densities);
    3. ``build.selection``: selection, physical-consistency checks and normalisation of
       the (gamma,n) points (every dropped point keeps its reason);
    4. ``build.features``: the point-wise BB-NN table and the list of prediction targets;
    5. ``build.reports``: CSV reports and ``manifest.json``.

    The pandera schemas are checked before the tables are written: a violated physical
    invariant stops the build.
    """
    with log_stage("build"):
        with log_stage("build.exfor"):
            raw_points = _build_exfor(config)
        with log_stage("build.nuclides"):
            nuclides = _build_nuclides(config, raw_points)
        with log_stage("build.selection"):
            result, gamma_n = _build_selection(config, raw_points, nuclides.table)
        with log_stage("build.features"):
            target_list = _build_features(config, gamma_n, nuclides)
        with log_stage("build.reports"):
            counts = _build_reports(config, result, gamma_n, target_list)
        log.info("Build complete: {}", counts)


def validate(config: DataConfig) -> None:
    """Cross-check the kept EXFOR points against exfortables_py.

    A data set passes when every one of our points is found in the IAEA table at the
    same energy with a cross section equal within ``CROSS_CHECK_REL_TOLERANCE``. Data
    sets that fail are listed at WARNING level; the report is written either way.
    """
    with log_stage("validate"):
        points = pd.read_parquet(config.paths.processed / "gamma_n_points.parquet")
        lock = LockFile(config.paths.lock_file)
        try:
            report = cross_check_exfortables(points, config, lock)
        finally:
            lock.save()
        _write(report, config.paths.reports / "exfortables_cross_check.csv")
        bad = report[
            (report["max_rel_diff"] > CROSS_CHECK_REL_TOLERANCE)
            | (report["n_matched"] < report["n_ours"])
        ]
        for row in bad.to_dict("records"):
            log.warning(
                "Cross-check difference in {}: {} of {} points matched, max relative "
                "difference {:.2e}",
                row["dataset_id"],
                row["n_matched"],
                row["n_ours"],
                row["max_rel_diff"],
            )
        if bad.empty:
            log.success(
                "Cross-check: all {} data sets shared with exfortables_py agree "
                "(largest relative difference {:.2e}, tolerance {:.0e})",
                len(report),
                float(report["max_rel_diff"].max()) if len(report) else 0.0,
                CROSS_CHECK_REL_TOLERANCE,
            )
        else:
            log.warning(
                "Cross-check: {} data sets compared, {} with differences", len(report), len(bad)
            )


# --------------------------------------------------------------------------------------
# TALYS (plan Phase 1)
# --------------------------------------------------------------------------------------


class TalysRunsNotOkError(RuntimeError):
    """Some TALYS runs failed or are missing (details in ``run_status.csv``)."""


def talys_run(  # noqa: PLR0913 - keyword-only options of one CLI command
    talys: TalysConfig,
    root: Path,
    *,
    executable: str | None,
    jobs: int | None,
    variants: list[str] | None,
    force: bool,
) -> None:
    """Run TALYS for the decks below ``root`` (optionally only some variants), then check.

    Runs that are already complete for the current deck are skipped, so an interrupted
    run can simply be started again.
    """
    from nn_nuclear_xs.sources.talys import find_run_dirs, run_talys  # noqa: PLC0415

    with log_stage("talys-run"):
        binary = talys.resolve_executable(executable)
        dirs = find_run_dirs(root)
        if variants:
            dirs = [d for d in dirs if d.parent.name in set(variants)]
        if not dirs:
            msg = f"No TALYS decks below {root}; run `nnxs talys-inputs` first"
            raise FileNotFoundError(msg)
        run_talys(dirs, binary, jobs=jobs or talys.jobs, force=force)
        talys_check(talys, root)


def talys_check(talys: TalysConfig, root: Path) -> pd.DataFrame:
    """Check every run below ``root``; raise when any is not ok (exit status 1 in the CLI)."""
    from nn_nuclear_xs.sources.talys_results import check_runs  # noqa: PLC0415

    with log_stage("talys-check"):
        status = check_runs(root, talys.expected_version)
        bad = status[status["status"] != "ok"]
        if not bad.empty:
            for row in bad.head(20).to_dict("records"):
                log.error(
                    "{}/{}: {} ({})", row["variant"], row["nuclide"], row["status"], row["reason"]
                )
            msg = (
                f"{len(bad)} of {len(status)} TALYS runs are not ok; see {root / 'run_status.csv'}"
            )
            raise TalysRunsNotOkError(msg)
        return status


def talys_parse(
    config: DataConfig, talys: TalysConfig, root: Path, *, allow_incomplete: bool
) -> None:
    """Parse the ok runs into ``data/processed/talys/``, check physics, report LD sensitivity.

    Without ``allow_incomplete`` every run must be ok (otherwise nothing is parsed).
    """
    from nn_nuclear_xs.sources.talys_results import (  # noqa: PLC0415
        check_runs,
        ld_sensitivity,
        mark_known_exceptions,
        parse_runs,
        physics_checks,
    )

    with log_stage("talys-parse"):
        status = check_runs(root, talys.expected_version)
        n_bad = int((status["status"] != "ok").sum())
        if n_bad and not allow_incomplete:
            msg = f"{n_bad} TALYS runs are not ok; fix them or pass --allow-incomplete"
            raise TalysRunsNotOkError(msg)
        out_dir = config.paths.processed / "talys"
        parsed = parse_runs(root, status, out_dir)
        targets = pd.read_parquet(config.paths.processed / "targets.parquet")
        problems = mark_known_exceptions(physics_checks(parsed.xs, parsed.runs, targets))
        _write(problems, out_dir / "talys_physics_problems.csv")
        _write(
            ld_sensitivity(parsed.xs, targets), config.paths.reports / "talys_ld_sensitivity.csv"
        )
        known = int(problems["known_exception"].sum())
        if known:
            log.info("{} failed physics checks are documented exceptions (plan D18)", known)
        unexpected = problems[~problems["known_exception"]]
        if not unexpected.empty:
            msg = (
                f"{len(unexpected)} TALYS physics checks failed (not documented exceptions); "
                "see talys_physics_problems.csv"
            )
            raise RuntimeError(msg)


# --------------------------------------------------------------------------------------
# Modelling infrastructure (plan Phase 2)
# --------------------------------------------------------------------------------------

LEAKAGE_SCHEMES = ("nucleus_kfold", "element_out", "experiment_out")


def normalisation_check(config: DataConfig, *, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Recompute the facility factors without each fold's test nuclei (plan 2.2, T2.7).

    Writes ``reports/normalisation_fold_leakage.csv`` (one row per scheme, fold and
    group) and returns it. Raises if the recomputation does not first reproduce the
    build's own factors exactly.
    """
    from nn_nuclear_xs.models.data import build_training_table, load_points  # noqa: PLC0415
    from nn_nuclear_xs.models.normalisation_check import (  # noqa: PLC0415
        fold_normalisation_report,
        reproduces_build,
    )
    from nn_nuclear_xs.models.splits import make_folds  # noqa: PLC0415

    with log_stage("normalisation-check"):
        table = build_training_table(load_points(config), feature_set="core", point_filter="all")
        stored = pd.read_csv(config.paths.reports / "normalisation_groups.csv")
        if not reproduces_build(table.frame, stored, config):
            msg = "recomputed normalisation factors differ from normalisation_groups.csv"
            raise RuntimeError(msg)
        log.success("Recomputed factors reproduce normalisation_groups.csv exactly")
        reports = [
            fold_normalisation_report(
                table.frame, make_folds(table.frame, scheme, k=k, seed=seed), config
            ).assign(scheme=scheme)
            for scheme in LEAKAGE_SCHEMES
        ]
        report = pd.concat(reports, ignore_index=True)
        _write(report, config.paths.reports / "normalisation_fold_leakage.csv")
        flagged = report[report["flagged"]]
        if flagged.empty:
            log.success("No fold changes an applied normalisation factor beyond the thresholds")
        else:
            log.warning(
                "{} (scheme, fold, group) pairs exceed the thresholds: use "
                "fold_normalisation = true in run configs",
                len(flagged),
            )
        return report
