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

"""Check, parse and physics-test TALYS photonuclear outputs.

**Why a checker is needed:** TALYS exits with status 0 even when it stops with
``TALYS-error`` (this is how all ld3/ld4/ld6 runs of 2026-11-29 failed unnoticed). A run
therefore counts as successful only when its ``talys.out`` has the expected version line,
no ``TALYS-error``, the closing "successful calculation" line, and the cross-section
files with one value per requested energy.

**Files read** (TALYS-2.2 "YANDF" format: a ``#``-commented YAML-like header, then a
data block; manual, Output chapter):

====================  ==========================================================
``xs100000.tot``      exclusive (gamma,n): one neutron, residual (Z, A-1)
``xs200000.tot``      exclusive (gamma,2n)
``xs110000.tot``      exclusive (gamma,np)
``xs000000.tot``      (gamma,gamma'): the photon re-emitted, target left excited
``nonelastic.tot``    non-elastic = photoabsorption sigma_abs (GDR + quasi-deuteron,
                      manual section 10.6) for incident photons
====================  ==========================================================

The six-digit code counts the outgoing (n, p, d, t, h, alpha). A file is absent when
its channel stays closed over the whole energy grid; its cross section is then 0.

**Outputs** of :func:`parse_runs` (in ``data/processed/talys/``):

* ``talys_xs.parquet``: one row per (variant, Z, A, E) with the cross sections in mb;
* ``talys_runs.parquet``: one row per run with thresholds, Q-values and key settings;
* ``talys_defaults.parquet``: the full "USER INPUT FILE + DEFAULTS" block of each run,
  i.e. the settings TALYS actually used (the manual is not always right about defaults);
* ``talys_manifest.json``: TALYS version and the SHA-256 of every parsed file.
"""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.physics.gdr import trk_sum_rule
from nn_nuclear_xs.physics.nuclide import ELEMENTS
from nn_nuclear_xs.sources.talys import (
    ENERGY_FILE,
    OUTPUT_FILE,
    RUN_RECORD_FILE,
    deck_digest,
    find_run_dirs,
)
from nn_nuclear_xs.utils.logging_helpers import format_count

# channel files parsed for every run: column name -> file
CHANNEL_FILES: dict[str, str] = {
    "xs_gn_mb": "xs100000.tot",
    "xs_g2n_mb": "xs200000.tot",
    "xs_gnp_mb": "xs110000.tot",
    "xs_gg_mb": "xs000000.tot",
    "xs_abs_mb": "nonelastic.tot",
}
REQUIRED_FILES: tuple[str, ...] = ("xs100000.tot", "nonelastic.tot")
SUCCESS_MARKER = "successful calculation"
ERROR_MARKER = "TALYS-error"
# range_integer_error (A1_error_handling_mod.f90:126-148) called without an `error`
# argument prints only "<variable> = <value>" and "Range: <min> <= <variable> <= <max>",
# then stops: no "TALYS-error" prefix and not even the version banner
RANGE_MARKER = "Range:"
WARNING_MARKER = "TALYS-warning"
DEFAULTS_START = "USER INPUT FILE + DEFAULTS"
SECTION_MARKER = "##########"
# keywords whose effective value is recorded per run (talys_runs.parquet)
KEY_SETTINGS: tuple[str, ...] = (
    "strength",
    "strengthM1",
    "psfglobal",
    "ldmodel",
    "ldmodelCN",
    "colenhance",
    "kvibmodel",
    "ldglobal",
    "gnorm",
    "legacy",
    "best",
)

# --------------------------------------------------------------------------------------
# low-level parsers
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class YandfTable:
    """A parsed YANDF file: flattened header and the data block."""

    header: dict[str, str]  # dotted keys, e.g. "reaction.Q-value [MeV]"
    data: pd.DataFrame


def parse_yandf(text: str) -> YandfTable:
    """Parse a TALYS YANDF file.

    Header lines look like ``#   key: value``; the indentation after ``#`` gives the
    nesting (a key without value opens a section). The first ``##`` line names the data
    columns and the second gives their units.
    """
    header: dict[str, str] = {}
    stack: list[tuple[int, str]] = []
    names: list[str] | None = None
    rows: list[list[float]] = []
    for line in text.splitlines():
        if line.startswith("##"):
            if names is None:
                names = line[2:].split()
            continue
        if line.startswith("#"):
            body = line[1:]
            indent = len(body) - len(body.lstrip(" "))
            key, sep, value = body.strip().partition(":")
            if not sep:
                continue
            while stack and stack[-1][0] >= indent:
                stack.pop()
            dotted = ".".join([k for _, k in stack] + [key.strip()])
            if value.strip():
                header[dotted] = value.strip()
            else:
                stack.append((indent, key.strip()))
            continue
        if line.strip():
            rows.append([float(x) for x in line.split()])
    if names is None:
        msg = "YANDF file without a '##' column line"
        raise ValueError(msg)
    width = len(rows[0]) if rows else len(names)
    data = pd.DataFrame(rows, columns=names[:width]) if rows else pd.DataFrame(columns=names)
    return YandfTable(header=header, data=data)


@dataclass(frozen=True)
class TalysOutput:
    """What is read from ``talys.out``."""

    version: str  # e.g. "TALYS-2.2 (Version: December 18, 2025)"
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    successful: bool
    defaults: tuple[str, ...]  # the lines of the "USER INPUT FILE + DEFAULTS" block


def parse_talys_out(text: str) -> TalysOutput:
    """Version, error/warning lines, success flag and the effective-settings block."""
    lines = text.splitlines()
    version = next((ln.strip() for ln in lines if ln.strip().startswith("TALYS-2")), "")
    errors = tuple(ln.strip() for ln in lines if ERROR_MARKER in ln)
    range_errors = tuple(
        # Fortran pads the numbers; collapse the spaces for a readable message
        " ".join(f"{lines[i - 1]} out of range ({ln.strip()})".split())
        for i, ln in enumerate(lines)
        if ln.strip().startswith(RANGE_MARKER) and i > 0
    )
    errors = errors + tuple(e for e in range_errors if not errors)
    warnings = tuple(ln.strip() for ln in lines if WARNING_MARKER in ln)
    defaults: list[str] = []
    inside = False
    for ln in lines:
        if DEFAULTS_START in ln:
            inside = True
            continue
        if inside:
            if ln.strip().startswith(SECTION_MARKER):
                break
            stripped = ln.strip()
            # keep settings only: skip blank lines, comment rulers and the column title
            if stripped and not stripped.startswith("#") and not stripped.startswith("Keyword"):
                defaults.append(stripped)
    return TalysOutput(
        version=version,
        errors=errors,
        warnings=warnings,
        successful=any(SUCCESS_MARKER in ln for ln in lines[-5:]),
        defaults=tuple(defaults),
    )


def setting_value(defaults: Iterable[str], keyword: str) -> str | None:
    """Value of a simple keyword in the settings block (first token after the keyword).

    Lines look like ``psfglobal           n    flagpsfglobal flag for ...``. Keywords
    with qualifiers (e.g. ``maxlevelsbin g``) are not "simple"; use the raw lines.
    """
    for line in defaults:
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == keyword:  # noqa: PLR2004 - keyword and value
            return tokens[1]
    return None


def _label_to_za(label: str) -> tuple[int, int]:
    """``"Sm-149"`` -> ``(62, 149)``."""
    symbol, mass = label.rsplit("-", 1)
    return ELEMENTS.index(symbol), int(mass)


# --------------------------------------------------------------------------------------
# checking
# --------------------------------------------------------------------------------------


def check_run(run_dir: Path, expected_version: str) -> tuple[str, str]:  # noqa: C901, PLR0911 - one return per status
    """Status of one run directory: ``("ok", "")`` or ``(status, reason)``.

    Statuses: ``not-run``, ``stale`` (deck changed after the run), ``failed``
    (non-zero exit), ``talys-error``, ``wrong-version``, ``incomplete`` (no success
    line), ``missing-output`` (required file absent), ``energy-mismatch``.
    """
    out_path = run_dir / OUTPUT_FILE
    if not out_path.is_file():
        return "not-run", "no talys.out"
    record_path = run_dir / RUN_RECORD_FILE
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("deck_sha256") != deck_digest(run_dir):
            return "stale", "deck or energies changed after the run"
        if record.get("returncode") != 0:
            return "failed", f"exit status {record.get('returncode')}"
    out = parse_talys_out(out_path.read_text(encoding="utf-8", errors="replace"))
    if out.errors:
        return "talys-error", out.errors[0]
    if out.version != expected_version:
        return "wrong-version", f"{out.version!r} != {expected_version!r}"
    if not out.successful:
        return "incomplete", "no 'successful calculation' line (interrupted?)"
    for name in REQUIRED_FILES:
        if not (run_dir / name).is_file():
            return "missing-output", f"{name} absent"
    n_energies = len((run_dir / ENERGY_FILE).read_text(encoding="ascii").split())
    n_abs = len(parse_yandf((run_dir / "nonelastic.tot").read_text(encoding="ascii")).data)
    if n_abs != n_energies:
        return "energy-mismatch", f"{n_abs} energies in nonelastic.tot, {n_energies} requested"
    return "ok", ""


def check_runs(root: Path, expected_version: str) -> pd.DataFrame:
    """Status of every run below ``root``; written to ``<root>/run_status.csv``."""
    rows = []
    for run_dir in find_run_dirs(root):
        status, reason = check_run(run_dir, expected_version)
        z, a = _label_to_za(run_dir.name)
        rows.append(
            {
                "variant": run_dir.parent.name,
                "nuclide": run_dir.name,
                "z": z,
                "a": a,
                "status": status,
                "reason": reason,
            }
        )
        if status != "ok":
            log.debug("{}: {} ({})", run_dir, status, reason)
    table = pd.DataFrame(rows, columns=["variant", "nuclide", "z", "a", "status", "reason"])
    table.to_csv(root / "run_status.csv", index=False)
    summary = table.pivot_table(
        index="variant", columns="status", values="z", aggfunc="size", fill_value=0
    )
    for variant, counts in summary.iterrows():
        log.info(
            "  {}: {}",
            variant,
            ", ".join(f"{status} {n}" for status, n in counts.items() if n),
        )
    n_bad = int((table["status"] != "ok").sum())
    if n_bad:
        log.warning(
            "{} of {} TALYS runs are not ok (see {})", n_bad, len(table), root / "run_status.csv"
        )
    else:
        log.success("All {} TALYS runs below {} are ok", len(table), root)
    return table


# --------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedRuns:
    """Tables produced by :func:`parse_runs`."""

    xs: pd.DataFrame
    runs: pd.DataFrame
    defaults: pd.DataFrame
    file_sha256: dict[str, str]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_run(run_dir: Path) -> tuple[pd.DataFrame, dict[str, object], list[str], dict[str, str]]:
    """Cross sections, run summary, settings lines and file hashes of one ok run."""
    energies = np.array(
        [float(x) for x in (run_dir / ENERGY_FILE).read_text(encoding="ascii").split()]
    )
    xs = pd.DataFrame({"energy_mev": energies})
    hashes: dict[str, str] = {}
    headers: dict[str, dict[str, str]] = {}
    for column, name in CHANNEL_FILES.items():
        path = run_dir / name
        if not path.is_file():
            log.trace("{}: {} absent (channel closed): zero", run_dir, name)
            xs[column] = 0.0
            continue
        table = parse_yandf(path.read_text(encoding="ascii"))
        e_col, xs_col = table.data.columns[0], table.data.columns[1]
        if not np.allclose(table.data[e_col].to_numpy(), energies, atol=1e-6):
            msg = f"{path}: energies differ from the requested grid"
            raise ValueError(msg)
        xs[column] = table.data[xs_col].to_numpy()
        hashes[str(path)] = _sha256(path)
        headers[name] = table.header
    out = parse_talys_out((run_dir / OUTPUT_FILE).read_text(encoding="utf-8", errors="replace"))
    hashes[str(run_dir / OUTPUT_FILE)] = _sha256(run_dir / OUTPUT_FILE)

    def header_float(name: str, key: str) -> float:
        value = headers.get(name, {}).get(key)
        return float(value) if value is not None else np.nan

    z, a = _label_to_za(run_dir.name)
    summary: dict[str, object] = {
        "variant": run_dir.parent.name,
        "z": z,
        "a": a,
        "version": out.version,
        "n_energies": len(energies),
        "n_talys_warnings": len(out.warnings),
        "q_gn_mev": header_float("xs100000.tot", "reaction.Q-value [MeV]"),
        "e_threshold_gn_mev": header_float("xs100000.tot", "reaction.E-threshold [MeV]"),
        "q_g2n_mev": header_float("xs200000.tot", "reaction.Q-value [MeV]"),
        **{f"setting_{k}": setting_value(out.defaults, k) for k in KEY_SETTINGS},
    }
    xs.insert(0, "variant", run_dir.parent.name)
    xs.insert(1, "z", z)
    xs.insert(2, "a", a)
    return xs, summary, list(out.defaults), hashes


def parse_runs(root: Path, status: pd.DataFrame, out_dir: Path) -> ParsedRuns:
    """Parse every run with status ``ok`` and write the tables to ``out_dir``."""
    ok = status[status["status"] == "ok"]
    log.info("Parsing {} ok TALYS runs (of {})", len(ok), len(status))
    xs_frames, summaries, defaults_rows = [], [], []
    hashes: dict[str, str] = {}
    for row in ok.to_dict("records"):
        run_dir = root / str(row["variant"]) / str(row["nuclide"])
        xs, summary, defaults, file_hashes = parse_run(run_dir)
        xs_frames.append(xs)
        summaries.append(summary)
        defaults_rows += [
            {"variant": row["variant"], "z": row["z"], "a": row["a"], "line": i, "text": text}
            for i, text in enumerate(defaults)
        ]
        hashes.update({str(Path(k).relative_to(root)): v for k, v in file_hashes.items()})
    xs_all = pd.concat(xs_frames, ignore_index=True) if xs_frames else pd.DataFrame()
    runs = pd.DataFrame(summaries)
    defaults_table = pd.DataFrame(defaults_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    xs_all.to_parquet(out_dir / "talys_xs.parquet", index=False)
    runs.to_parquet(out_dir / "talys_runs.parquet", index=False)
    defaults_table.to_parquet(out_dir / "talys_defaults.parquet", index=False)
    versions = sorted(set(runs["version"])) if len(runs) else []
    executables = sorted(
        {
            json.loads(
                (root / str(r["variant"]) / str(r["nuclide"]) / RUN_RECORD_FILE).read_text(
                    encoding="utf-8"
                )
            )["executable"]
            for r in ok.to_dict("records")
            if (root / str(r["variant"]) / str(r["nuclide"]) / RUN_RECORD_FILE).is_file()
        }
    )
    structure_sums: dict[str, str] = {}
    if len(executables) == 1:
        structure_sums = structure_checksums(
            structure_dir(Path(executables[0])), sorted(set(runs["z"].astype(int)))
        )
    manifest = {
        "root": str(root),
        "talys_versions": versions,
        "n_runs": len(runs),
        "talys_executables": executables,
        "structure_sha256": structure_sums,
        "variants": json.loads((root / "variants.json").read_text(encoding="utf-8"))
        if (root / "variants.json").is_file()
        else None,
        "file_sha256": dict(sorted(hashes.items())),
    }
    (out_dir / "talys_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    log.info(
        "Wrote {} cross-section rows for {} runs to {} (TALYS {})",
        format_count(len(xs_all)),
        len(runs),
        out_dir,
        ", ".join(versions),
    )
    return ParsedRuns(xs=xs_all, runs=runs, defaults=defaults_table, file_sha256=hashes)


# --------------------------------------------------------------------------------------
# physics checks and the level-density sensitivity report
# --------------------------------------------------------------------------------------

# tolerances of the physics checks (plan test T1.6; observed values in docs/llm-plan.md A.2)
Q_TOLERANCE_MEV = 0.005
CHANNEL_SUM_MAX_RATIO = 1.10  # observed max 1.067 (2026-11-29 runs)
GN_OVER_ABS_MAX_RATIO = 1.02  # observed max 1.010
GN_OVER_ABS_WARN_RATIO = 1.01
ABS_MIN_FOR_RATIOS_MB = 1.0  # ratios to sigma_abs are not tested below this
TRK_RANGE = (0.8, 1.6)  # observed 0.90-1.49 x 60NZ/A between 4 and 30 MeV
ZERO_TOLERANCE_MB = 1e-6


def _w3_window(target: pd.Series) -> tuple[float, float]:
    """Data-independent GDR peak window from the SMLO systematics (plan section 0)."""
    e1, w1 = float(target["gdr_e1"]), float(target["gdr_w1"])
    e2, w2 = float(target["gdr_e2"]), float(target["gdr_w2"])
    if float(target["gdr_s2"]) > 0:
        return e1 - w1 / 2, e2 + w2 / 2
    return e1 - w1 / 2, e1 + w1 / 2


def _check_one_run(
    grp: pd.DataFrame, target: pd.Series, q_gn: float, z: int, a: int
) -> list[tuple[str, str]]:
    """Violated invariants of one run as (check, detail) pairs (see physics_checks)."""
    found: list[tuple[str, str]] = []
    e = grp["energy_mev"].to_numpy()
    s_n, s_2n = float(target["s_n"]), float(target["s_2n"])
    below = grp.loc[e < s_n, "xs_gn_mb"].abs()
    if (below > ZERO_TOLERANCE_MB).any():
        found.append(("gn_below_sn", f"max {below.max():.3g} mb below S_n={s_n:.3f}"))
    below2 = grp.loc[e < s_2n, "xs_g2n_mb"].abs()
    if (below2 > ZERO_TOLERANCE_MB).any():
        found.append(("g2n_below_s2n", f"max {below2.max():.3g} mb below S_2n={s_2n:.3f}"))
    if not abs(q_gn + s_n) <= Q_TOLERANCE_MEV:
        found.append(("q_value", f"Q={q_gn:.4f} MeV, -S_n={-s_n:.4f} MeV"))
    absorbed = grp["xs_abs_mb"].to_numpy()
    big = absorbed > ABS_MIN_FOR_RATIOS_MB
    if big.any():
        channels = grp[["xs_gn_mb", "xs_g2n_mb", "xs_gnp_mb", "xs_gg_mb"]].sum(axis=1).to_numpy()
        ratio_sum = float(np.max(channels[big] / absorbed[big]))
        ratio_gn = float(np.max(grp["xs_gn_mb"].to_numpy()[big] / absorbed[big]))
        if ratio_sum > CHANNEL_SUM_MAX_RATIO:
            found.append(("channel_sum", f"sum of channels = {ratio_sum:.3f} x sigma_abs"))
        if ratio_gn > GN_OVER_ABS_MAX_RATIO:
            found.append(("gn_over_abs", f"sigma(g,n) = {ratio_gn:.3f} x sigma_abs"))
        elif ratio_gn > GN_OVER_ABS_WARN_RATIO:
            log.debug("{}-{}: sigma(g,n) up to {:.3f} x sigma_abs (tolerated)", z, a, ratio_gn)
    trk = float(np.trapezoid(absorbed, e)) / trk_sum_rule(z, a)
    if not TRK_RANGE[0] <= trk <= TRK_RANGE[1]:
        found.append(("trk", f"integral of sigma_abs = {trk:.2f} x TRK"))
    lo, hi = _w3_window(target)
    e_peak = float(e[np.argmax(absorbed)])
    if not lo <= e_peak <= hi:
        found.append(
            ("abs_peak", f"sigma_abs peak at {e_peak:.2f} MeV, not in [{lo:.2f}, {hi:.2f}]")
        )
    return found


def physics_checks(xs: pd.DataFrame, runs: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Every violated physics invariant, one row per (variant, Z, A, check).

    Checks (thresholds from AME2020 in ``targets``):

    * sigma(gamma,n) = 0 below S_n and sigma(gamma,2n) = 0 below S_2n;
    * the (gamma,n) Q-value equals -S_n within 5 keV;
    * the exclusive channels add up to at most 1.10 sigma_abs, and sigma(gamma,n) is at
      most 1.02 sigma_abs (TALYS bookkeeping; physically sigma(gamma,n) <= sigma_abs);
    * the energy integral of sigma_abs (4-30 MeV) lies within 0.8-1.6 x TRK (60 NZ/A);
    * the maximum of sigma_abs lies in the data-independent GDR window.
    """
    thresholds = targets.set_index(["z", "a"])
    q_values = runs.set_index(["variant", "z", "a"])["q_gn_mev"]
    problems: list[dict[str, object]] = []
    for raw_key, grp in xs.groupby(["variant", "z", "a"], sort=True):
        variant, z, a = cast("tuple[str, int, int]", raw_key)
        q_gn = float(q_values.loc[(variant, z, a)])
        for check, detail in _check_one_run(grp, thresholds.loc[(z, a)], q_gn, int(z), int(a)):
            problems.append({"variant": variant, "z": z, "a": a, "check": check, "detail": detail})
            log.warning(
                "TALYS physics check {} failed for {} {}-{}: {}", check, variant, z, a, detail
            )
    table = pd.DataFrame(problems, columns=["variant", "z", "a", "check", "detail"])
    if table.empty:
        log.success(
            "All physics checks pass for {} TALYS runs", xs.groupby(["variant", "z", "a"]).ngroups
        )
    return table


# Documented exceptions to the physics checks (plan D18, decided 2026-12-08: keep the
# tolerances, list each failing run with its reason). Every entry names one run and one
# check; any other failure still stops talys-parse.
_LEAKY_PSF_TRK = (
    "psfglobal n: TALYS uses the nucleus's experimental GDR fit (leaky; thesis-style "
    "comparison only), stretched by the ldmodel-dependent width factor (D9). With the "
    "data-independent PSF (psfglobal y, the modelling baselines) the same nucleus is "
    "within 0.8-1.6 TRK ({global_trk} x TRK for 'global')"
)
_GSM_GN_OVER_ABS = (
    "ldmodel 3 (GSM) only: sigma(g,n) exceeds sigma_abs by ~2 % at 14.75 MeV, TALYS's "
    "channel bookkeeping (D8; 1.003 for 'global'); sigma_abs itself is unchanged"
)
_ENHANCED_GN_OVER_ABS = (
    "explicit collective enhancement (colenhance y): sigma(g,n) exceeds sigma_abs by "
    "2-3.3 % at 13-15 MeV, the D8 bookkeeping effect amplified by the larger level "
    "densities (plan D20)"
)
_NAN_POINT = (
    "TALYS returned NaN at 22.0 MeV only (all channels) for ldmodel 3 + colenhance y; "
    "the check inherits the NaN. No measured point of Yb-173 lies above 13.2 MeV (plan D20)"
)
KNOWN_PHYSICS_EXCEPTIONS: dict[tuple[str, int, int, str], str] = {
    ("default", 47, 109, "trk"): _LEAKY_PSF_TRK.format(global_trk="1.09"),
    ("default", 74, 182, "trk"): _LEAKY_PSF_TRK.format(global_trk="1.13"),
    ("ld2", 63, 151, "trk"): _LEAKY_PSF_TRK.format(global_trk="1.12"),
    ("ld3", 63, 151, "trk"): _LEAKY_PSF_TRK.format(global_trk="1.12"),
    ("ld4", 63, 151, "trk"): _LEAKY_PSF_TRK.format(global_trk="1.12"),
    ("ld3", 64, 157, "gn_over_abs"): _GSM_GN_OVER_ABS,
    ("global_ld3", 64, 157, "gn_over_abs"): _GSM_GN_OVER_ABS,
    # EGSM-like variants (plan 1.0a, run 2026-12-09): the same bookkeeping excess at
    # 13-15 MeV, larger with explicit collective enhancement (1.020-1.033; without the
    # enhancement the same nuclei give 1.013-1.021, and 'global' <= 1.011)
    **{
        (variant, z, a, "gn_over_abs"): _ENHANCED_GN_OVER_ABS
        for variant in ("global_egsm", "global_ld3_col")
        for z, a in ((64, 155), (64, 157), (66, 161), (66, 163), (70, 171))
    },
    **{
        ("global_ld2_egsmcol", z, a, "gn_over_abs"): _ENHANCED_GN_OVER_ABS
        for z, a in ((62, 154), (64, 158), (64, 160), (66, 164), (68, 170))
    },
    # one NaN energy point (22.0 MeV) in both GSM + colenhance runs of Yb-173: a TALYS
    # numerical failure (NaN in every channel at that energy only); the TRK integral and
    # the peak search inherit the NaN. Yb-173 has no measured point above 13.2 MeV.
    **{
        (variant, 70, 173, check): _NAN_POINT
        for variant in ("global_egsm", "global_ld3_col")
        for check in ("trk", "abs_peak")
    },
}


def mark_known_exceptions(problems: pd.DataFrame) -> pd.DataFrame:
    """Add ``known_exception`` and ``reason`` (from :data:`KNOWN_PHYSICS_EXCEPTIONS`)."""
    keys = zip(
        problems["variant"],
        problems["z"].astype(int),
        problems["a"].astype(int),
        problems["check"],
        strict=True,
    )
    reasons = [KNOWN_PHYSICS_EXCEPTIONS.get(key, "") for key in keys]
    out = problems.assign(reason=reasons)
    out["known_exception"] = out["reason"] != ""
    return out


# the collective-enhancement variants differ from their LD model without enhancement
ENHANCEMENT_REFERENCES: dict[str, str] = {
    "global_egsm": "global_ld3",
    "global_ld3_col": "global_ld3",
    "global_ld1_egsmcol": "global",
    "global_ld2_egsmcol": "global_ld2",
}


# reference of each variant in the sensitivity report: ldN vs default, global_ldN vs global
def reference_variant(variant: str) -> str | None:
    """Return the variant that ``variant`` differs from by one setting (None if none)."""
    if variant in ENHANCEMENT_REFERENCES:
        return ENHANCEMENT_REFERENCES[variant]
    if variant.startswith("global_"):
        return "global"
    if variant.startswith("ld"):
        return "default"
    if variant == "global":
        return "default"
    return None


THRESHOLD_WINDOW_MEV = 3.0  # W1: S_n <= E < S_n + 3 MeV


def ld_sensitivity(xs: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Per (variant, nucleus): how much sigma(gamma,n) and sigma_abs change vs its reference.

    Columns: ``ln_rms_gn_w1`` (RMS of ln ratio for S_n <= E < S_n + 3 MeV),
    ``ln_rms_gn_gdr`` (S_n + 3 MeV <= E < S_2n), and ``max_abs_change_abs``
    (largest relative change of sigma_abs where it exceeds 5 mb). For ``global_ldN`` it is
    small but not 0: the tabulated SMLO strength depends on T = sqrt(e/a) (plan D20).
    """
    thresholds = targets.set_index(["z", "a"])
    indexed = xs.set_index(["variant", "z", "a", "energy_mev"])
    rows = []
    for variant in sorted(xs["variant"].unique()):
        ref = reference_variant(variant)
        if ref is None or ref not in set(xs["variant"]):
            continue
        for raw_key, grp in xs[xs["variant"] == variant].groupby(["z", "a"]):
            z, a = cast("tuple[int, int]", raw_key)
            try:
                base = indexed.loc[(ref, z, a)]
            except KeyError:
                continue
            cur = grp.set_index("energy_mev")
            common = cur.index.intersection(base.index)
            e = common.to_numpy()
            s_n, s_2n = float(thresholds.loc[(z, a), "s_n"]), float(thresholds.loc[(z, a), "s_2n"])
            gn, gn0 = (
                cur.loc[common, "xs_gn_mb"].to_numpy(),
                base.loc[common, "xs_gn_mb"].to_numpy(),
            )
            positive = (gn > 0) & (gn0 > 0)
            ln_ratio = np.log(np.where(positive, gn, 1.0) / np.where(positive, gn0, 1.0))
            w1 = positive & (e >= s_n) & (e < s_n + THRESHOLD_WINDOW_MEV)
            gdr = positive & (e >= s_n + THRESHOLD_WINDOW_MEV) & (e < s_2n)
            ab, ab0 = (
                cur.loc[common, "xs_abs_mb"].to_numpy(),
                base.loc[common, "xs_abs_mb"].to_numpy(),
            )
            big = ab0 > 5.0  # noqa: PLR2004 - mb; ratios of tiny cross sections are noise
            rows.append(
                {
                    "variant": variant,
                    "reference": ref,
                    "z": z,
                    "a": a,
                    "ln_rms_gn_w1": float(np.sqrt(np.mean(ln_ratio[w1] ** 2)))
                    if w1.any()
                    else np.nan,
                    "ln_rms_gn_gdr": float(np.sqrt(np.mean(ln_ratio[gdr] ** 2)))
                    if gdr.any()
                    else np.nan,
                    "max_abs_change_abs": float(np.max(np.abs(ab[big] / ab0[big] - 1)))
                    if big.any()
                    else np.nan,
                }
            )
    table = pd.DataFrame(rows)
    if not table.empty:
        summary = table.groupby("variant")[
            ["ln_rms_gn_w1", "ln_rms_gn_gdr", "max_abs_change_abs"]
        ].median()
        for variant, row in summary.iterrows():
            log.info(
                "  {} vs {}: median ln-RMS of sigma(g,n) {:.3f} (threshold) / {:.3f} (GDR); "
                "median max change of sigma_abs {:.1%}",
                variant,
                reference_variant(str(variant)),
                row["ln_rms_gn_w1"],
                row["ln_rms_gn_gdr"],
                row["max_abs_change_abs"],
            )
    return table


# --------------------------------------------------------------------------------------
# TALYS structure database (to verify what the PSF options mean)
# --------------------------------------------------------------------------------------

_PSF_HEADER_RE = re.compile(r"^\s*Z=\s*(\d+)\s+A=\s*(\d+)")


def structure_dir(executable: Path) -> Path:
    """TALYS's structure database: ``<install>/structure`` next to ``<install>/bin/talys``.

    (TALYS itself takes the path compiled into machine.f90; this is the standard layout.)
    """
    return executable.resolve().parent.parent / "structure"


def read_structure_psf(structure: Path, table: str, z: int) -> dict[int, pd.DataFrame]:
    """Read a tabulated E1 strength file of the TALYS structure database.

    ``table`` is the directory under ``gamma/`` (e.g. ``smlo2019``, ``smlo2019global``).
    Each block starts with ``Z= .. A= ..``; rows give U (MeV) and the strength at
    temperatures T = 0, 0.2, ... in mb/MeV. Returns ``{A: DataFrame(energy_mev,
    f_t0_mb_per_mev)}`` with the T = 0 column. For the ground state, sigma_abs(E) =
    E * f(E) (TALYS keeps f in mb/MeV; f in MeV^-3 is 8.674e-8 times this).
    """
    blocks: dict[int, list[tuple[float, float]]] = {}
    current: int | None = None
    path = structure / "gamma" / table / f"{ELEMENTS[z]}.psf"
    for line in path.read_text(encoding="ascii").splitlines():
        header = _PSF_HEADER_RE.match(line)
        if header is not None:
            current = int(header[2])
            blocks[current] = []
            continue
        fields = line.split()
        if current is not None and fields and fields[0][0].isdigit():
            blocks[current].append((float(fields[0]), float(fields[1])))
    log.debug("Read {} E1 tables from {}", len(blocks), path)
    return {
        a: pd.DataFrame(rows, columns=["energy_mev", "f_t0_mb_per_mev"])
        for a, rows in blocks.items()
    }


# structure-database directories that the variants read (PSF: psfglobal n/y; GDR fits;
# level densities of ldmodel 1-7). TALYS prints no database version, so their SHA-256
# checksums identify the database a set of runs was computed with.
STRUCTURE_DIRS: tuple[str, ...] = (
    "gamma/smlo2019",
    "gamma/smlo2019global",
    "gamma/gdr",
    "density/ground/ctm",
    "density/ground/bfm",
    "density/ground/gsm",
    "density/ground/goriely",
    "density/ground/hilaire",
    "density/ground/hilaireD1M",
    "density/ground/bskg3",
)


def structure_checksums(structure: Path, zs: Iterable[int]) -> dict[str, str]:
    """SHA-256 of the structure-database files of elements ``zs`` in ``STRUCTURE_DIRS``.

    Files are named by element symbol (``Sm.psf``, ``Sm.ld_0.2``, ``Sm.tab``, ...).
    Keys are paths relative to ``structure``.
    """
    sums: dict[str, str] = {}
    for directory in STRUCTURE_DIRS:
        base = structure / directory
        if not base.is_dir():
            log.warning("Structure directory {} not found", base)
            continue
        for z in zs:
            for path in sorted(base.glob(f"{ELEMENTS[z]}.*")):
                sums[str(path.relative_to(structure))] = _sha256(path)
    log.info("Checksummed {} structure-database files under {}", len(sums), structure)
    return dict(sorted(sums.items()))
