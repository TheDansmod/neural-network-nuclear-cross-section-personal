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

"""TALYS photonuclear calculations: input decks, variants and a resumable parallel runner.

TALYS results are used as baselines (default TALYS, as in the thesis), as the physics
prior of the residual model, and to measure the level-density (LD) sensitivity.

**Variants.** Each variant is a set of TALYS keywords on top of the defaults (see
``VARIANTS``). Facts about TALYS-2.2 that decide them, checked in the manual
(docs/sources/talys.pdf) *and* in the source code of the installed build (file:line given):

* ``legacy``: without ``legacy y`` TALYS stops for ``ldmodel`` 3, 4, 6 (also as
  ``ldmodelCN``), ``strength`` <= 7 and ``strengthM1`` not in {3, 8, 10, 11, 12}
  (checkvalue.f90:796-805, 946-962). ``flaglegacy`` is used nowhere else, so
  ``legacy y`` changes no default; it only lifts the stop. (The manual, p. 361, phrases
  the strength rule as "not equal to 8 or 9"; the source allows 8-13.)
* ``ldmodel`` is range-checked to 1-7 (checkvalue.f90:956); ``ldmodel 8``, listed in the
  manual (p. 398), is rejected by this build.
* ``psfglobal n`` (the default) does three things that use measured photonuclear data or
  couple the PSF to the LD model (gammapar.f90:126-149, 194-199, 432-445;
  input_gammapar.f90:115-136):
  1. it reads experimental GDR parameters from ``structure/gamma/gdr/*.gdr``;
  2. with ``strength 9`` it reads the tuned ``smlo2019`` tables, not ``smlo2019global``;
  3. it stretches the tabulated E1 strength around its maximum by ``wtable``, a factor
     that depends on ``ldmodel`` and ``colenhance`` (1.081 for ld1, 0.934 for ld2, 1.021
     for ld5, 1 for ld7, ... with strength 9).
  For incident photons the photoabsorption cross section is built from this strength
  (gammaxs.f90:49), so with ``psfglobal n`` changing ``ldmodel`` also changes
  sigma_abs: by up to 39 % (ld2 vs ld1) in the 2026-11-29 runs. ``psfglobal y`` skips all
  three, which makes the ``global*`` variants data-independent. The ``global_ldN``
  comparison is then an LD comparison in the data range, but not an exact one: the
  tabulated SMLO strength is interpolated in T = sqrt(e/a), with ``a`` the LD parameter
  (fstrength.f90 ~233-236), so sigma_abs still moves slightly with ``ldmodel`` and
  ``colenhance`` (plan D20: <= 0.06 in ln at E >= S_n, <= 0.3 % above 12 MeV).
* ``colenhance`` (explicit collective enhancement). Its default is ``n`` without fission
  (manual p. 428); TALYS then uses the *effective* GSM, with global systematics and
  D0-fitted local tables fitted for that choice (separate values for y/n:
  input_densitypar.f90:150-160; densitypar.f90:213-217 reads different table columns).
  ``ldmodel 3`` + ``colenhance n`` is therefore self-consistent and is what
  ``global_ld3`` runs. It is *not* the RIPL/EMPIRE EGSM used by the thesis features:
  EGSM is the superfluid model with *explicit* Krot x Kvib, ``a`` fitted to D0 with
  them, and the liquid-drop Kvib (header of RIPL-4 ``level-densities-egsm.dat``:
  "Clasic vibr enhan."). The closest TALYS analogue is ``ldmodel 3`` +
  ``colenhance y`` + ``kvibmodel 1`` (Eq. 9.84; the TALYS default ``kvibmodel 2`` is
  the Bose gas, colenhance.f90). That is the ``global_egsm`` variant, with
  ``global_ld3_col`` (Bose-gas Kvib) separating the Kvib choice and
  ``global_ld{1,2}_egsmcol`` giving the same enhancement to ld1/ld2. Remaining
  differences from EGSM: TALYS's own D0 fits and shell corrections (RIPL a-values are
  not transferable), its damping (Ufermi 30, cfermi 5 MeV), and fewer D0-fitted
  ``colenhance y`` values (23-29 of 55 lanthanide nuclei vs 46-51 for ``n``; the rest
  use global systematics). With ``psfglobal y`` the PSF width factor (the only PSF
  dependence on ``colenhance``, input_gammapar.f90:117-131) is skipped
  (gammapar.f90:432); sigma_abs differs from ``global`` only through T = sqrt(e/a) (D20).

**Layout** written by :func:`write_talys_inputs`::

    <out>/variants.json            the variant definitions (keywords, purpose, scope)
    <out>/targets.csv              the nuclei and their thresholds
    <out>/<variant>/<Sym-A>/talys.inp
    <out>/<variant>/<Sym-A>/energies

:func:`run_talys` runs every deck (in parallel, resumable) and writes ``run.json`` next to
each ``talys.out``. Checking and parsing: :mod:`nn_nuclear_xs.sources.talys_results`.
"""

import hashlib
import json
import subprocess
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import LANTHANIDES_Z, DataConfig
from nn_nuclear_xs.config.talys import TalysConfig
from nn_nuclear_xs.physics.nuclide import Nuclide
from nn_nuclear_xs.utils.logging_helpers import format_count

Scope = Literal["all", "lanthanides"]

# TALYS-2.2 stops without `legacy y` for these settings (checkvalue.f90; see module doc)
LEGACY_LDMODELS: frozenset[int] = frozenset({3, 4, 6})
MAX_LDMODEL = 7  # range check in checkvalue.f90:956 ("ldmodel 8" is rejected)
MIN_NONLEGACY_STRENGTH = 8
# explicit collective enhancement with the liquid-drop Kvib, as in the RIPL/EMPIRE EGSM
EGSM_ENHANCEMENT: tuple[tuple[str, str], ...] = (("colenhance", "y"), ("kvibmodel", "1"))
NONLEGACY_STRENGTH_M1: frozenset[int] = frozenset({3, 8, 10, 11, 12})

# what a run directory must contain before it is run (and what makes it a TALYS run)
DECK_FILE = "talys.inp"
ENERGY_FILE = "energies"
OUTPUT_FILE = "talys.out"
RUN_RECORD_FILE = "run.json"

LD_MODEL_NAMES: dict[int, str] = {
    1: "constant temperature + Fermi gas (CTM)",
    2: "back-shifted Fermi gas (BFM)",
    3: "generalised superfluid (GSM)",
    4: "Skyrme-HFB tables (Goriely)",
    5: "Skyrme-HFB + combinatorial tables (Hilaire)",
    6: "temperature-dependent Gogny-HFB + combinatorial tables (Hilaire D1M)",
    7: "BSkG3 triaxial HFB + combinatorial tables",
}


def needs_legacy(
    *, ldmodel: int | None = None, strength: int | None = None, strength_m1: int | None = None
) -> bool:
    """Whether TALYS-2.2 needs ``legacy y`` to accept these model choices.

    ``None`` means "TALYS default" (ldmodel 1, strength 9, strengthM1 3), which never
    needs it. Rule from checkvalue.f90 of the installed build (see the module docstring).
    """
    if ldmodel is not None and ldmodel in LEGACY_LDMODELS:
        return True
    if strength is not None and strength < MIN_NONLEGACY_STRENGTH:
        return True
    return strength_m1 is not None and strength_m1 not in NONLEGACY_STRENGTH_M1


@dataclass(frozen=True)
class TalysVariant:
    """One TALYS configuration: keywords added to every deck of this variant.

    Attributes:
        name: directory name of the variant.
        keywords: ``(keyword, value)`` pairs written after the four main keywords.
            ``legacy y`` is added automatically where TALYS needs it.
        scope: run for every target ("all") or only the lanthanides.
        psf_data_independent: True when ``psfglobal y``, i.e. no experimental GDR fit,
            no tuned PSF table and no LD-dependent width factor enter (see module doc).
        purpose: why this variant is run.

    """

    name: str
    keywords: tuple[tuple[str, str], ...]
    scope: Scope
    psf_data_independent: bool
    purpose: str

    @property
    def ldmodel(self) -> int | None:
        """The ``ldmodel`` keyword's value (``None``: TALYS default, 1)."""
        values = [int(v) for k, v in self.keywords if k == "ldmodel"]
        return values[0] if values else None

    def all_keywords(self) -> tuple[tuple[str, str], ...]:
        """Return the keywords, plus ``legacy y`` if TALYS would otherwise refuse to run."""
        if needs_legacy(ldmodel=self.ldmodel):
            return (*self.keywords, ("legacy", "y"))
        return self.keywords


def _variants() -> tuple[TalysVariant, ...]:
    variants = [
        TalysVariant(
            "default",
            (),
            "all",
            psf_data_independent=False,
            purpose="TALYS defaults (thesis-style baseline). psfglobal n: uses experimental "
            "GDR fits and tuned PSF tables, so it is leaky for measured nuclei.",
        ),
        TalysVariant(
            "global",
            (("psfglobal", "y"),),
            "all",
            psf_data_independent=True,
            purpose="Data-independent PSF (smlo2019global, no experimental GDR, no width "
            "factor); physics prior of the residual model. Equals global_ld1.",
        ),
    ]
    # ld1 is identical to default and global_ld1 to global (TALYS default ldmodel 1)
    variants.extend(
        TalysVariant(
            f"ld{n}",
            (("ldmodel", str(n)),),
            "lanthanides",
            psf_data_independent=False,
            purpose=f"ldmodel {n} ({LD_MODEL_NAMES[n]}) with the default PSF. NB: the "
            "PSF width factor changes with ldmodel, so this is not an LD-only change.",
        )
        for n in range(2, MAX_LDMODEL + 1)
    )
    variants.extend(
        TalysVariant(
            f"global_ld{n}",
            (("psfglobal", "y"), ("ldmodel", str(n))),
            "lanthanides",
            psf_data_independent=True,
            purpose=f"ldmodel {n} ({LD_MODEL_NAMES[n]}) with the data-independent PSF: "
            "a level-density-only comparison against 'global'.",
        )
        for n in range(2, MAX_LDMODEL + 1)
    )
    variants.append(
        TalysVariant(
            "global_ldglobal",
            (("psfglobal", "y"), ("ldglobal", "y")),
            "lanthanides",
            psf_data_independent=True,
            purpose="ldmodel 1 with global LD parameters (not tuned to D0 or discrete "
            "levels): sensitivity to the local LD tuning.",
        )
    )
    # Explicit collective enhancement, EGSM-like (see the module doc and plan section 1.0a)
    psf = ("psfglobal", "y")
    variants.extend(
        [
            TalysVariant(
                "global_egsm",
                (psf, ("ldmodel", "3"), *EGSM_ENHANCEMENT),
                "lanthanides",
                psf_data_independent=True,
                purpose="EGSM-like: GSM with explicit Krot x Kvib (liquid-drop Kvib, as in "
                "the RIPL/EMPIRE EGSM fit). Compare with global_ld3.",
            ),
            TalysVariant(
                "global_ld3_col",
                (psf, ("ldmodel", "3"), ("colenhance", "y")),
                "lanthanides",
                psf_data_independent=True,
                purpose="GSM with explicit enhancement and TALYS's default (Bose-gas) Kvib: "
                "separates the Kvib choice of global_egsm.",
            ),
            TalysVariant(
                "global_ld1_egsmcol",
                (psf, *EGSM_ENHANCEMENT),
                "lanthanides",
                psf_data_independent=True,
                purpose="ldmodel 1 with the global_egsm enhancement: LD ranking with "
                "explicit enhancement. Compare with global.",
            ),
            TalysVariant(
                "global_ld2_egsmcol",
                (psf, ("ldmodel", "2"), *EGSM_ENHANCEMENT),
                "lanthanides",
                psf_data_independent=True,
                purpose="ldmodel 2 with the global_egsm enhancement: LD ranking with "
                "explicit enhancement. Compare with global_ld2.",
            ),
        ]
    )
    return tuple(variants)


VARIANTS: tuple[TalysVariant, ...] = _variants()
VARIANTS_BY_NAME: dict[str, TalysVariant] = {v.name: v for v in VARIANTS}


def energy_grid(s_n: float, config: TalysConfig) -> npt.NDArray[np.float64]:
    """Incident photon energies (MeV) for a target with neutron separation energy ``s_n``.

    The coarse grid ``e_min..e_max`` in steps of ``e_step`` is merged with a fine grid
    from S_n to S_n + ``fine_width`` in steps of ``fine_step`` (the threshold region),
    rounded to ``energy_decimals`` and de-duplicated, so it is strictly increasing.
    """
    n_coarse = round((config.e_max_mev - config.e_min_mev) / config.e_step_mev)
    coarse = config.e_min_mev + config.e_step_mev * np.arange(n_coarse + 1)
    n_fine = round(config.fine_width_mev / config.fine_step_mev)
    fine = s_n + config.fine_step_mev * np.arange(n_fine + 1)
    fine = fine[(fine >= config.e_min_mev) & (fine <= config.e_max_mev)]
    return np.unique(np.round(np.concatenate([coarse, fine]), config.energy_decimals))


def deck_text(nuclide: Nuclide, variant: TalysVariant, *, diagnostic: bool = False) -> str:
    """TALYS input deck for photons on ``nuclide`` in ``variant``.

    ``channels y`` makes TALYS compute exclusive channel cross sections and
    ``filechannels y`` writes them to files (``xs100000.tot`` is (gamma,n)). With
    ``diagnostic`` the photon strength functions are printed (``outgamma y``); this only
    adds output.
    """
    lines = [
        "projectile g",
        f"element {nuclide.symbol.lower()}",
        f"mass {nuclide.a}",
        f"energy {ENERGY_FILE}",
        "channels y",
        "filechannels y",
    ]
    lines += [f"{key} {value}" for key, value in variant.all_keywords()]
    if diagnostic:
        lines.append("outgamma y")
    return "\n".join(lines) + "\n"


def _in_scope(z: int, scope: Scope) -> bool:
    return scope == "all" or LANTHANIDES_Z[0] <= z <= LANTHANIDES_Z[1]


def write_talys_inputs(
    data_config: DataConfig,
    talys_config: TalysConfig,
    out: str | Path | None = None,
    *,
    variants: Sequence[str] | None = None,
    lanthanides_only: bool = False,
) -> Path:
    """Write the decks of every variant for every target in its scope.

    Args:
        data_config: where ``targets.parquet`` is (built by ``nnxs build``).
        talys_config: energy grid and diagnostic nuclei.
        out: root directory (default ``talys_config.runs_dir``).
        variants: names of the variants to write (default: all of ``VARIANTS``).
        lanthanides_only: restrict every variant to the lanthanides.

    Returns:
        The root directory.

    """
    root = Path(out) if out is not None else talys_config.runs_dir
    chosen = [VARIANTS_BY_NAME[name] for name in variants] if variants else list(VARIANTS)
    targets = pd.read_parquet(data_config.paths.processed / "targets.parquet")
    targets = targets.sort_values(["z", "a"]).reset_index(drop=True)
    if lanthanides_only:
        targets = targets[targets["z"].between(*LANTHANIDES_Z)]
    log.info(
        "Writing TALYS decks: {} variants, {} targets{}, into {}",
        len(chosen),
        len(targets),
        " (lanthanides only)" if lanthanides_only else "",
        root,
    )
    root.mkdir(parents=True, exist_ok=True)
    diagnostic = set(talys_config.diagnostic_nuclei)
    n_decks = 0
    for variant in chosen:
        in_scope = targets[[_in_scope(int(z), variant.scope) for z in targets["z"]]]
        for row in in_scope.to_dict("records"):
            nuclide = Nuclide(int(row["z"]), int(row["a"]))
            run_dir = root / variant.name / nuclide.label
            run_dir.mkdir(parents=True, exist_ok=True)
            is_diagnostic = (nuclide.z, nuclide.a) in diagnostic and variant.name in {
                "default",
                "global",
            }
            text = deck_text(nuclide, variant, diagnostic=is_diagnostic)
            grid = energy_grid(float(row["s_n"]), talys_config)
            energies = "\n".join(f"{e:.{talys_config.energy_decimals}f}" for e in grid) + "\n"
            (run_dir / DECK_FILE).write_text(text, encoding="ascii")
            (run_dir / ENERGY_FILE).write_text(energies, encoding="ascii")
            log.trace("{}: {} energies, keywords {}", run_dir, len(grid), variant.all_keywords())
            n_decks += 1
        log.debug("Variant {}: {} decks ({})", variant.name, len(in_scope), variant.scope)
    manifest = {
        "talys_expected_version": talys_config.expected_version,
        "variants": [
            {**asdict(v), "all_keywords": v.all_keywords(), "ldmodel": v.ldmodel} for v in chosen
        ],
        "energy_grid": {
            k: getattr(talys_config, k)
            for k in (
                "e_min_mev",
                "e_max_mev",
                "e_step_mev",
                "fine_step_mev",
                "fine_width_mev",
                "energy_decimals",
            )
        },
        "diagnostic_nuclei": list(talys_config.diagnostic_nuclei),
    }
    (root / "variants.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    targets[["z", "a", "s_n", "s_2n", "has_gamma_n_data", "is_lanthanide"]].to_csv(
        root / "targets.csv", index=False
    )
    log.info("Wrote {} TALYS decks for {} targets to {}", n_decks, len(targets), root)
    return root


# --------------------------------------------------------------------------------------
# running
# --------------------------------------------------------------------------------------


def deck_digest(run_dir: Path) -> str:
    """SHA-256 of the deck and energy file: identifies what a run was computed from."""
    digest = hashlib.sha256()
    for name in (DECK_FILE, ENERGY_FILE):
        digest.update((run_dir / name).read_bytes())
    return digest.hexdigest()


def find_run_dirs(root: Path) -> list[Path]:
    """Every directory below ``root`` that contains a TALYS deck, sorted."""
    return sorted(p.parent for p in root.glob(f"*/*/{DECK_FILE}"))


def is_complete(run_dir: Path) -> bool:
    """Tell whether a run's record matches the current deck and TALYS finished.

    "Finished" means exit status 0 and an output file; whether TALYS stopped with an
    error message is decided by the checker (talys_results.check_runs).
    """
    record_path = run_dir / RUN_RECORD_FILE
    if not record_path.is_file() or not (run_dir / OUTPUT_FILE).is_file():
        return False
    record = json.loads(record_path.read_text(encoding="utf-8"))
    return record.get("returncode") == 0 and record.get("deck_sha256") == deck_digest(run_dir)


@dataclass(frozen=True)
class RunResult:
    """Outcome of one TALYS process."""

    run_dir: Path
    returncode: int
    seconds: float


def _run_one(run_dir: Path, executable: Path) -> RunResult:
    """Run TALYS in ``run_dir`` (stdin = deck, stdout/stderr = talys.out)."""
    start = time.perf_counter()
    started = datetime.now(UTC).isoformat(timespec="seconds")
    with (run_dir / DECK_FILE).open("rb") as stdin, (run_dir / OUTPUT_FILE).open("wb") as stdout:
        process = subprocess.run(  # noqa: S603 - executable chosen by the user
            [str(executable)],
            stdin=stdin,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            cwd=run_dir,
            check=False,
        )
    seconds = time.perf_counter() - start
    record = {
        "executable": str(executable),
        "returncode": process.returncode,
        "started_utc": started,
        "seconds": round(seconds, 2),
        "deck_sha256": deck_digest(run_dir),
    }
    (run_dir / RUN_RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return RunResult(run_dir, process.returncode, seconds)


def run_talys(
    run_dirs: Iterable[Path], executable: Path, *, jobs: int, force: bool = False
) -> list[RunResult]:
    """Run TALYS for every directory, ``jobs`` at a time; skip complete runs unless ``force``.

    Progress is logged at INFO about every 2 % (with an estimate of the remaining time),
    each run at DEBUG. A non-zero exit status is logged as a WARNING; TALYS's own error
    messages (it exits with 0 after "TALYS-error") are found by the checker.
    """
    dirs = list(run_dirs)
    todo = [d for d in dirs if force or not is_complete(d)]
    log.info(
        "TALYS {}: {} runs, {} already complete, {} to run with {} parallel jobs",
        executable,
        len(dirs),
        len(dirs) - len(todo),
        len(todo),
        jobs,
    )
    results: list[RunResult] = []
    if not todo:
        return results
    report_every = max(1, len(todo) // 50)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(_run_one, d, executable): d for d in todo}
        for i, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            log.debug(
                "{}: exit {} after {:.1f} s", result.run_dir, result.returncode, result.seconds
            )
            if result.returncode != 0:
                log.warning("TALYS exited with status {} in {}", result.returncode, result.run_dir)
            if i % report_every == 0 or i == len(todo):
                elapsed = time.perf_counter() - start
                remaining = elapsed / i * (len(todo) - i)
                log.info(
                    "TALYS progress: {}/{} runs ({:.0f} %), {:.0f} min elapsed, ~{:.0f} min left",
                    format_count(i),
                    format_count(len(todo)),
                    100 * i / len(todo),
                    elapsed / 60,
                    remaining / 60,
                )
    return results
