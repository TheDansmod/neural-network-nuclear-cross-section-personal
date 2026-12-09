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

"""Read photoneutron cross sections from the IAEA ``exfor_json`` representation of EXFOR.

Why ``exfor_json`` and not ``exfortables_py``: the observable tables of ``exfortables_py``
omit summed reactions such as ``((G,N)+(G,N+P))``, which is how the classic Saclay and
Livermore "(gamma,1n)" cross sections are coded, and they omit ~19% of the relevant
entries. ``exfor_json`` keeps every subentry, the reaction algebra and the BIB metadata
(institute, incident photon source, ...) needed for source-dependent normalisation.

Every data point is extracted together with the reaction modifiers, so the selection of
what counts as a total (gamma,n) cross section is made explicitly (and reported) in
:mod:`nn_nuclear_xs.datasets.photoneutron`, not hidden in the reader.
"""

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log

from nn_nuclear_xs.config.data import DataConfig
from nn_nuclear_xs.physics.nuclide import parse_exfor_nuclide
from nn_nuclear_xs.sources.download import sparse_git_checkout
from nn_nuclear_xs.utils.logging_helpers import format_count

# how often (in files) progress is reported at DEBUG level while parsing
_PROGRESS_EVERY_N_FILES = 250


class Quantity(StrEnum):
    """Photoneutron quantities extracted from EXFOR."""

    GN = "gn"  # (G,N): total (gamma,n) cross section
    GN_NP = "gn+gnp"  # (G,N)+(G,N+P): "(gamma,1n)" of positron-annihilation experiments
    XN = "xn"  # (G,X)0-NN-1: neutron yield, sigma(g,n) + 2 sigma(g,2n) + ...
    SN = "sn"  # (G,X)0-NN-1,UNW or (G,SN): sigma(g,n) + sigma(g,2n) + ...
    G2N = "g2n"  # (G,2N): used only for the transitional-multiplicity checks


ENERGY_UNITS: dict[str, float] = {"MEV": 1.0, "KEV": 1.0e-3, "EV": 1.0e-6}
_TOTAL_ERROR_HEADS = ("ERR-T", "DATA-ERR")
_PARTIAL_ERROR_PREFIXES = ("ERR-S", "ERR-SYS", "ERR-", "DATA-ERR")


@dataclass(frozen=True)
class ReactionClass:
    """Classification of one EXFOR reaction (one subentry pointer)."""

    quantity: Quantity | None
    reason: str  # why it was rejected ("" if accepted)
    z: int = 0
    a: int = 0
    sf8: str | None = None
    sf9: str | None = None


def fetch_exfor_json(config: DataConfig) -> Path:
    """Sparse-checkout the photonuclear EXFOR areas of exfor_json at the pinned commit."""
    src = config.exfor_json
    # EXFOR entry numbers start with the area letter; G/K/L/M hold the photonuclear data
    patterns = [f"/json/{area}*/" for area in src.areas]
    log.info(
        "EXFOR (exfor_json) areas {} at commit {} -> {}",
        ", ".join(src.areas),
        src.commit[:12],
        config.paths.exfor_json_dir,
    )
    return sparse_git_checkout(src.repo_url, src.commit, patterns, config.paths.exfor_json_dir)


def _leaf_quantity(child: Mapping[str, Any]) -> tuple[Quantity | None, str]:  # noqa: PLR0911 - one return per EXFOR rule
    """Quantity of one elementary EXFOR reaction (``target(G,process)residual,SF5,SF6``).

    The EXFOR REACTION code is split into "sub-fields": SF4 is the residual nucleus,
    SF5 a branch (e.g. PAR for partial), SF6 the quantity (SIG = cross section),
    SF8 a modifier (e.g. BRS for bremsstrahlung-unfolded) and SF9 the data type
    (e.g. EVAL, DERIV). Returns the accepted quantity, or ``None`` and the reason.
    """
    process = child.get("process") or ""
    sf4 = (child.get("sf4") or "").strip()
    sf5 = child.get("sf5")
    if not process.startswith("G,"):
        return None, "not photon-induced"
    outgoing = process.removeprefix("G,")
    if child.get("sf6") != "SIG":
        return None, f"quantity {child.get('sf6')} is not SIG"
    residual = parse_exfor_nuclide(sf4)
    if outgoing in {"N", "N+P", "2N"}:
        if residual is not None and residual.isomer is not None:
            return None, "partial: isomer/level-specific residual"
        if sf5 is not None:
            return None, f"partial: branch {sf5}"
        return {"N": Quantity.GN, "N+P": None, "2N": Quantity.G2N}[outgoing], ""
    if outgoing == "X" and sf4 == "0-NN-1":
        if sf5 is None:
            return Quantity.XN, ""
        if sf5 == "UNW":
            return Quantity.SN, ""
        return None, f"neutron production with branch {sf5}"
    if outgoing == "SN":
        return (Quantity.SN, "") if sf5 is None else (None, f"partial: branch {sf5}")
    return None, f"process {process} not used"


def classify_reaction(reaction: Mapping[str, Any]) -> ReactionClass:  # noqa: PLR0911 - one return per EXFOR rule
    """Classify an exfor_json reaction record (one pointer of a subentry)."""
    children = reaction.get("children") or []
    if not children:
        return ReactionClass(None, "no reaction")
    targets = {c.get("target") for c in children}
    if len(targets) != 1:
        first = parse_exfor_nuclide(children[0].get("target") or "")
        z, a = (first.z, first.a) if first else (0, 0)
        return ReactionClass(None, "several targets (ratio to another nuclide)", z, a)
    target = parse_exfor_nuclide(targets.pop() or "")
    if target is None:
        return ReactionClass(None, "unparsable target")
    if target.a == 0:
        return ReactionClass(None, "natural (elemental) target", target.z, 0)
    sf8 = {c.get("sf8") for c in children}
    sf9 = {c.get("sf9") for c in children}
    common = {"z": target.z, "a": target.a, "sf8": sf8.pop(), "sf9": sf9.pop()}
    operator = reaction.get("operator")

    if operator is None and len(children) == 1:
        quantity, reason = _leaf_quantity(children[0])
        if quantity is None and children[0].get("process") == "G,N+P":
            reason = "(G,N+P) alone"
        return ReactionClass(quantity, reason, **common)
    if operator == "Add":
        processes = sorted(c.get("process") for c in children)
        if processes in (["G,N", "G,N+P"], ["G,2N", "G,2N+P"]):
            leaves = [_leaf_quantity(c) for c in children]
            bad = [r for q, r in leaves if r and not r.startswith("process")]
            if any(c.get("sf6") != "SIG" for c in children) or bad:
                return ReactionClass(None, f"sum with partial component: {bad}", **common)
            quantity = Quantity.GN_NP if processes[0] == "G,N" else Quantity.G2N
            return ReactionClass(quantity, "", **common)
        return ReactionClass(None, f"sum of {processes}", **common)
    return ReactionClass(None, f"reaction combination: {operator}", **common)


def _split_head(head: str) -> tuple[str, str]:
    """Split an EXFOR heading (10 characters of name + 1 character of pointer)."""
    return head[:10].strip(), head[10:].strip()


@dataclass(frozen=True)
class _Columns:
    names: list[str]
    pointers: list[str]
    units: list[str]
    cells: list[list[float | None]]  # column-major

    @classmethod
    def from_block(cls, block: Mapping[str, Any] | None) -> "_Columns":
        if not block:
            return cls([], [], [], [])
        split = [_split_head(h) for h in block.get("heads", [])]
        return cls(
            [s[0] for s in split],
            [s[1] for s in split],
            [str(u).strip().upper() for u in block.get("units", [])],
            block.get("data", []),
        )

    def find(self, names: Sequence[str], pointer: str) -> list[int]:
        """Return the indices of columns named ``names`` that apply to ``pointer``."""
        return [
            i
            for i, (n, p) in enumerate(zip(self.names, self.pointers, strict=True))
            if n in names and p in {"", pointer}
        ]


def _value(column: list[float | None], row: int) -> float | None:
    if len(column) == 1:  # COMMON: one value for all rows
        return column[0]
    return column[row] if row < len(column) else None


def _abs_error(value: float | None, unit: str, sigma: float) -> float | None:
    """Convert an error value to mb (``None`` if not interpretable)."""
    if value is None or not math.isfinite(value):
        return None
    if unit == "PER-CENT":
        return abs(value) / 100.0 * abs(sigma)
    if unit in {"MB", "B", "MILLI-B", "MICRO-B"}:
        return abs(value) * {"MB": 1.0, "MILLI-B": 1.0, "B": 1.0e3, "MICRO-B": 1.0e-3}[unit]
    return None


def _total_uncertainty(  # noqa: C901 - mirrors the EXFOR error conventions
    data: _Columns, common: _Columns, pointer: str, row: int, sigma: float
) -> tuple[float | None, str]:
    """Total uncertainty of one point and how it was obtained.

    ERR-T (total) is preferred, then DATA-ERR; otherwise available partial errors
    (statistical, systematic, ERR-n) are combined in quadrature.
    """
    for block in (data, common):
        for head in _TOTAL_ERROR_HEADS:
            for i in block.find([head], pointer):
                err = _abs_error(_value(block.cells[i], row), block.units[i], sigma)
                if err is not None:
                    return err, head.lower()
        plus = block.find(["+ERR-T"], pointer)
        minus = block.find(["-ERR-T"], pointer)
        if plus and minus:
            e_p = _abs_error(_value(block.cells[plus[0]], row), block.units[plus[0]], sigma)
            e_m = _abs_error(_value(block.cells[minus[0]], row), block.units[minus[0]], sigma)
            if e_p is not None and e_m is not None:
                return 0.5 * (e_p + e_m), "err-t-asym"
    partial: list[float] = []
    kinds: set[str] = set()
    for block in (data, common):
        for i, name in enumerate(block.names):
            if block.pointers[i] not in {"", pointer}:
                continue
            if name.startswith(_PARTIAL_ERROR_PREFIXES) and name not in _TOTAL_ERROR_HEADS:
                err = _abs_error(_value(block.cells[i], row), block.units[i], sigma)
                if err is not None:
                    partial.append(err)
                    kinds.add("stat" if name == "ERR-S" else "other")
    if partial:
        return math.sqrt(sum(e * e for e in partial)), (
            "stat-only" if kinds == {"stat"} else "partial-sum"
        )
    return None, "none"


def energy_heading(data: _Columns, common: _Columns, pointer: str) -> str:
    """How the incident energy of a data set is given.

    ``EN``: photon energy (monoenergetic, quasi-monoenergetic or unfolded data);
    ``EN-BIN``: an EN-MIN/EN-MAX bin; ``EN-MAX``: only a bremsstrahlung end-point energy,
    i.e. a flux-averaged quantity, not sigma(E); ``""``: no usable energy.
    """
    if data.find(["EN", "EN-MEAN"], pointer) or common.find(["EN", "EN-MEAN"], pointer):
        return "EN"
    if data.find(["EN-MIN"], pointer) and data.find(["EN-MAX"], pointer):
        return "EN-BIN"
    if data.find(["EN-MAX"], pointer) or common.find(["EN-MAX"], pointer):
        return "EN-MAX"
    return ""


def _energy(
    data: _Columns, common: _Columns, pointer: str, row: int
) -> tuple[float | None, float | None]:
    """Incident energy (MeV) and its uncertainty/resolution (MeV) for one row."""
    for block in (data, common):
        cols = block.find(["EN", "EN-MEAN"], pointer)
        if cols:
            i = cols[0]
            val = _value(block.cells[i], row)
            if val is not None and block.units[i] in ENERGY_UNITS:
                energy = val * ENERGY_UNITS[block.units[i]]
                return energy, _energy_error(data, common, pointer, row, energy)
    lo = data.find(["EN-MIN"], pointer)
    hi = data.find(["EN-MAX"], pointer)
    if lo and hi:  # an energy bin (EN-MAX alone is a bremsstrahlung end-point: not usable)
        e_lo, e_hi = _value(data.cells[lo[0]], row), _value(data.cells[hi[0]], row)
        f_lo, f_hi = ENERGY_UNITS.get(data.units[lo[0]]), ENERGY_UNITS.get(data.units[hi[0]])
        if e_lo is not None and e_hi is not None and f_lo is not None and f_hi is not None:
            lo_mev, hi_mev = e_lo * f_lo, e_hi * f_hi
            return 0.5 * (lo_mev + hi_mev), 0.5 * abs(hi_mev - lo_mev)
    return None, None


def _energy_error(
    data: _Columns, common: _Columns, pointer: str, row: int, energy: float
) -> float | None:
    for block in (data, common):
        for name, scale in (
            ("EN-ERR", 1.0),
            ("EN-RSL-HW", 1.0),
            ("EN-RSL", 1.0),
            ("EN-RSL-FW", 0.5),
        ):
            for i in block.find([name], pointer):
                val = _value(block.cells[i], row)
                if val is None:
                    continue
                unit = block.units[i]
                if unit == "PER-CENT":
                    return abs(val) / 100.0 * energy * scale
                if unit in ENERGY_UNITS:
                    return abs(val) * ENERGY_UNITS[unit] * scale
    return None


def _codes(items: list[dict[str, Any]] | None) -> str:
    return ";".join(sorted({str(x.get("x4_code")) for x in items or [] if x.get("x4_code")}))


def _conditions(entry: Mapping[str, Any], subentry: str, pointer: str, key: str) -> str:
    """BIB keyword codes, most specific (subentry/pointer) first, else entry level."""
    conds = entry.get("experimental_conditions", {})
    for sub in (subentry, "001"):
        block = conds.get(sub) or {}
        for ptr in (pointer, "0"):
            value = _codes((block.get(ptr) or {}).get(key))
            if value:
                return value
    return ""


def _entry_metadata(entry: Mapping[str, Any]) -> dict[str, Any]:
    bib = entry.get("bib_record") or {}
    years = [
        int(r["publication_year"]) for r in bib.get("references", []) if r.get("publication_year")
    ]
    authors = bib.get("authors") or []
    return {
        "institute": _codes(bib.get("institutes")),
        "facility_bib": _codes(bib.get("facilities")),
        "year": min(years) if years else None,
        "first_author": authors[0]["name"] if authors else "",
        "title": bib.get("title") or "",
    }


def iter_entry_points(entry: Mapping[str, Any], config: DataConfig) -> Iterator[dict[str, Any]]:
    """Yield one record per data point of the photoneutron subentries of an entry."""
    meta = _entry_metadata(entry)
    units = config.selection.accepted_data_units
    for subentry, pointers in (entry.get("reactions") or {}).items():
        for pointer, reaction in pointers.items():
            rclass = classify_reaction(reaction)
            if rclass.quantity is None or not (
                config.scope.z_min <= rclass.z <= config.scope.z_max
            ):
                continue
            tables = (entry.get("data_tables") or {}).get(subentry) or {}
            data, common = (
                _Columns.from_block(tables.get("data")),
                _Columns.from_block(tables.get("common")),
            )
            data_cols = data.find(["DATA"], pointer)
            if not data_cols:
                log.debug("{}.{}.{}: no DATA column", entry["entry"], subentry, pointer)
                continue
            col = data_cols[0]
            unit = data.units[col]
            dataset_id = f"{entry['entry']}-{subentry}-{pointer}"
            base = {
                "dataset_id": dataset_id,
                "entry": entry["entry"],
                "subentry": subentry,
                "pointer": pointer,
                "quantity": rclass.quantity.value,
                "z": rclass.z,
                "a": rclass.a,
                "reaction_code": reaction.get("x4_code", ""),
                "sf8": rclass.sf8 or "",
                "sf9": rclass.sf9 or "",
                "data_unit": unit,
                "energy_heading": energy_heading(data, common, pointer),
                "inc_source": _conditions(entry, subentry, pointer, "inc-source"),
                "facility": _conditions(entry, subentry, pointer, "facility"),
                "method": _conditions(entry, subentry, pointer, "method"),
                "status": _conditions(entry, subentry, pointer, "status"),
                **meta,
            }
            factor = units.get(unit)
            n_rows = max((len(c) for c in data.cells), default=0)
            log.debug(
                "{}: {} on {}-{} ({}), {} rows, unit {}{}, energy given as {}, source {}",
                dataset_id,
                rclass.quantity.value,
                rclass.z,
                rclass.a,
                reaction.get("x4_code", ""),
                n_rows,
                unit,
                "" if factor is not None else " (not an absolute cross section)",
                base["energy_heading"] or "nothing usable",
                base["inc_source"] or "unknown",
            )
            for row in range(n_rows):
                raw = _value(data.cells[col], row)
                energy, d_energy = _energy(data, common, pointer, row)
                sigma = None if (raw is None or factor is None) else raw * factor
                d_sigma, unc_kind = (
                    _total_uncertainty(data, common, pointer, row, sigma)
                    if sigma is not None
                    else (None, "none")
                )
                log.trace(
                    "{} row {}: E={} MeV, sigma={} +- {} mb ({})",
                    dataset_id,
                    row,
                    energy,
                    sigma,
                    d_sigma,
                    unc_kind,
                )
                yield {
                    **base,
                    "row": row,
                    "energy_mev": energy,
                    "d_energy_mev": d_energy,
                    "sigma_mb": sigma,
                    "d_sigma_mb": d_sigma,
                    "unc_kind": unc_kind,
                }


def read_exfor_photoneutron(config: DataConfig) -> pd.DataFrame:
    """Parse all fetched exfor_json entries into a long table of photoneutron data points."""
    root = config.paths.exfor_json_dir / "json"
    files = sorted(root.glob("*/*.json"))
    if not files:
        msg = f"No exfor_json files under {root}; run the fetch step first"
        raise FileNotFoundError(msg)
    log.info("Parsing {} EXFOR entries under {}", len(files), root)
    records: list[dict[str, Any]] = []
    for i, path in enumerate(files, start=1):
        entry = json.loads(path.read_text(encoding="utf-8"))
        records.extend(iter_entry_points(entry, config))
        if i % _PROGRESS_EVERY_N_FILES == 0:
            log.debug("... {}/{} entries parsed, {} points so far", i, len(files), len(records))
    frame = pd.DataFrame.from_records(records)
    log.info(
        "Parsed {} points in {} subentries from {} EXFOR entries",
        format_count(len(frame)),
        frame["dataset_id"].nunique() if len(frame) else 0,
        len(files),
    )
    if len(frame):
        per_quantity = frame.groupby("quantity")["dataset_id"].agg(["size", "nunique"])
        for quantity, counts in per_quantity.iterrows():
            log.info(
                "  quantity {}: {} points in {} data sets",
                quantity,
                format_count(int(counts["size"])),
                int(counts["nunique"]),
            )
    return frame


def reaction_census(config: DataConfig) -> pd.DataFrame:
    """Every photonuclear reaction on an in-scope target, with its classification.

    Used to report what was rejected and why (e.g. partial or flux-averaged data).
    """
    rows = []
    for path in sorted((config.paths.exfor_json_dir / "json").glob("*/*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        for subentry, pointers in (entry.get("reactions") or {}).items():
            for pointer, reaction in pointers.items():
                rclass = classify_reaction(reaction)
                if not (config.scope.z_min <= rclass.z <= config.scope.z_max):
                    continue
                rows.append(
                    {
                        "dataset_id": f"{entry['entry']}-{subentry}-{pointer}",
                        "z": rclass.z,
                        "a": rclass.a,
                        "reaction_code": reaction.get("x4_code", ""),
                        "quantity": rclass.quantity.value if rclass.quantity else "",
                        "reject_reason": rclass.reason,
                    }
                )
    census = pd.DataFrame(rows)
    if census.empty:
        log.warning("Reaction census is empty: no photonuclear reactions in scope")
        return census
    accepted = census["reject_reason"] == ""
    log.info(
        "Reaction census: {} photonuclear reactions on targets in scope, {} accepted as "
        "photoneutron quantities, {} not used",
        format_count(len(census)),
        format_count(int(accepted.sum())),
        format_count(int((~accepted).sum())),
    )
    # the most frequent reasons, so a reader sees *why* data are not used
    for reason, count in census.loc[~accepted, "reject_reason"].value_counts().head(10).items():
        log.debug("  not used ({} reactions): {}", count, reason)
    return census
