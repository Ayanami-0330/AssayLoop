"""ChEMBL RDKit chemical curation and two-layer InChIKey audit utilities.

This module separates pure-Python auditing, parsing, and statistical routines from
lazy-imported RDKit and ``chembl_structure_pipeline`` standardization calls so that
logic unit tests run cleanly on lightweight workstations while full chemical curation
runs in cloud CPU environments.
"""

from __future__ import annotations

import itertools
import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

RecordOutcome = Literal["valid_organic", "chembl_excluded", "invalid_smiles"]
StereoSpecStatus = Literal["achiral_none", "fully_specified", "partially_specified", "unspecified"]
Group14Class = Literal["singleton_14", "distinct_stereoisomer_14", "ambiguous_collision_14"]
StereoisomerPairType = Literal["enantiomer_pair", "diastereomer_or_geometric_pair"]

ACHIRAL_BLOCK2 = "UHFFFAOYSA"
DEFAULT_ZERO_TOL = 1e-12
DEFAULT_FLOOR_TOL = 1e-9
DEFAULT_T5_CANDIDATE_THRESHOLDS: tuple[float, ...] = (
    5.0,
    8.6,
    10.0,
    15.0,
    18.9,
    20.0,
    23.6,
    25.0,
)
DEFAULT_QUANTILES: tuple[tuple[str, float], ...] = (
    ("min", 0.0),
    ("p05", 0.05),
    ("p10", 0.10),
    ("p15", 0.15),
    ("p20", 0.20),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("p95", 0.95),
    ("max", 1.0),
)


def parse_inchikey_blocks(inchikey: str) -> tuple[str, str, str]:
    """Split a 27-character Standard InChIKey into (block1_14, block2_10, block3_1)."""
    if not isinstance(inchikey, str):
        raise ValueError(f"Expected string InChIKey, got {type(inchikey).__name__}.")
    cleaned = inchikey.strip()
    parts = cleaned.split("-")
    if len(parts) != 3:
        raise ValueError(f"InChIKey must contain 3 hyphen-separated blocks, got '{cleaned}'.")
    lengths = tuple(len(part) for part in parts)
    if lengths != (14, 10, 1):
        raise ValueError(
            f"InChIKey block lengths must be (14, 10, 1), got {lengths} for '{cleaned}'."
        )
    if not all(part.isalnum() and part.upper() == part for part in parts):
        raise ValueError(f"InChIKey blocks must be uppercase alphanumeric, got '{cleaned}'.")
    return parts[0], parts[1], parts[2]


@dataclass(frozen=True)
class InChILayers:
    """Top-level structural and stereochemical layers extracted from a Standard InChI."""

    formula: str = ""
    connectivity: str = ""
    hydrogens: str = ""
    charge: str = ""
    proton: str = ""
    double_bond: str = ""
    tetrahedral: str = ""
    stereo_inversion: str = ""
    stereo_type: str = ""
    isotope: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "formula": self.formula,
            "connectivity": self.connectivity,
            "hydrogens": self.hydrogens,
            "charge": self.charge,
            "proton": self.proton,
            "double_bond": self.double_bond,
            "tetrahedral": self.tetrahedral,
            "stereo_inversion": self.stereo_inversion,
            "stereo_type": self.stereo_type,
            "isotope": self.isotope,
        }


_INCHI_LAYER_FIELD_MAP: dict[str, str] = {
    "c": "connectivity",
    "h": "hydrogens",
    "q": "charge",
    "p": "proton",
    "b": "double_bond",
    "t": "tetrahedral",
    "m": "stereo_inversion",
    "s": "stereo_type",
    "i": "isotope",
}


def parse_standard_inchi_layers(inchi: str) -> InChILayers:
    """Parse top-level layers from a Standard InChI string beginning with 'InChI=1S/'."""
    if not isinstance(inchi, str):
        raise ValueError(f"Expected string Standard InChI, got {type(inchi).__name__}.")
    cleaned = inchi.strip()
    prefix = "InChI=1S/"
    if not cleaned.startswith(prefix):
        raise ValueError(f"Standard InChI must start with '{prefix}', got '{cleaned[:32]}'.")
    tokens = cleaned[len(prefix) :].split("/")
    formula = tokens[0]
    layer_values: dict[str, str] = {"formula": formula}
    for token in tokens[1:]:
        if not token:
            continue
        key = token[0]
        field_name = _INCHI_LAYER_FIELD_MAP.get(key)
        if field_name is not None:
            layer_values[field_name] = token[1:]
    return InChILayers(**layer_values)


@dataclass(frozen=True)
class StereoProfile:
    """Counts of potential and specified stereochemical elements detected by RDKit."""

    total_potential: int
    specified_tetrahedral: int
    unspecified_tetrahedral: int
    specified_double_bond: int
    unspecified_double_bond: int
    specified_other: int
    unspecified_other: int

    @property
    def unspecified_total(self) -> int:
        return (
            self.unspecified_tetrahedral
            + self.unspecified_double_bond
            + self.unspecified_other
        )

    @property
    def specified_total(self) -> int:
        return self.specified_tetrahedral + self.specified_double_bond + self.specified_other

    @property
    def all_potential_specified(self) -> bool:
        return self.unspecified_total == 0

    @property
    def spec_status(self) -> StereoSpecStatus:
        if self.total_potential == 0:
            return "achiral_none"
        if self.unspecified_total == 0:
            return "fully_specified"
        if self.specified_total > 0:
            return "partially_specified"
        return "unspecified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_potential": self.total_potential,
            "specified_tetrahedral": self.specified_tetrahedral,
            "unspecified_tetrahedral": self.unspecified_tetrahedral,
            "specified_double_bond": self.specified_double_bond,
            "unspecified_double_bond": self.unspecified_double_bond,
            "specified_other": self.specified_other,
            "unspecified_other": self.unspecified_other,
            "specified_total": self.specified_total,
            "unspecified_total": self.unspecified_total,
            "all_potential_specified": self.all_potential_specified,
            "spec_status": self.spec_status,
        }


@dataclass(frozen=True)
class StandardizedRecord:
    """Curation result and provenance metadata for a single input assay row."""

    row_index: int
    record_id: str
    raw_smiles: str
    target_value: float
    record_outcome: RecordOutcome
    series_id: str | None = None
    date: str | None = None
    failure_reason: str | None = None
    standardized_smiles: str | None = None
    inchikey_27: str | None = None
    inchikey_14: str | None = None
    inchikey_block2: str | None = None
    inchikey_block3: str | None = None
    standard_inchi: str | None = None
    stereo_profile: StereoProfile | None = None
    excluded_by_chembl: bool = False
    num_raw_fragments: int = 0
    num_parent_fragments: int = 0
    is_mixture: bool = False
    is_organic: bool = False
    num_radical_electrons: int = 0
    formal_charge: int = 0
    has_permanent_charge: bool = False
    had_salt_or_solvent_stripped: bool = False
    had_isotope_stripped: bool = False
    had_charge_change: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_index": self.row_index,
            "record_id": self.record_id,
            "raw_smiles": self.raw_smiles,
            "target_value": self.target_value,
            "series_id": self.series_id,
            "date": self.date,
            "record_outcome": self.record_outcome,
            "failure_reason": self.failure_reason,
            "standardized_smiles": self.standardized_smiles,
            "inchikey_27": self.inchikey_27,
            "inchikey_14": self.inchikey_14,
            "inchikey_block2": self.inchikey_block2,
            "inchikey_block3": self.inchikey_block3,
            "standard_inchi": self.standard_inchi,
            "stereo_profile": self.stereo_profile.to_dict() if self.stereo_profile else None,
            "excluded_by_chembl": self.excluded_by_chembl,
            "num_raw_fragments": self.num_raw_fragments,
            "num_parent_fragments": self.num_parent_fragments,
            "is_mixture": self.is_mixture,
            "is_organic": self.is_organic,
            "num_radical_electrons": self.num_radical_electrons,
            "formal_charge": self.formal_charge,
            "has_permanent_charge": self.has_permanent_charge,
            "had_salt_or_solvent_stripped": self.had_salt_or_solvent_stripped,
            "had_isotope_stripped": self.had_isotope_stripped,
            "had_charge_change": self.had_charge_change,
        }


@dataclass(frozen=True)
class Entity27Summary:
    """Unique 27-character organic entity aggregated from Layer 1 valid records."""

    inchikey_27: str
    inchikey_14: str
    inchikey_block2: str
    inchikey_block3: str
    standardized_smiles: str
    standard_inchi: str
    stereo_profile: StereoProfile
    num_parent_fragments: int
    is_mixture: bool
    is_organic: bool
    has_permanent_charge: bool
    num_radical_electrons: int
    row_count: int
    row_indices: tuple[int, ...]
    record_ids: tuple[str, ...]
    target_values: tuple[float, ...]
    series_ids: tuple[str | None, ...]
    dates: tuple[str | None, ...]

    @property
    def target_mean(self) -> float:
        return float(statistics.fmean(self.target_values))

    @property
    def target_median(self) -> float:
        return float(statistics.median(self.target_values))

    def to_dict(self) -> dict[str, Any]:
        return {
            "inchikey_27": self.inchikey_27,
            "inchikey_14": self.inchikey_14,
            "inchikey_block2": self.inchikey_block2,
            "inchikey_block3": self.inchikey_block3,
            "standardized_smiles": self.standardized_smiles,
            "standard_inchi": self.standard_inchi,
            "stereo_profile": self.stereo_profile.to_dict(),
            "num_parent_fragments": self.num_parent_fragments,
            "is_mixture": self.is_mixture,
            "is_organic": self.is_organic,
            "has_permanent_charge": self.has_permanent_charge,
            "num_radical_electrons": self.num_radical_electrons,
            "row_count": self.row_count,
            "row_indices": list(self.row_indices),
            "record_ids": list(self.record_ids),
            "target_values": list(self.target_values),
            "target_mean": self.target_mean,
            "target_median": self.target_median,
            "series_ids": list(self.series_ids),
            "dates": list(self.dates),
        }


def _import_chemistry_libs() -> tuple[Any, Any, Any, Any]:
    from chembl_structure_pipeline import standardizer
    from chembl_structure_pipeline.exclude_flag import exclude_flag as chembl_exclude_flag
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem, standardizer, chembl_exclude_flag, RDLogger


def _build_stereo_profile(mol: Any, chem_module: Any) -> StereoProfile:
    stereo_items = chem_module.FindPotentialStereo(mol)
    spec_tet = 0
    unspec_tet = 0
    spec_db = 0
    unspec_db = 0
    spec_other = 0
    unspec_other = 0

    for item in stereo_items:
        is_specified = item.specified == chem_module.StereoSpecified.Specified
        if item.type == chem_module.StereoType.Atom_Tetrahedral:
            if is_specified:
                spec_tet += 1
            else:
                unspec_tet += 1
        elif item.type == chem_module.StereoType.Bond_Double:
            if is_specified:
                spec_db += 1
            else:
                unspec_db += 1
        else:
            if is_specified:
                spec_other += 1
            else:
                unspec_other += 1

    return StereoProfile(
        total_potential=len(stereo_items),
        specified_tetrahedral=spec_tet,
        unspecified_tetrahedral=unspec_tet,
        specified_double_bond=spec_db,
        unspecified_double_bond=unspec_db,
        specified_other=spec_other,
        unspecified_other=unspec_other,
    )


def standardize_smiles_chembl(raw_smiles: str | None) -> dict[str, Any]:
    """Apply Bento et al. (2020) ChEMBL RDKit standardization while preserving chirality.

    Routes metal/boron-excluded systems directly to ``chembl_excluded`` before strict
    organic sanitization so coordination complexes retain accurate provenance.
    Skips canonical tautomerization to protect author-assigned stereocenters.
    """
    chem_module, standardizer, chembl_exclude_flag, _ = _import_chemistry_libs()

    if raw_smiles is None or not str(raw_smiles).strip():
        return {
            "record_outcome": "invalid_smiles",
            "failure_reason": "empty_smiles",
            "excluded_by_chembl": False,
        }

    smi = str(raw_smiles).strip()
    mol = chem_module.MolFromSmiles(smi, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        return {
            "record_outcome": "invalid_smiles",
            "failure_reason": "parse_failed",
            "excluded_by_chembl": False,
        }

    num_raw_fragments = len(chem_module.GetMolFrags(mol))
    had_isotope_raw = any(atom.GetIsotope() != 0 for atom in mol.GetAtoms())
    raw_formal_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())

    excluded = bool(chembl_exclude_flag(mol, includeRDKitSanitization=False))
    if excluded:
        return _build_excluded_result(
            mol=mol,
            chem_module=chem_module,
            standardizer=standardizer,
            num_raw_fragments=num_raw_fragments,
            had_isotope_raw=had_isotope_raw,
            raw_formal_charge=raw_formal_charge,
        )

    try:
        std_mol = standardizer.standardize_mol(mol, check_exclusion=True, sanitize=True)
        parent_mol, parent_excluded = standardizer.get_parent_mol(
            std_mol, neutralize=True, check_exclusion=True
        )
    except Exception as exc:  # noqa: BLE001 — capture chemistry engine failures per record
        return {
            "record_outcome": "invalid_smiles",
            "failure_reason": f"standardization_error: {type(exc).__name__}: {exc}",
            "excluded_by_chembl": False,
            "num_raw_fragments": num_raw_fragments,
        }

    if parent_mol is None or parent_mol.GetNumAtoms() == 0:
        return {
            "record_outcome": "invalid_smiles",
            "failure_reason": "empty_parent_mol",
            "excluded_by_chembl": bool(parent_excluded),
            "num_raw_fragments": num_raw_fragments,
        }

    if bool(parent_excluded):
        return _build_excluded_result(
            mol=parent_mol,
            chem_module=chem_module,
            standardizer=None,
            num_raw_fragments=num_raw_fragments,
            had_isotope_raw=had_isotope_raw,
            raw_formal_charge=raw_formal_charge,
        )

    try:
        chem_module.SanitizeMol(parent_mol)
        chem_module.AssignStereochemistry(parent_mol, cleanIt=True, force=True)
        stereo_profile = _build_stereo_profile(parent_mol, chem_module)
        standardized_smiles = chem_module.MolToSmiles(
            parent_mol, isomericSmiles=True, canonical=True
        )
        standard_inchi = chem_module.MolToInchi(parent_mol)
        inchikey_27 = chem_module.MolToInchiKey(parent_mol)
        inchikey_14, inchikey_block2, inchikey_block3 = parse_inchikey_blocks(inchikey_27)
    except Exception as exc:  # noqa: BLE001 — capture InChI / sanitization failures per record
        return {
            "record_outcome": "invalid_smiles",
            "failure_reason": f"sanitization_or_inchi_error: {type(exc).__name__}: {exc}",
            "excluded_by_chembl": False,
            "num_raw_fragments": num_raw_fragments,
        }

    num_parent_fragments = len(chem_module.GetMolFrags(parent_mol))
    formal_charge = int(chem_module.GetFormalCharge(parent_mol))
    is_organic = any(atom.GetAtomicNum() == 6 for atom in parent_mol.GetAtoms())
    num_radical_electrons = sum(atom.GetNumRadicalElectrons() for atom in parent_mol.GetAtoms())

    return {
        "record_outcome": "valid_organic",
        "failure_reason": None,
        "standardized_smiles": standardized_smiles,
        "inchikey_27": inchikey_27,
        "inchikey_14": inchikey_14,
        "inchikey_block2": inchikey_block2,
        "inchikey_block3": inchikey_block3,
        "standard_inchi": standard_inchi,
        "stereo_profile": stereo_profile,
        "excluded_by_chembl": False,
        "num_raw_fragments": num_raw_fragments,
        "num_parent_fragments": num_parent_fragments,
        "is_mixture": num_parent_fragments > 1,
        "is_organic": is_organic,
        "num_radical_electrons": num_radical_electrons,
        "formal_charge": formal_charge,
        "has_permanent_charge": formal_charge != 0,
        "had_salt_or_solvent_stripped": num_parent_fragments < num_raw_fragments,
        "had_isotope_stripped": had_isotope_raw,
        "had_charge_change": formal_charge != raw_formal_charge,
    }


def _build_excluded_result(
    *,
    mol: Any,
    chem_module: Any,
    standardizer: Any | None,
    num_raw_fragments: int,
    had_isotope_raw: bool,
    raw_formal_charge: int,
) -> dict[str, Any]:
    """Capture best-effort provenance for ChEMBL-excluded metal/boron systems."""
    diag_mol = mol
    if standardizer is not None:
        try:
            parent_candidate, _ = standardizer.get_parent_mol(
                mol, neutralize=True, check_exclusion=True
            )
            if parent_candidate is not None and parent_candidate.GetNumAtoms() > 0:
                diag_mol = parent_candidate
        except Exception:  # noqa: BLE001 — diagnostic fallback keeps original excluded mol
            diag_mol = mol

    standardized_smiles: str | None = None
    standard_inchi: str | None = None
    inchikey_27: str | None = None
    inchikey_14: str | None = None
    inchikey_block2: str | None = None
    inchikey_block3: str | None = None

    try:
        standardized_smiles = chem_module.MolToSmiles(
            diag_mol, isomericSmiles=True, canonical=True
        )
    except Exception:  # noqa: BLE001
        standardized_smiles = None

    try:
        candidate_inchi = chem_module.MolToInchi(diag_mol)
        candidate_key = chem_module.MolToInchiKey(diag_mol)
        ik14, b2, b3 = parse_inchikey_blocks(candidate_key)
        standard_inchi = candidate_inchi
        inchikey_27 = candidate_key
        inchikey_14 = ik14
        inchikey_block2 = b2
        inchikey_block3 = b3
    except Exception:  # noqa: BLE001
        standard_inchi = None

    num_parent_fragments = len(chem_module.GetMolFrags(diag_mol))
    formal_charge = sum(atom.GetFormalCharge() for atom in diag_mol.GetAtoms())
    is_organic = any(atom.GetAtomicNum() == 6 for atom in diag_mol.GetAtoms())
    num_radical_electrons = sum(atom.GetNumRadicalElectrons() for atom in diag_mol.GetAtoms())

    return {
        "record_outcome": "chembl_excluded",
        "failure_reason": "chembl_exclude_flag",
        "standardized_smiles": standardized_smiles,
        "inchikey_27": inchikey_27,
        "inchikey_14": inchikey_14,
        "inchikey_block2": inchikey_block2,
        "inchikey_block3": inchikey_block3,
        "standard_inchi": standard_inchi,
        "stereo_profile": None,
        "excluded_by_chembl": True,
        "num_raw_fragments": num_raw_fragments,
        "num_parent_fragments": num_parent_fragments,
        "is_mixture": num_parent_fragments > 1,
        "is_organic": is_organic,
        "num_radical_electrons": num_radical_electrons,
        "formal_charge": formal_charge,
        "has_permanent_charge": formal_charge != 0,
        "had_salt_or_solvent_stripped": num_parent_fragments < num_raw_fragments,
        "had_isotope_stripped": had_isotope_raw,
        "had_charge_change": formal_charge != raw_formal_charge,
    }


def curate_records(
    rows: Sequence[dict[str, Any]],
    *,
    standardizer_fn: Callable[[str | None], dict[str, Any]] = standardize_smiles_chembl,
) -> list[StandardizedRecord]:
    """Standardize an ordered sequence of input assay rows into StandardizedRecord objects.

    Each item in ``rows`` must contain ``row_index``, ``record_id``, ``raw_smiles``, and
    ``target_value``, with optional ``series_id`` and ``date``.
    """
    records: list[StandardizedRecord] = []
    for item in rows:
        result = standardizer_fn(item["raw_smiles"])
        records.append(
            StandardizedRecord(
                row_index=int(item["row_index"]),
                record_id=str(item["record_id"]),
                raw_smiles="" if item["raw_smiles"] is None else str(item["raw_smiles"]),
                target_value=float(item["target_value"]),
                series_id=item.get("series_id"),
                date=item.get("date"),
                record_outcome=result["record_outcome"],
                failure_reason=result.get("failure_reason"),
                standardized_smiles=result.get("standardized_smiles"),
                inchikey_27=result.get("inchikey_27"),
                inchikey_14=result.get("inchikey_14"),
                inchikey_block2=result.get("inchikey_block2"),
                inchikey_block3=result.get("inchikey_block3"),
                standard_inchi=result.get("standard_inchi"),
                stereo_profile=result.get("stereo_profile"),
                excluded_by_chembl=bool(result.get("excluded_by_chembl", False)),
                num_raw_fragments=int(result.get("num_raw_fragments", 0)),
                num_parent_fragments=int(result.get("num_parent_fragments", 0)),
                is_mixture=bool(result.get("is_mixture", False)),
                is_organic=bool(result.get("is_organic", False)),
                num_radical_electrons=int(result.get("num_radical_electrons", 0)),
                formal_charge=int(result.get("formal_charge", 0)),
                has_permanent_charge=bool(result.get("has_permanent_charge", False)),
                had_salt_or_solvent_stripped=bool(result.get("had_salt_or_solvent_stripped", False)),
                had_isotope_stripped=bool(result.get("had_isotope_stripped", False)),
                had_charge_change=bool(result.get("had_charge_change", False)),
            )
        )
    return records


def _is_hit(value: float, threshold: float, operator: str) -> bool:
    if operator == ">=":
        return value >= threshold
    if operator == ">":
        return value > threshold
    if operator == "<=":
        return value <= threshold
    if operator == "<":
        return value < threshold
    raise ValueError(f"Unsupported threshold operator '{operator}'.")


def _compute_pair_target_diff(val_a: float, val_b: float) -> dict[str, Any]:
    abs_diff = abs(val_a - val_b)
    fold_change: float | None = None
    abs_log10_diff: float | None = None
    if val_a > 0.0 and val_b > 0.0:
        hi = max(val_a, val_b)
        lo = min(val_a, val_b)
        fold_change = hi / lo
        abs_log10_diff = abs(math.log10(val_a) - math.log10(val_b))
    return {
        "abs_target_diff": abs_diff,
        "fold_change": fold_change,
        "abs_log10_diff": abs_log10_diff,
    }


def classify_stereoisomer_pair(
    layers_a: InChILayers,
    layers_b: InChILayers,
) -> StereoisomerPairType:
    """Classify two explicit single-component stereoisomers from Standard InChI layers."""
    if (
        bool(layers_a.tetrahedral)
        and layers_a.tetrahedral == layers_b.tetrahedral
        and layers_a.double_bond == layers_b.double_bond
        and layers_a.stereo_type == "1"
        and layers_b.stereo_type == "1"
        and {layers_a.stereo_inversion, layers_b.stereo_inversion} == {"0", "1"}
    ):
        return "enantiomer_pair"
    return "diastereomer_or_geometric_pair"


def _ambiguous_stereo_reason(
    entities: Sequence[Entity27Summary],
    parsed_layers: Sequence[InChILayers],
) -> str:
    statuses = [entity.stereo_profile.spec_status for entity in entities]
    has_unspecified = any(status == "unspecified" for status in statuses)
    has_specified_or_partial = any(
        status in {"fully_specified", "partially_specified"} for status in statuses
    )
    if has_unspecified and has_specified_or_partial:
        return "chiral_vs_unspecified_stereo"
    if any(status == "partially_specified" for status in statuses):
        return "partial_vs_specified_stereo"
    if any(
        entity.inchikey_block2 == ACHIRAL_BLOCK2 or not (layers.tetrahedral or layers.double_bond)
        for entity, layers in zip(entities, parsed_layers)
    ):
        return "tautomer_or_achiral_block2_collision"
    return "other_block2_collision"


def classify_14_group_entities(entities: Sequence[Entity27Summary]) -> dict[str, Any]:
    """Classify distinct 27-char organic entities that share a 14-char connectivity block."""
    if not entities:
        raise ValueError("entities must contain at least one Entity27Summary.")

    skeleton_14 = entities[0].inchikey_14
    if any(entity.inchikey_14 != skeleton_14 for entity in entities):
        raise ValueError("All entities passed to classify_14_group_entities must share inchikey_14.")

    if len(entities) == 1:
        return {
            "inchikey_14": skeleton_14,
            "group_class": "singleton_14",
            "reason": "unique_skeleton",
            "entity_count": 1,
            "entities": [entity.to_dict() for entity in entities],
            "pair_details": [],
        }

    block3_values = {entity.inchikey_block3 for entity in entities}
    if len(block3_values) > 1:
        return {
            "inchikey_14": skeleton_14,
            "group_class": "ambiguous_collision_14",
            "reason": "protonation_mismatch",
            "entity_count": len(entities),
            "entities": [entity.to_dict() for entity in entities],
            "pair_details": [],
        }

    if any(entity.num_parent_fragments > 1 for entity in entities):
        return {
            "inchikey_14": skeleton_14,
            "group_class": "ambiguous_collision_14",
            "reason": "multicomponent_14_collision",
            "entity_count": len(entities),
            "entities": [entity.to_dict() for entity in entities],
            "pair_details": [],
        }

    parsed_layers = [parse_standard_inchi_layers(entity.standard_inchi) for entity in entities]
    isotope_layers = {layers.isotope for layers in parsed_layers}
    if len(isotope_layers) > 1:
        return {
            "inchikey_14": skeleton_14,
            "group_class": "ambiguous_collision_14",
            "reason": "isotope_difference_14",
            "entity_count": len(entities),
            "entities": [entity.to_dict() for entity in entities],
            "pair_details": [],
        }

    block2_values = [entity.inchikey_block2 for entity in entities]
    all_distinct_block2 = len(set(block2_values)) == len(entities)
    all_explicit_single = all(
        entity.num_parent_fragments == 1
        and entity.stereo_profile is not None
        and entity.stereo_profile.all_potential_specified
        and entity.inchikey_block2 != ACHIRAL_BLOCK2
        and bool(layers.tetrahedral or layers.double_bond)
        for entity, layers in zip(entities, parsed_layers)
    )

    if all_explicit_single and all_distinct_block2:
        pair_details: list[dict[str, Any]] = []
        for (ent_a, lay_a), (ent_b, lay_b) in itertools.combinations(
            zip(entities, parsed_layers), 2
        ):
            pair_type = classify_stereoisomer_pair(lay_a, lay_b)
            diff_metrics = _compute_pair_target_diff(ent_a.target_mean, ent_b.target_mean)
            pair_details.append(
                {
                    "inchikey_27_a": ent_a.inchikey_27,
                    "inchikey_27_b": ent_b.inchikey_27,
                    "record_ids_a": list(ent_a.record_ids),
                    "record_ids_b": list(ent_b.record_ids),
                    "row_count_a": ent_a.row_count,
                    "row_count_b": ent_b.row_count,
                    "target_mean_a": ent_a.target_mean,
                    "target_mean_b": ent_b.target_mean,
                    "pair_type": pair_type,
                    **diff_metrics,
                }
            )
        return {
            "inchikey_14": skeleton_14,
            "group_class": "distinct_stereoisomer_14",
            "reason": "explicit_stereoisomers",
            "entity_count": len(entities),
            "entities": [entity.to_dict() for entity in entities],
            "pair_details": pair_details,
        }

    return {
        "inchikey_14": skeleton_14,
        "group_class": "ambiguous_collision_14",
        "reason": _ambiguous_stereo_reason(entities, parsed_layers),
        "entity_count": len(entities),
        "entities": [entity.to_dict() for entity in entities],
        "pair_details": [],
    }


def _aggregate_entities_27(valid_records: Sequence[StandardizedRecord]) -> list[Entity27Summary]:
    grouped: dict[str, list[StandardizedRecord]] = {}
    for rec in valid_records:
        if rec.inchikey_27 is None:
            raise ValueError(f"Valid organic record '{rec.record_id}' is missing inchikey_27.")
        grouped.setdefault(rec.inchikey_27, []).append(rec)

    entities: list[Entity27Summary] = []
    for ik27 in sorted(grouped.keys()):
        group = sorted(grouped[ik27], key=lambda item: item.row_index)
        first = group[0]
        if (
            first.inchikey_14 is None
            or first.inchikey_block2 is None
            or first.inchikey_block3 is None
            or first.standardized_smiles is None
            or first.standard_inchi is None
            or first.stereo_profile is None
        ):
            raise ValueError(f"Valid organic entity '{ik27}' is missing required identity fields.")
        entities.append(
            Entity27Summary(
                inchikey_27=ik27,
                inchikey_14=first.inchikey_14,
                inchikey_block2=first.inchikey_block2,
                inchikey_block3=first.inchikey_block3,
                standardized_smiles=first.standardized_smiles,
                standard_inchi=first.standard_inchi,
                stereo_profile=first.stereo_profile,
                num_parent_fragments=first.num_parent_fragments,
                is_mixture=any(rec.is_mixture for rec in group),
                is_organic=all(rec.is_organic for rec in group),
                has_permanent_charge=any(rec.has_permanent_charge for rec in group),
                num_radical_electrons=max(rec.num_radical_electrons for rec in group),
                row_count=len(group),
                row_indices=tuple(rec.row_index for rec in group),
                record_ids=tuple(rec.record_id for rec in group),
                target_values=tuple(rec.target_value for rec in group),
                series_ids=tuple(rec.series_id for rec in group),
                dates=tuple(rec.date for rec in group),
            )
        )
    return entities


def audit_split_records(
    records: Sequence[StandardizedRecord],
    *,
    split_name: str,
    hit_threshold: float | None = None,
    threshold_operator: str | None = None,
) -> tuple[dict[str, Any], list[Entity27Summary]]:
    """Run two orthogonal conserved ledgers on a single curated split.

    Layer 1 classifies input rows into invalid, ChEMBL-excluded, singleton 27-char, and
    exact-duplicate 27-char records, producing ``M`` unique 27-char organic entities.
    Layer 2 partitions those ``M`` entities by 14-char connectivity block into singleton
    skeletons, explicit distinct stereoisomers, and ambiguous 14-char collisions.
    """
    invalid_records = [rec for rec in records if rec.record_outcome == "invalid_smiles"]
    excluded_records = [rec for rec in records if rec.record_outcome == "chembl_excluded"]
    valid_records = [rec for rec in records if rec.record_outcome == "valid_organic"]

    entities_27 = _aggregate_entities_27(valid_records)
    singleton_27_records = sum(ent.row_count for ent in entities_27 if ent.row_count == 1)
    exact_duplicate_27_records = sum(ent.row_count for ent in entities_27 if ent.row_count >= 2)
    layer1_total = (
        len(invalid_records)
        + len(excluded_records)
        + singleton_27_records
        + exact_duplicate_27_records
    )
    layer1_conserved = layer1_total == len(records)

    exact_duplicate_27_groups: list[dict[str, Any]] = []
    for ent in entities_27:
        if ent.row_count < 2:
            continue
        t_min = min(ent.target_values)
        t_max = max(ent.target_values)
        t_std = float(statistics.stdev(ent.target_values)) if ent.row_count >= 2 else 0.0
        threshold_discordant: bool | None = None
        if hit_threshold is not None and threshold_operator is not None:
            hits = [_is_hit(val, hit_threshold, threshold_operator) for val in ent.target_values]
            threshold_discordant = len(set(hits)) > 1
        series_values = [s for s in ent.series_ids if s is not None]
        dates_distinct = sorted({d for d in ent.dates if d is not None})
        exact_duplicate_27_groups.append(
            {
                "inchikey_27": ent.inchikey_27,
                "inchikey_14": ent.inchikey_14,
                "standardized_smiles": ent.standardized_smiles,
                "row_count": ent.row_count,
                "record_ids": list(ent.record_ids),
                "target_values": list(ent.target_values),
                "target_min": t_min,
                "target_max": t_max,
                "target_range": t_max - t_min,
                "target_std": t_std,
                "threshold_discordant": threshold_discordant,
                "series_ids": list(ent.series_ids),
                "series_consistent": len(set(series_values)) <= 1,
                "dates_distinct": dates_distinct,
            }
        )

    groups_by_14: dict[str, list[Entity27Summary]] = {}
    for ent in entities_27:
        groups_by_14.setdefault(ent.inchikey_14, []).append(ent)

    singleton_14_entities = 0
    distinct_stereoisomer_14_entities = 0
    ambiguous_collision_14_entities = 0
    distinct_stereoisomer_14_groups: list[dict[str, Any]] = []
    ambiguous_collision_14_groups: list[dict[str, Any]] = []

    for ik14 in sorted(groups_by_14.keys()):
        group_result = classify_14_group_entities(groups_by_14[ik14])
        group_class = group_result["group_class"]
        if group_class == "singleton_14":
            singleton_14_entities += group_result["entity_count"]
        elif group_class == "distinct_stereoisomer_14":
            distinct_stereoisomer_14_entities += group_result["entity_count"]
            distinct_stereoisomer_14_groups.append(group_result)
        else:
            ambiguous_collision_14_entities += group_result["entity_count"]
            ambiguous_collision_14_groups.append(group_result)

    layer2_total = (
        singleton_14_entities
        + distinct_stereoisomer_14_entities
        + ambiguous_collision_14_entities
    )
    layer2_conserved = layer2_total == len(entities_27)
    clean_unique_entities = singleton_14_entities + distinct_stereoisomer_14_entities

    pair_type_counts = {"enantiomer_pair": 0, "diastereomer_or_geometric_pair": 0}
    for group in distinct_stereoisomer_14_groups:
        for pair in group["pair_details"]:
            pair_type_counts[pair["pair_type"]] += 1

    ambiguous_reason_counts: dict[str, int] = {}
    for group in ambiguous_collision_14_groups:
        reason = group["reason"]
        ambiguous_reason_counts[reason] = ambiguous_reason_counts.get(reason, 0) + 1

    structural_quality = {
        "valid_record_salt_or_solvent_stripped_count": sum(
            1 for rec in valid_records if rec.had_salt_or_solvent_stripped
        ),
        "valid_record_isotope_stripped_count": sum(
            1 for rec in valid_records if rec.had_isotope_stripped
        ),
        "valid_record_charge_changed_count": sum(
            1 for rec in valid_records if rec.had_charge_change
        ),
        "entity_mixture_count": sum(1 for ent in entities_27 if ent.is_mixture),
        "entity_inorganic_count": sum(1 for ent in entities_27 if not ent.is_organic),
        "entity_radical_count": sum(1 for ent in entities_27 if ent.num_radical_electrons > 0),
        "entity_permanent_charge_count": sum(1 for ent in entities_27 if ent.has_permanent_charge),
        "entity_stereo_status_counts": {
            status: sum(1 for ent in entities_27 if ent.stereo_profile.spec_status == status)
            for status in ("achiral_none", "fully_specified", "partially_specified", "unspecified")
        },
    }

    report = {
        "split_name": split_name,
        "layer1_records": {
            "total_records": len(records),
            "invalid_smiles": len(invalid_records),
            "chembl_excluded": len(excluded_records),
            "singleton_27": singleton_27_records,
            "exact_duplicate_27": exact_duplicate_27_records,
            "conserved": layer1_conserved,
            "unique_27_entities": len(entities_27),
            "exact_duplicate_27_group_count": len(exact_duplicate_27_groups),
            "threshold_discordant_27_group_count": sum(
                1 for grp in exact_duplicate_27_groups if grp["threshold_discordant"] is True
            ),
        },
        "layer2_entities": {
            "total_entities_27": len(entities_27),
            "unique_14_skeletons": len(groups_by_14),
            "singleton_14_entities": singleton_14_entities,
            "distinct_stereoisomer_14_entities": distinct_stereoisomer_14_entities,
            "ambiguous_collision_14_entities": ambiguous_collision_14_entities,
            "clean_unique_entities": clean_unique_entities,
            "conserved": layer2_conserved,
            "distinct_stereoisomer_14_group_count": len(distinct_stereoisomer_14_groups),
            "distinct_stereoisomer_pair_counts": pair_type_counts,
            "ambiguous_collision_14_group_count": len(ambiguous_collision_14_groups),
            "ambiguous_reason_counts": ambiguous_reason_counts,
        },
        "structural_quality": structural_quality,
        "invalid_records": [rec.to_dict() for rec in invalid_records],
        "excluded_records": [rec.to_dict() for rec in excluded_records],
        "exact_duplicate_27_groups": exact_duplicate_27_groups,
        "distinct_stereoisomer_14_groups": distinct_stereoisomer_14_groups,
        "ambiguous_collision_14_groups": ambiguous_collision_14_groups,
    }
    return report, entities_27


def audit_cross_split_overlap(
    train_entities: Sequence[Entity27Summary],
    test_entities: Sequence[Entity27Summary],
) -> dict[str, Any]:
    """Compare unique 27-char entities across train and test using shared 14-char logic.

    Reuses ``classify_14_group_entities`` directly for every cross-split 14-char pair
    whose 27-char keys differ so intra-split and cross-split rules stay identical.
    """
    train_by_27 = {ent.inchikey_27: ent for ent in train_entities}
    test_by_27 = {ent.inchikey_27: ent for ent in test_entities}

    exact_27_overlaps: list[dict[str, Any]] = []
    for ik27 in sorted(set(train_by_27.keys()) & set(test_by_27.keys())):
        tr_ent = train_by_27[ik27]
        te_ent = test_by_27[ik27]
        exact_27_overlaps.append(
            {
                "inchikey_27": ik27,
                "inchikey_14": tr_ent.inchikey_14,
                "standardized_smiles": tr_ent.standardized_smiles,
                "train_record_ids": list(tr_ent.record_ids),
                "test_record_ids": list(te_ent.record_ids),
                "train_target_mean": tr_ent.target_mean,
                "test_target_mean": te_ent.target_mean,
                **_compute_pair_target_diff(tr_ent.target_mean, te_ent.target_mean),
            }
        )

    train_by_14: dict[str, list[Entity27Summary]] = {}
    test_by_14: dict[str, list[Entity27Summary]] = {}
    for ent in train_entities:
        train_by_14.setdefault(ent.inchikey_14, []).append(ent)
    for ent in test_entities:
        test_by_14.setdefault(ent.inchikey_14, []).append(ent)

    ambiguous_14_overlaps: list[dict[str, Any]] = []
    distinct_stereoisomer_14_overlaps: list[dict[str, Any]] = []

    for ik14 in sorted(set(train_by_14.keys()) & set(test_by_14.keys())):
        for tr_ent in train_by_14[ik14]:
            for te_ent in test_by_14[ik14]:
                if tr_ent.inchikey_27 == te_ent.inchikey_27:
                    continue
                classification = classify_14_group_entities([tr_ent, te_ent])
                entry = {
                    "inchikey_14": ik14,
                    "group_class": classification["group_class"],
                    "reason": classification["reason"],
                    "train_inchikey_27": tr_ent.inchikey_27,
                    "test_inchikey_27": te_ent.inchikey_27,
                    "train_record_ids": list(tr_ent.record_ids),
                    "test_record_ids": list(te_ent.record_ids),
                    "train_stereo_status": tr_ent.stereo_profile.spec_status,
                    "test_stereo_status": te_ent.stereo_profile.spec_status,
                    "train_target_mean": tr_ent.target_mean,
                    "test_target_mean": te_ent.target_mean,
                    **_compute_pair_target_diff(tr_ent.target_mean, te_ent.target_mean),
                }
                if classification["group_class"] == "distinct_stereoisomer_14":
                    entry["pair_type"] = classification["pair_details"][0]["pair_type"]
                    distinct_stereoisomer_14_overlaps.append(entry)
                else:
                    ambiguous_14_overlaps.append(entry)

    return {
        "train_entities_27": len(train_entities),
        "test_entities_27": len(test_entities),
        "shared_14_skeleton_count": len(set(train_by_14.keys()) & set(test_by_14.keys())),
        "exact_27_overlap_count": len(exact_27_overlaps),
        "ambiguous_14_overlap_pair_count": len(ambiguous_14_overlaps),
        "distinct_stereoisomer_14_overlap_pair_count": len(distinct_stereoisomer_14_overlaps),
        "exact_27_overlaps": exact_27_overlaps,
        "ambiguous_14_overlaps": ambiguous_14_overlaps,
        "distinct_stereoisomer_14_overlaps": distinct_stereoisomer_14_overlaps,
    }


def _classify_raw_hlm_value(raw_text: str, zero_tol: float) -> str:
    cleaned = " ".join(raw_text.strip().split())
    if cleaned == "":
        return "raw_missing"
    if cleaned.startswith("<") or cleaned.startswith(">"):
        return cleaned
    try:
        numeric = float(cleaned)
    except ValueError:
        return f"unparsed:{cleaned}"
    if abs(numeric) <= zero_tol:
        return "zero_numeric"
    if numeric > 0.0:
        return "positive_numeric"
    return f"negative_numeric:{cleaned}"


def _linear_percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = quantile * (len(sorted_values) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    weight = pos - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def _summarize_distribution(
    values: Sequence[float],
    candidate_thresholds: Sequence[float],
) -> dict[str, Any]:
    sorted_vals = sorted(float(val) for val in values)
    count = len(sorted_vals)
    quantiles = (
        {name: _linear_percentile(sorted_vals, q) for name, q in DEFAULT_QUANTILES}
        if count > 0
        else {}
    )
    thresholds: list[dict[str, Any]] = []
    for cutoff in candidate_thresholds:
        hit_count = sum(1 for val in sorted_vals if val <= cutoff)
        hit_rate = hit_count / count if count > 0 else 0.0
        thresholds.append(
            {
                "threshold": cutoff,
                "operator": "<=",
                "hit_count": hit_count,
                "total_count": count,
                "hit_rate": hit_rate,
                "random_expected_hits_at_40": 40.0 * hit_rate,
                "theoretical_ceiling_at_40": min(hit_count, 40),
            }
        )
    return {
        "count": count,
        "quantiles": quantiles,
        "candidate_thresholds": thresholds,
    }


def _extract_raw_hlm_by_smiles_key(
    raw_rows: Sequence[dict[str, str]],
    *,
    id_col: str,
    smiles_col: str,
    target_col: str,
    standardizer_fn: Callable[[str | None], dict[str, Any]] | None,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[dict[str, str]]]]:
    by_27: dict[str, list[dict[str, str]]] = {}
    by_14: dict[str, list[dict[str, str]]] = {}
    if standardizer_fn is None:
        return by_27, by_14

    for row in raw_rows:
        raw_val = (row.get(target_col) or "").strip()
        if raw_val == "":
            continue
        res = standardizer_fn(row.get(smiles_col))
        if res.get("record_outcome") != "valid_organic":
            continue
        info = {
            "record_id": (row.get(id_col) or "").strip(),
            "raw_hlm_value": raw_val,
            "inchikey_27": str(res["inchikey_27"]),
            "inchikey_14": str(res["inchikey_14"]),
        }
        by_27.setdefault(info["inchikey_27"], []).append(info)
        by_14.setdefault(info["inchikey_14"], []).append(info)
    return by_27, by_14


def audit_t5_zeros_and_censoring(
    train_rows: Sequence[dict[str, str]],
    test_rows: Sequence[dict[str, str]],
    raw_rows: Sequence[dict[str, str]],
    *,
    train_records: Sequence[StandardizedRecord],
    test_records: Sequence[StandardizedRecord],
    id_col: str = "Molecule Name",
    smiles_col: str = "SMILES",
    target_col: str = "HLM CLint",
    zero_tol: float = DEFAULT_ZERO_TOL,
    candidate_thresholds: Sequence[float] = DEFAULT_T5_CANDIDATE_THRESHOLDS,
    standardizer_fn: Callable[[str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a 2D censoring cross-tab, trace zero values in raw data, and summarize quantiles."""
    train_map = {(row.get(id_col) or "").strip(): (row.get(target_col) or "").strip() for row in train_rows}
    test_map = {(row.get(id_col) or "").strip(): (row.get(target_col) or "").strip() for row in test_rows}
    raw_map = {(row.get(id_col) or "").strip(): (row.get(target_col) or "").strip() for row in raw_rows}

    matrix: dict[str, dict[str, int]] = {}
    modifier_totals: dict[str, int] = {}
    censored_by_split: dict[str, int] = {"train_csv": 0, "test_csv": 0, "raw_only": 0}
    measured_by_split: dict[str, int] = {"train_csv": 0, "test_csv": 0, "raw_only": 0}
    all_categories: set[str] = set()

    for name, raw_val in raw_map.items():
        if name in train_map:
            membership = "train_csv"
            split_target_state = "measured" if train_map[name] != "" else "missing"
        elif name in test_map:
            membership = "test_csv"
            split_target_state = "measured" if test_map[name] != "" else "missing"
        else:
            membership = "raw_only"
            split_target_state = "missing"

        category = _classify_raw_hlm_value(raw_val, zero_tol)
        all_categories.add(category)
        row_key = f"{membership}|{split_target_state}"
        bucket = matrix.setdefault(row_key, {})
        bucket[category] = bucket.get(category, 0) + 1

        if split_target_state == "measured":
            measured_by_split[membership] += 1
        if category.startswith("<") or category.startswith(">"):
            modifier_totals[category] = modifier_totals.get(category, 0) + 1
            censored_by_split[membership] += 1

    # Identify zero rows in train and test and trace against raw by Molecule Name and InChIKey.
    test_zero_recs = [rec for rec in test_records if abs(rec.target_value) <= zero_tol]
    train_zero_recs = [rec for rec in train_records if abs(rec.target_value) <= zero_tol]

    raw_by_27: dict[str, list[dict[str, str]]] = {}
    raw_by_14: dict[str, list[dict[str, str]]] = {}
    if test_zero_recs or train_zero_recs:
        raw_by_27, raw_by_14 = _extract_raw_hlm_by_smiles_key(
            raw_rows,
            id_col=id_col,
            smiles_col=smiles_col,
            target_col=target_col,
            standardizer_fn=standardizer_fn,
        )

    def _trace_zero_records(recs: Sequence[StandardizedRecord]) -> list[dict[str, Any]]:
        traced: list[dict[str, Any]] = []
        for rec in recs:
            raw_val = raw_map.get(rec.record_id)
            raw_category = (
                _classify_raw_hlm_value(raw_val, zero_tol)
                if raw_val is not None
                else "absent_from_raw"
            )
            ik27_hits = raw_by_27.get(rec.inchikey_27, []) if rec.inchikey_27 else []
            ik14_hits = raw_by_14.get(rec.inchikey_14, []) if rec.inchikey_14 else []
            traced.append(
                {
                    "record_id": rec.record_id,
                    "split_target_value": rec.target_value,
                    "raw_id_match_value": raw_val,
                    "raw_value_category": raw_category,
                    "inchikey_27": rec.inchikey_27,
                    "inchikey_14": rec.inchikey_14,
                    "inchikey_27_raw_matches": ik27_hits,
                    "inchikey_14_raw_match_count": len(ik14_hits),
                }
            )
        return traced

    test_zero_trace = _trace_zero_records(test_zero_recs)
    train_zero_trace = _trace_zero_records(train_zero_recs)

    train_zero_raw_categories: dict[str, int] = {}
    for item in train_zero_trace:
        cat = item["raw_value_category"]
        train_zero_raw_categories[cat] = train_zero_raw_categories.get(cat, 0) + 1

    test_zero_raw_categories: dict[str, int] = {}
    for item in test_zero_trace:
        cat = item["raw_value_category"]
        test_zero_raw_categories[cat] = test_zero_raw_categories.get(cat, 0) + 1

    split_censoring_rates: dict[str, dict[str, Any]] = {}
    for membership in ("train_csv", "test_csv"):
        measured = measured_by_split[membership]
        censored = censored_by_split[membership]
        denom = measured + censored
        split_censoring_rates[membership] = {
            "measured_count": measured,
            "censored_missing_count": censored,
            "total_measured_plus_censored": denom,
            "censored_share": censored / denom if denom > 0 else 0.0,
        }

    train_all_vals = [rec.target_value for rec in train_records]
    train_pos_vals = [val for val in train_all_vals if val > zero_tol]
    test_all_vals = [rec.target_value for rec in test_records]
    test_pos_vals = [val for val in test_all_vals if val > zero_tol]

    return {
        "raw_total_rows": len(raw_map),
        "train_csv_total_rows": len(train_map),
        "test_csv_total_rows": len(test_map),
        "train_test_id_overlap_count": len(set(train_map.keys()) & set(test_map.keys())),
        "censored_total_in_raw": sum(modifier_totals.values()),
        "censored_by_modifier": dict(sorted(modifier_totals.items())),
        "censored_by_membership": censored_by_split,
        "split_censoring_rates": split_censoring_rates,
        "censoring_matrix_columns": sorted(all_categories),
        "censoring_matrix": {key: matrix[key] for key in sorted(matrix.keys())},
        "test_zero_count": len(test_zero_trace),
        "test_zero_raw_category_counts": test_zero_raw_categories,
        "test_zero_records": test_zero_trace,
        "train_zero_count": len(train_zero_trace),
        "train_zero_raw_category_counts": train_zero_raw_categories,
        "distributions": {
            "train_all_measured": _summarize_distribution(train_all_vals, candidate_thresholds),
            "train_positive_only": _summarize_distribution(train_pos_vals, candidate_thresholds),
            "test_all_measured": _summarize_distribution(test_all_vals, candidate_thresholds),
            "test_positive_only": _summarize_distribution(test_pos_vals, candidate_thresholds),
        },
    }


def audit_target_pileup(
    records: Sequence[StandardizedRecord],
    *,
    target_value: float = 4.0,
    tol: float = DEFAULT_FLOOR_TOL,
) -> dict[str, Any]:
    """Summarize target value pileup near a numeric floor (including IEEE-754 offsets)."""
    values = [rec.target_value for rec in records]
    total = len(values)
    near_target_recs = [rec for rec in records if abs(rec.target_value - target_value) <= tol]
    exact_target_count = sum(1 for val in values if val == target_value)
    float_offset_records = [
        {
            "record_id": rec.record_id,
            "target_value": rec.target_value,
            "series_id": rec.series_id,
        }
        for rec in near_target_recs
        if rec.target_value != target_value
    ]
    below_target_count = sum(1 for val in values if val < target_value - tol)
    above_values = sorted({val for val in values if val > target_value + tol})

    series_totals: dict[str, int] = {}
    series_near: dict[str, int] = {}
    for rec in records:
        series_key = rec.series_id if rec.series_id is not None else "UNASSIGNED"
        series_totals[series_key] = series_totals.get(series_key, 0) + 1
        if abs(rec.target_value - target_value) <= tol:
            series_near[series_key] = series_near.get(series_key, 0) + 1

    by_series = []
    for series_key in sorted(series_totals.keys()):
        s_total = series_totals[series_key]
        s_near = series_near.get(series_key, 0)
        by_series.append(
            {
                "series_id": series_key,
                "total": s_total,
                "near_target_count": s_near,
                "near_target_fraction": s_near / s_total if s_total > 0 else 0.0,
            }
        )
    by_series.sort(key=lambda item: (-item["near_target_count"], item["series_id"]))

    return {
        "target_value": target_value,
        "tolerance": tol,
        "total_records": total,
        "near_target_count": len(near_target_recs),
        "near_target_fraction": len(near_target_recs) / total if total > 0 else 0.0,
        "exact_target_count": exact_target_count,
        "float_offset_count": len(float_offset_records),
        "float_offset_records": float_offset_records,
        "below_target_count": below_target_count,
        "min_value": min(values) if values else None,
        "smallest_values_above_target": above_values[:3],
        "by_series": by_series,
    }
