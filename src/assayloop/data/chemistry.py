"""Chemical identifiers, assay readout bounds, and ChEMBL RDKit standardization."""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import Any, Literal

ACHIRAL_BLOCK2 = "UHFFFAOYSA"
RecordOutcome = Literal[
    "valid_organic",
    "valid_inorganic",
    "chembl_excluded",
    "invalid_smiles",
]
StereoSpecStatus = Literal[
    "achiral_none",
    "fully_specified",
    "partially_specified",
    "unspecified",
]
HitDecision = Literal["hit", "non_hit", "undecidable"]
ThresholdOperator = Literal[">=", ">", "<=", "<"]

_INCHI_FIELD_MAP = {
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


def to_plain_dict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass instance to a JSON-ready dict, adding computed stereo fields."""
    data = dataclasses.asdict(obj)
    if isinstance(obj, StereoProfile):
        data.update(
            specified_total=obj.specified_total,
            unspecified_total=obj.unspecified_total,
            all_potential_specified=obj.all_potential_specified,
            needs_3d_stereo_enumeration=obj.needs_3d_stereo_enumeration,
            spec_status=obj.spec_status,
        )
    return data


def parse_inchikey_blocks(inchikey: str) -> tuple[str, str, str]:
    """Split a 27-character Standard InChIKey into (block1_14, block2_10, block3_1)."""
    if not isinstance(inchikey, str):
        raise ValueError(f"Expected string InChIKey, got {type(inchikey).__name__}.")
    cleaned = inchikey.strip()
    parts = cleaned.split("-")
    if len(parts) != 3 or tuple(len(p) for p in parts) != (14, 10, 1):
        raise ValueError(f"InChIKey must match 14-10-1 block lengths, got '{cleaned}'.")
    if not all(part.isalnum() and part.upper() == part for part in parts):
        raise ValueError(f"InChIKey blocks must be uppercase alphanumeric, got '{cleaned}'.")
    return parts[0], parts[1], parts[2]


@dataclass(frozen=True)
class InChILayers:
    """Top-level structural and stereochemical layers parsed from a Standard InChI."""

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


def parse_standard_inchi_layers(inchi: str) -> InChILayers:
    """Parse top-level layers from a Standard InChI beginning with 'InChI=1S/'."""
    if not isinstance(inchi, str) or not inchi.strip().startswith("InChI=1S/"):
        preview = str(inchi)[:32]
        raise ValueError(f"Expected Standard InChI starting with 'InChI=1S/', got '{preview}'.")
    tokens = inchi.strip()[len("InChI=1S/"):].split("/")
    fields = {"formula": tokens[0]}
    for token in tokens[1:]:
        if token and token[0] in _INCHI_FIELD_MAP:
            fields[_INCHI_FIELD_MAP[token[0]]] = token[1:]
    return InChILayers(**fields)


@dataclass(frozen=True)
class AssayMeasurement:
    """Single wet-lab readout supporting exact numeric values and censored bounds."""

    raw_text: str
    numeric_value: float
    modifier: Literal["=", "<", ">"] = "="

    @property
    def is_censored(self) -> bool:
        return self.modifier != "="

    @property
    def is_exact(self) -> bool:
        return self.modifier == "="

    def evaluate_hit(self, threshold: float, operator: ThresholdOperator) -> HitDecision:
        """Return deterministic hit status, flagging undecidable censored bounds."""
        val = self.numeric_value
        if self.modifier == "=":
            checks = {
                "<=": val <= threshold,
                "<": val < threshold,
                ">=": val >= threshold,
                ">": val > threshold,
            }
            if operator not in checks:
                raise ValueError(f"Unsupported threshold operator '{operator}'.")
            return "hit" if checks[operator] else "non_hit"
        if self.modifier == "<" and operator in ("<=", "<", ">=", ">"):
            outcome: HitDecision = "hit" if operator in ("<=", "<") else "non_hit"
            return outcome if val <= threshold else "undecidable"
        if self.modifier == ">" and operator in ("<=", "<", ">=", ">"):
            outcome = "non_hit" if operator in ("<=", "<") else "hit"
            return outcome if val >= threshold else "undecidable"
        raise ValueError(f"Unsupported modifier '{self.modifier}' or operator '{operator}'.")


def parse_assay_measurement(raw_text: str) -> AssayMeasurement:
    """Parse an exact numeric readout or a censored '< x' / '> x' bound."""
    if not isinstance(raw_text, str):
        raise ValueError(f"Expected string measurement, got {type(raw_text).__name__}.")
    cleaned = " ".join(raw_text.strip().split())
    if not cleaned:
        raise ValueError("Measurement text must be non-empty.")
    modifier: Literal["=", "<", ">"] = "="
    num_text = cleaned
    if cleaned.startswith("<"):
        modifier = "<"
        num_text = cleaned[1:].strip()
        cleaned = f"< {num_text}"
    elif cleaned.startswith(">"):
        modifier = ">"
        num_text = cleaned[1:].strip()
        cleaned = f"> {num_text}"
    value = float(num_text)
    if not math.isfinite(value):
        raise ValueError(f"Measurement must be finite, got '{raw_text}'.")
    return AssayMeasurement(raw_text=cleaned, numeric_value=value, modifier=modifier)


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
    def specified_total(self) -> int:
        return self.specified_tetrahedral + self.specified_double_bond + self.specified_other

    @property
    def unspecified_total(self) -> int:
        return (
            self.unspecified_tetrahedral
            + self.unspecified_double_bond
            + self.unspecified_other
        )

    @property
    def all_potential_specified(self) -> bool:
        return self.unspecified_total == 0

    @property
    def needs_3d_stereo_enumeration(self) -> bool:
        return self.unspecified_total > 0

    @property
    def spec_status(self) -> StereoSpecStatus:
        if self.total_potential == 0:
            return "achiral_none"
        if self.unspecified_total == 0:
            return "fully_specified"
        return "partially_specified" if self.specified_total > 0 else "unspecified"


@dataclass(frozen=True)
class StandardizedMol:
    """Typed output of ChEMBL RDKit standardization for a single input SMILES."""

    record_outcome: RecordOutcome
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


@functools.lru_cache(maxsize=1)
def _import_chemistry_libs() -> tuple[Any, Any, Any, Any]:
    from chembl_structure_pipeline import standardizer
    from chembl_structure_pipeline.exclude_flag import exclude_flag as chembl_exclude_flag
    from rdkit import Chem
    from rdkit import rdBase

    return Chem, rdBase, standardizer, chembl_exclude_flag


def _has_permanent_charge(mol: Any, formal_charge: int) -> bool:
    """Return True for nonzero net charge or charge-separated ionic atoms."""
    if formal_charge != 0:
        return True
    for atom in mol.GetAtoms():
        charge = atom.GetFormalCharge()
        if charge != 0 and all(nb.GetFormalCharge() * charge >= 0 for nb in atom.GetNeighbors()):
            return True
    return False


def _build_stereo_profile(mol: Any, chem_module: Any) -> StereoProfile:
    counts = [0, 0, 0, 0, 0, 0]
    items = chem_module.FindPotentialStereo(mol)
    for item in items:
        offset = 0 if item.specified == chem_module.StereoSpecified.Specified else 1
        if item.type == chem_module.StereoType.Atom_Tetrahedral:
            base = 0
        elif item.type == chem_module.StereoType.Bond_Double:
            base = 2
        else:
            base = 4
        counts[base + offset] += 1
    return StereoProfile(len(items), *counts)


def _export_inchi_fields(mol: Any, chem_module: Any) -> dict[str, str]:
    inchi = chem_module.MolToInchi(mol)
    ik27 = chem_module.MolToInchiKey(mol)
    ik14, b2, b3 = parse_inchikey_blocks(ik27)
    return {
        "standard_inchi": inchi,
        "inchikey_27": ik27,
        "inchikey_14": ik14,
        "inchikey_block2": b2,
        "inchikey_block3": b3,
    }


def _extract_mol_properties(
    mol: Any,
    chem_module: Any,
    *,
    num_raw_fragments: int,
    had_raw_isotope: bool,
    raw_formal_charge: int,
    strict_stereo: bool,
) -> dict[str, Any]:
    """Extract canonical identifiers, stereochemistry, and native quality flags."""
    num_parent_frags = len(chem_module.GetMolFrags(mol))
    formal_charge = int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))
    has_parent_isotope = any(atom.GetIsotope() != 0 for atom in mol.GetAtoms())
    props: dict[str, Any] = {
        "num_raw_fragments": num_raw_fragments,
        "num_parent_fragments": num_parent_frags,
        "is_mixture": num_parent_frags > 1,
        "is_organic": any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()),
        "num_radical_electrons": sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()),
        "formal_charge": formal_charge,
        "has_permanent_charge": _has_permanent_charge(mol, formal_charge),
        "had_salt_or_solvent_stripped": num_parent_frags < num_raw_fragments,
        "had_isotope_stripped": had_raw_isotope and not has_parent_isotope,
        "had_charge_change": formal_charge != raw_formal_charge,
    }
    if strict_stereo:
        props["stereo_profile"] = _build_stereo_profile(mol, chem_module)
        props["standardized_smiles"] = chem_module.MolToSmiles(
            mol, isomericSmiles=True, canonical=True
        )
        props.update(_export_inchi_fields(mol, chem_module))
        return props
    try:
        props["standardized_smiles"] = chem_module.MolToSmiles(
            mol, isomericSmiles=True, canonical=True
        )
    except Exception:  # noqa: BLE001 — preserve excluded record when SMILES export fails
        props["standardized_smiles"] = None
    try:
        props.update(_export_inchi_fields(mol, chem_module))
    except Exception:  # noqa: BLE001 — preserve excluded record when InChI fails
        pass
    return props


def _excluded_record(mol: Any, chem_module: Any, raw_meta: dict[str, Any]) -> StandardizedMol:
    props = _extract_mol_properties(mol, chem_module, strict_stereo=False, **raw_meta)
    return StandardizedMol(
        record_outcome="chembl_excluded",
        failure_reason="chembl_exclude_flag",
        excluded_by_chembl=True,
        **props,
    )


def standardize_smiles_chembl(raw_smiles: str | None) -> StandardizedMol:
    """Apply Bento et al. (2020) ChEMBL RDKit standardization while preserving chirality."""
    chem_module, rd_base, standardizer, chembl_exclude_flag = _import_chemistry_libs()
    smi = "" if raw_smiles is None else str(raw_smiles).strip()
    if not smi:
        return StandardizedMol(record_outcome="invalid_smiles", failure_reason="empty_smiles")
    with rd_base.BlockLogs():
        mol = chem_module.MolFromSmiles(smi, sanitize=False)
        if mol is None or mol.GetNumAtoms() == 0:
            return StandardizedMol(record_outcome="invalid_smiles", failure_reason="parse_failed")
        raw_meta = {
            "num_raw_fragments": len(chem_module.GetMolFrags(mol)),
            "had_raw_isotope": any(atom.GetIsotope() != 0 for atom in mol.GetAtoms()),
            "raw_formal_charge": sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        }
        if bool(chembl_exclude_flag(mol, includeRDKitSanitization=False)):
            return _excluded_record(mol, chem_module, raw_meta)
        try:
            std_mol = standardizer.standardize_mol(mol, check_exclusion=True, sanitize=True)
            parent_mol, parent_excluded = standardizer.get_parent_mol(
                std_mol, neutralize=True, check_exclusion=True
            )
        except Exception as exc:  # noqa: BLE001
            return StandardizedMol(
                record_outcome="invalid_smiles",
                failure_reason=f"standardization_error: {type(exc).__name__}: {exc}",
                num_raw_fragments=raw_meta["num_raw_fragments"],
            )
        if parent_mol is None or parent_mol.GetNumAtoms() == 0:
            return StandardizedMol(
                record_outcome="invalid_smiles",
                failure_reason="empty_parent_mol",
                excluded_by_chembl=bool(parent_excluded),
                num_raw_fragments=raw_meta["num_raw_fragments"],
            )
        if bool(parent_excluded):
            return _excluded_record(parent_mol, chem_module, raw_meta)
        try:
            chem_module.SanitizeMol(parent_mol)
            chem_module.AssignStereochemistry(parent_mol, cleanIt=True, force=True)
            props = _extract_mol_properties(
                parent_mol, chem_module, strict_stereo=True, **raw_meta
            )
            outcome: RecordOutcome = "valid_organic" if props["is_organic"] else "valid_inorganic"
            return StandardizedMol(record_outcome=outcome, **props)
        except Exception as exc:  # noqa: BLE001
            return StandardizedMol(
                record_outcome="invalid_smiles",
                failure_reason=f"sanitization_or_inchi_error: {type(exc).__name__}: {exc}",
                num_raw_fragments=raw_meta["num_raw_fragments"],
            )
