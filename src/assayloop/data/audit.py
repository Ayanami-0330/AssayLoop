"""Two-layer orthogonal InChIKey audit and cross-split overlap analysis (pure Python)."""

from __future__ import annotations

import itertools
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

from assayloop.data.chemistry import (
    ACHIRAL_BLOCK2,
    AssayMeasurement,
    InChILayers,
    StandardizedMol,
    StereoProfile,
    ThresholdOperator,
    parse_assay_measurement,
    parse_standard_inchi_layers,
    standardize_smiles_chembl,
    to_plain_dict,
)

StereoisomerPairType = Literal["enantiomer_pair", "diastereomer_or_geometric_pair"]
_STEREO_STATUSES = ("achiral_none", "fully_specified", "partially_specified", "unspecified")


@dataclass(frozen=True)
class StandardizedRecord:
    """Standardized molecule paired with its assay readout and row provenance."""

    row_index: int
    record_id: str
    raw_smiles: str
    measurement: AssayMeasurement
    mol: StandardizedMol
    series_id: str | None = None
    date: str | None = None

    @property
    def record_outcome(self) -> str:
        return self.mol.record_outcome

    @property
    def target_value(self) -> float:
        return self.measurement.numeric_value

    @property
    def inchikey_27(self) -> str | None:
        return self.mol.inchikey_27

    @property
    def inchikey_14(self) -> str | None:
        return self.mol.inchikey_14

    def to_dict(self) -> dict[str, Any]:
        stereo = (
            to_plain_dict(self.mol.stereo_profile)
            if self.mol.stereo_profile is not None
            else None
        )
        mol_dict = {**to_plain_dict(self.mol), "stereo_profile": stereo}
        return {
            "row_index": self.row_index,
            "record_id": self.record_id,
            "raw_smiles": self.raw_smiles,
            "series_id": self.series_id,
            "date": self.date,
            "measurement": to_plain_dict(self.measurement),
            "mol": mol_dict,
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
    measurements: tuple[AssayMeasurement, ...]
    series_ids: tuple[str | None, ...]
    dates: tuple[str | None, ...]

    @property
    def has_censored(self) -> bool:
        return any(m.is_censored for m in self.measurements)

    @property
    def raw_readouts(self) -> tuple[str, ...]:
        return tuple(m.raw_text for m in self.measurements)

    @property
    def target_mean(self) -> float | None:
        if self.has_censored:
            return None
        return float(statistics.fmean(m.numeric_value for m in self.measurements))

    @property
    def target_median(self) -> float | None:
        if self.has_censored:
            return None
        return float(statistics.median(m.numeric_value for m in self.measurements))

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in to_plain_dict(self).items() if k != "measurements"}
        data.update(
            stereo_profile=to_plain_dict(self.stereo_profile),
            row_indices=list(self.row_indices),
            record_ids=list(self.record_ids),
            raw_readouts=list(self.raw_readouts),
            has_censored=self.has_censored,
            target_mean=self.target_mean,
            target_median=self.target_median,
            series_ids=list(self.series_ids),
            dates=list(self.dates),
        )
        return data


def curate_records(
    rows: Sequence[dict[str, Any]],
    *,
    standardizer_fn: Callable[[str | None], StandardizedMol] = standardize_smiles_chembl,
) -> list[StandardizedRecord]:
    """Standardize an ordered sequence of assay rows into StandardizedRecord objects."""
    records: list[StandardizedRecord] = []
    for row in rows:
        raw_meas = row.get("measurement")
        measurement = (
            raw_meas
            if isinstance(raw_meas, AssayMeasurement)
            else parse_assay_measurement(str(row["raw_target"]))
        )
        records.append(
            StandardizedRecord(
                row_index=int(row["row_index"]),
                record_id=str(row["record_id"]),
                raw_smiles="" if row["raw_smiles"] is None else str(row["raw_smiles"]),
                measurement=measurement,
                mol=standardizer_fn(row["raw_smiles"]),
                series_id=row.get("series_id"),
                date=row.get("date"),
            )
        )
    return records


def _compute_pair_diff(val_a: float | None, val_b: float | None) -> dict[str, float | None]:
    if val_a is None or val_b is None:
        return {"abs_target_diff": None, "fold_change": None, "abs_log10_diff": None}
    fold = max(val_a, val_b) / min(val_a, val_b) if val_a > 0.0 and val_b > 0.0 else None
    log_diff = abs(math.log10(val_a) - math.log10(val_b)) if fold is not None else None
    return {
        "abs_target_diff": abs(val_a - val_b),
        "fold_change": fold,
        "abs_log10_diff": log_diff,
    }


def _group_by_14(entities: Sequence[Entity27Summary]) -> dict[str, list[Entity27Summary]]:
    grouped: dict[str, list[Entity27Summary]] = {}
    for ent in entities:
        grouped.setdefault(ent.inchikey_14, []).append(ent)
    return grouped


def classify_stereoisomer_pair(
    layers_a: InChILayers,
    layers_b: InChILayers,
) -> StereoisomerPairType:
    """Classify two explicit single-component stereoisomers from Standard InChI layers."""
    is_enantiomer = (
        bool(layers_a.tetrahedral)
        and layers_a.tetrahedral == layers_b.tetrahedral
        and layers_a.double_bond == layers_b.double_bond
        and layers_a.stereo_type == "1"
        and layers_b.stereo_type == "1"
        and {layers_a.stereo_inversion, layers_b.stereo_inversion} == {"0", "1"}
    )
    return "enantiomer_pair" if is_enantiomer else "diastereomer_or_geometric_pair"


def _make_group_summary(
    skeleton_14: str,
    group_class: str,
    reason: str,
    entities: Sequence[Entity27Summary],
    pair_details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "inchikey_14": skeleton_14,
        "group_class": group_class,
        "reason": reason,
        "entity_count": len(entities),
        "entities": [ent.to_dict() for ent in entities],
        "pair_details": pair_details or [],
    }


def _ambiguous_stereo_reason(
    entities: Sequence[Entity27Summary],
    layers: Sequence[InChILayers],
) -> str:
    statuses = [ent.stereo_profile.spec_status for ent in entities]
    has_specified = any(s in {"fully_specified", "partially_specified"} for s in statuses)
    if "unspecified" in statuses and has_specified:
        return "chiral_vs_unspecified_stereo"
    if "partially_specified" in statuses:
        return "partial_vs_specified_stereo"
    has_achiral_block = any(
        ent.inchikey_block2 == ACHIRAL_BLOCK2 or not (lay.tetrahedral or lay.double_bond)
        for ent, lay in zip(entities, layers)
    )
    if has_achiral_block:
        return "tautomer_or_achiral_block2_collision"
    return "other_block2_collision"


def classify_14_group_entities(entities: Sequence[Entity27Summary]) -> dict[str, Any]:
    """Classify distinct 27-char organic entities sharing a 14-char connectivity block."""
    if not entities:
        raise ValueError("entities must contain at least one Entity27Summary.")
    skeleton = entities[0].inchikey_14
    if any(ent.inchikey_14 != skeleton for ent in entities):
        raise ValueError("All entities must share inchikey_14.")
    if len(entities) == 1:
        return _make_group_summary(skeleton, "singleton_14", "unique_skeleton", entities)
    if len({ent.inchikey_block3 for ent in entities}) > 1:
        return _make_group_summary(
            skeleton, "ambiguous_collision_14", "protonation_mismatch", entities
        )
    if any(ent.num_parent_fragments > 1 for ent in entities):
        return _make_group_summary(
            skeleton, "ambiguous_collision_14", "multicomponent_14_collision", entities
        )
    parsed = [parse_standard_inchi_layers(ent.standard_inchi) for ent in entities]
    if len({lay.isotope for lay in parsed}) > 1:
        return _make_group_summary(
            skeleton, "ambiguous_collision_14", "isotope_difference_14", entities
        )
    all_explicit = all(
        ent.num_parent_fragments == 1
        and ent.stereo_profile.all_potential_specified
        and ent.inchikey_block2 != ACHIRAL_BLOCK2
        and bool(lay.tetrahedral or lay.double_bond)
        for ent, lay in zip(entities, parsed)
    )
    if all_explicit and len({ent.inchikey_block2 for ent in entities}) == len(entities):
        pairs = [
            {
                "inchikey_27_a": ea.inchikey_27,
                "inchikey_27_b": eb.inchikey_27,
                "record_ids_a": list(ea.record_ids),
                "record_ids_b": list(eb.record_ids),
                "row_count_a": ea.row_count,
                "row_count_b": eb.row_count,
                "target_mean_a": ea.target_mean,
                "target_mean_b": eb.target_mean,
                "pair_type": classify_stereoisomer_pair(la, lb),
                **_compute_pair_diff(ea.target_mean, eb.target_mean),
            }
            for (ea, la), (eb, lb) in itertools.combinations(zip(entities, parsed), 2)
        ]
        return _make_group_summary(
            skeleton, "distinct_stereoisomer_14", "explicit_stereoisomers", entities, pairs
        )
    reason = _ambiguous_stereo_reason(entities, parsed)
    return _make_group_summary(skeleton, "ambiguous_collision_14", reason, entities)


def _aggregate_entities_27(valid_records: Sequence[StandardizedRecord]) -> list[Entity27Summary]:
    grouped: dict[str, list[StandardizedRecord]] = {}
    for rec in valid_records:
        if rec.mol.inchikey_27 is None:
            raise ValueError(f"Valid organic record '{rec.record_id}' lacks inchikey_27.")
        grouped.setdefault(rec.mol.inchikey_27, []).append(rec)
    entities: list[Entity27Summary] = []
    for ik27 in sorted(grouped):
        grp = sorted(grouped[ik27], key=lambda item: item.row_index)
        m = grp[0].mol
        required = (
            m.inchikey_14,
            m.inchikey_block2,
            m.inchikey_block3,
            m.standardized_smiles,
            m.standard_inchi,
            m.stereo_profile,
        )
        if not all(required):
            raise ValueError(f"Entity '{ik27}' lacks required InChIKey or structure metadata.")
        entities.append(
            Entity27Summary(
                inchikey_27=ik27,
                inchikey_14=m.inchikey_14,  # type: ignore[arg-type]
                inchikey_block2=m.inchikey_block2,  # type: ignore[arg-type]
                inchikey_block3=m.inchikey_block3,  # type: ignore[arg-type]
                standardized_smiles=m.standardized_smiles,  # type: ignore[arg-type]
                standard_inchi=m.standard_inchi,  # type: ignore[arg-type]
                stereo_profile=m.stereo_profile,  # type: ignore[arg-type]
                num_parent_fragments=m.num_parent_fragments,
                is_mixture=any(rec.mol.is_mixture for rec in grp),
                is_organic=all(rec.mol.is_organic for rec in grp),
                has_permanent_charge=any(rec.mol.has_permanent_charge for rec in grp),
                num_radical_electrons=max(rec.mol.num_radical_electrons for rec in grp),
                row_count=len(grp),
                row_indices=tuple(rec.row_index for rec in grp),
                record_ids=tuple(rec.record_id for rec in grp),
                measurements=tuple(rec.measurement for rec in grp),
                series_ids=tuple(rec.series_id for rec in grp),
                dates=tuple(rec.date for rec in grp),
            )
        )
    return entities


def _build_dup_27_groups(
    entities: Sequence[Entity27Summary],
    hit_threshold: float | None,
    threshold_operator: ThresholdOperator | None,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for ent in entities:
        if ent.row_count < 2:
            continue
        exact_vals = [m.numeric_value for m in ent.measurements if not m.is_censored]
        has_exact_only = not ent.has_censored and bool(exact_vals)
        t_min = min(exact_vals) if has_exact_only else None
        t_max = max(exact_vals) if has_exact_only else None
        t_range = (t_max - t_min) if (t_min is not None and t_max is not None) else None
        t_std = (
            float(statistics.stdev(exact_vals))
            if (not ent.has_censored and len(exact_vals) >= 2)
            else None
        )
        discordant: bool | None = None
        if hit_threshold is not None and threshold_operator is not None:
            decisions = {
                m.evaluate_hit(hit_threshold, threshold_operator) for m in ent.measurements
            }
            discordant = len(decisions) > 1
        series_vals = {s for s in ent.series_ids if s is not None}
        groups.append(
            {
                "inchikey_27": ent.inchikey_27,
                "inchikey_14": ent.inchikey_14,
                "row_count": ent.row_count,
                "record_ids": list(ent.record_ids),
                "raw_readouts": list(ent.raw_readouts),
                "has_censored": ent.has_censored,
                "target_min": t_min,
                "target_max": t_max,
                "target_range": t_range,
                "target_std": t_std,
                "threshold_discordant": discordant,
                "series_consistent": len(series_vals) <= 1,
                "dates_distinct": sorted({d for d in ent.dates if d is not None}),
            }
        )
    return groups


def _structural_quality(
    valid: Sequence[StandardizedRecord],
    entities: Sequence[Entity27Summary],
) -> dict[str, Any]:
    total = len(entities)
    enum_count = sum(1 for ent in entities if ent.stereo_profile.needs_3d_stereo_enumeration)
    stereo_counts = {
        status: sum(1 for ent in entities if ent.stereo_profile.spec_status == status)
        for status in _STEREO_STATUSES
    }
    return {
        "valid_record_salt_or_solvent_stripped_count": sum(
            1 for r in valid if r.mol.had_salt_or_solvent_stripped
        ),
        "valid_record_isotope_stripped_count": sum(
            1 for r in valid if r.mol.had_isotope_stripped
        ),
        "valid_record_charge_changed_count": sum(
            1 for r in valid if r.mol.had_charge_change
        ),
        "entity_mixture_count": sum(1 for ent in entities if ent.is_mixture),
        "entity_inorganic_count": sum(1 for ent in entities if not ent.is_organic),
        "entity_radical_count": sum(1 for ent in entities if ent.num_radical_electrons > 0),
        "entity_permanent_charge_count": sum(1 for ent in entities if ent.has_permanent_charge),
        "entity_stereo_status_counts": stereo_counts,
        "entities_needing_3d_stereo_enumeration": enum_count,
        "entities_needing_3d_stereo_enumeration_fraction": enum_count / total if total else 0.0,
    }


def audit_split_records(
    records: Sequence[StandardizedRecord],
    *,
    split_name: str,
    hit_threshold: float | None = None,
    threshold_operator: ThresholdOperator | None = None,
) -> tuple[dict[str, Any], list[Entity27Summary]]:
    """Run two orthogonal conserved ledgers on a single curated dataset split."""
    invalid = [r for r in records if r.mol.record_outcome == "invalid_smiles"]
    excluded = [r for r in records if r.mol.record_outcome == "chembl_excluded"]
    valid = [r for r in records if r.mol.record_outcome == "valid_organic"]
    entities = _aggregate_entities_27(valid)
    singleton_27 = sum(ent.row_count for ent in entities if ent.row_count == 1)
    dup_27 = sum(ent.row_count for ent in entities if ent.row_count >= 2)
    dup_groups = _build_dup_27_groups(entities, hit_threshold, threshold_operator)
    by_14 = _group_by_14(entities)
    classified = [classify_14_group_entities(by_14[ik14]) for ik14 in sorted(by_14)]
    distinct_g = [g for g in classified if g["group_class"] == "distinct_stereoisomer_14"]
    amb_g = [g for g in classified if g["group_class"] == "ambiguous_collision_14"]
    single_14 = sum(g["entity_count"] for g in classified if g["group_class"] == "singleton_14")
    distinct_14 = sum(g["entity_count"] for g in distinct_g)
    amb_14 = sum(g["entity_count"] for g in amb_g)
    pair_counts = Counter(p["pair_type"] for g in distinct_g for p in g["pair_details"])
    total_27 = len(entities)
    report = {
        "split_name": split_name,
        "layer1_records": {
            "total_records": len(records),
            "invalid_smiles": len(invalid),
            "chembl_excluded": len(excluded),
            "censored_records": sum(1 for r in records if r.measurement.is_censored),
            "singleton_27": singleton_27,
            "exact_duplicate_27": dup_27,
            "conserved": len(invalid) + len(excluded) + singleton_27 + dup_27 == len(records),
            "unique_27_entities": total_27,
            "exact_duplicate_27_group_count": len(dup_groups),
            "threshold_discordant_27_group_count": sum(
                1 for g in dup_groups if g["threshold_discordant"]
            ),
        },
        "layer2_entities": {
            "total_entities_27": total_27,
            "unique_14_skeletons": len(by_14),
            "singleton_14_entities": single_14,
            "distinct_stereoisomer_14_entities": distinct_14,
            "ambiguous_collision_14_entities": amb_14,
            "clean_unique_entities": single_14 + distinct_14,
            "conserved": single_14 + distinct_14 + amb_14 == total_27,
            "distinct_stereoisomer_14_group_count": len(distinct_g),
            "distinct_stereoisomer_pair_counts": {
                "enantiomer_pair": pair_counts["enantiomer_pair"],
                "diastereomer_or_geometric_pair": pair_counts["diastereomer_or_geometric_pair"],
            },
            "ambiguous_collision_14_group_count": len(amb_g),
            "ambiguous_reason_counts": dict(Counter(g["reason"] for g in amb_g)),
        },
        "structural_quality": _structural_quality(valid, entities),
        "invalid_records": [r.to_dict() for r in invalid],
        "excluded_records": [r.to_dict() for r in excluded],
        "exact_duplicate_27_groups": dup_groups,
        "distinct_stereoisomer_14_groups": distinct_g,
        "ambiguous_collision_14_groups": amb_g,
    }
    return report, entities


def _pair_meta(tr_e: Entity27Summary, te_e: Entity27Summary) -> dict[str, Any]:
    return {
        "train_record_ids": list(tr_e.record_ids),
        "test_record_ids": list(te_e.record_ids),
        "train_readouts": list(tr_e.raw_readouts),
        "test_readouts": list(te_e.raw_readouts),
        **_compute_pair_diff(tr_e.target_mean, te_e.target_mean),
    }


def audit_cross_split_overlap(
    train_entities: Sequence[Entity27Summary],
    test_entities: Sequence[Entity27Summary],
) -> dict[str, Any]:
    """Compare train and test 27-char entities using the shared classify_14_group_entities."""
    train_by_27 = {ent.inchikey_27: ent for ent in train_entities}
    test_by_27 = {ent.inchikey_27: ent for ent in test_entities}
    exact_27 = [
        {
            "inchikey_27": ik27,
            "inchikey_14": train_by_27[ik27].inchikey_14,
            **_pair_meta(train_by_27[ik27], test_by_27[ik27]),
        }
        for ik27 in sorted(set(train_by_27) & set(test_by_27))
    ]
    train_by_14 = _group_by_14(train_entities)
    test_by_14 = _group_by_14(test_entities)
    shared_14 = sorted(set(train_by_14) & set(test_by_14))
    amb_pairs: list[dict[str, Any]] = []
    stereo_pairs: list[dict[str, Any]] = []
    for ik14 in shared_14:
        for tr_e, te_e in itertools.product(train_by_14[ik14], test_by_14[ik14]):
            if tr_e.inchikey_27 == te_e.inchikey_27:
                continue
            cls = classify_14_group_entities([tr_e, te_e])
            entry = {
                "inchikey_14": ik14,
                "group_class": cls["group_class"],
                "reason": cls["reason"],
                "train_inchikey_27": tr_e.inchikey_27,
                "test_inchikey_27": te_e.inchikey_27,
                **_pair_meta(tr_e, te_e),
            }
            if cls["group_class"] == "distinct_stereoisomer_14":
                entry["pair_type"] = cls["pair_details"][0]["pair_type"]
                stereo_pairs.append(entry)
            else:
                amb_pairs.append(entry)
    return {
        "train_entities_27": len(train_entities),
        "test_entities_27": len(test_entities),
        "shared_14_skeleton_count": len(shared_14),
        "exact_27_overlap_count": len(exact_27),
        "ambiguous_14_overlap_pair_count": len(amb_pairs),
        "distinct_stereoisomer_14_overlap_pair_count": len(stereo_pairs),
        "exact_27_overlaps": exact_27,
        "ambiguous_14_overlaps": amb_pairs,
        "distinct_stereoisomer_14_overlaps": stereo_pairs,
    }
