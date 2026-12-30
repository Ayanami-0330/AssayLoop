"""Deterministic 3D stereoisomer enumeration, truncation audit, and isomer aggregation.

All RDKit imports stay strictly inside functions so pure-Python aggregation and
truncation-accounting tests run on lightweight local Windows setups.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

from assayloop.tools.schema import LabelFreeMolecule

FREQUENCY_BUCKET_ORDER: tuple[str, ...] = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8_untruncated",
    "gt8_truncated_top8",
)


def _bucket_label(n_enumerated: int, is_truncated: bool) -> str:
    if is_truncated:
        return "gt8_truncated_top8"
    if n_enumerated >= 8:
        return "8_untruncated"
    return str(max(1, n_enumerated))


def _failed_enum_entry() -> dict[str, Any]:
    return {
        "status": "failed",
        "error_code": "prep_failed",
        "isomer_smiles": [],
        "n_probe_enumerated": 0,
        "n_isomers_kept": 0,
        "is_truncated": False,
        "theoretical_count": 0,
        "unflagged_theoretical_overflow": False,
    }


def enumerate_molecule_stereoisomers(
    smiles: str,
    *,
    max_isomers_kept: int,
    probe_max_isomers: int,
    only_unassigned: bool = True,
    unique: bool = True,
    try_embedding: bool = True,
    random_seed: int = 2025,
    record_theoretical_count: bool = True,
) -> dict[str, Any]:
    """Enumerate unassigned stereoisomers with exact truncation detection."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers,
        GetStereoisomerCount,
        StereoEnumerationOptions,
    )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _failed_enum_entry()
    theoretical_count = int(GetStereoisomerCount(mol)) if record_theoretical_count else 0
    opts = StereoEnumerationOptions(
        tryEmbedding=try_embedding, onlyUnassigned=only_unassigned,
        unique=unique, maxIsomers=probe_max_isomers, rand=random_seed,
    )
    isomer_smiles = [Chem.MolToSmiles(iso, isomericSmiles=True)
                     for iso in EnumerateStereoisomers(mol, options=opts)]
    is_truncated = len(isomer_smiles) > max_isomers_kept
    kept = isomer_smiles[:max_isomers_kept]
    overflow = bool(
        record_theoretical_count and theoretical_count > max_isomers_kept and not is_truncated
    )
    return {
        "status": "ok" if kept else "failed",
        "error_code": "" if kept else "embedding_failed",
        "isomer_smiles": kept,
        "n_probe_enumerated": len(isomer_smiles),
        "n_isomers_kept": len(kept),
        "is_truncated": is_truncated,
        "theoretical_count": theoretical_count,
        "unflagged_theoretical_overflow": overflow,
    }


def run_stereo_census(
    molecules: Sequence[LabelFreeMolecule],
    *,
    stereo_cfg: Mapping[str, Any],
    enumerator_fn: Callable[..., dict[str, Any]] = enumerate_molecule_stereoisomers,
) -> dict[str, Any]:
    """Enumerate stereoisomers for flagged molecules and record per-molecule census stats."""
    max_kept = int(stereo_cfg["max_isomers_kept"])
    probe_max = int(stereo_cfg["probe_max_isomers"])
    seed = int(stereo_cfg["random_seed"])
    entries: dict[str, dict[str, Any]] = {}
    for mol in molecules:
        if not mol.needs_3d_stereo_enumeration:
            entries[mol.inchikey_27] = {
                "inchikey_27": mol.inchikey_27,
                "needs_enumeration": False,
                "status": "ok",
                "error_code": "",
                "isomer_smiles": [mol.standardized_smiles],
                "n_probe_enumerated": 1,
                "n_isomers_kept": 1,
                "is_truncated": False,
                "theoretical_count": 1,
                "unflagged_theoretical_overflow": False,
            }
            continue
        result = enumerator_fn(
            mol.standardized_smiles,
            max_isomers_kept=max_kept,
            probe_max_isomers=probe_max,
            only_unassigned=bool(stereo_cfg["only_unassigned"]),
            unique=bool(stereo_cfg["unique"]),
            try_embedding=bool(stereo_cfg["try_embedding"]),
            random_seed=seed,
            record_theoretical_count=bool(stereo_cfg["record_theoretical_count"]),
        )
        entries[mol.inchikey_27] = {
            "inchikey_27": mol.inchikey_27,
            "needs_enumeration": True,
            **result,
        }
    return {
        "max_isomers_kept": max_kept,
        "probe_max_isomers": probe_max,
        "entries": entries,
    }


def summarize_stereo_census(
    census_entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize exact isomer totals, truncation shares, and mutually exclusive buckets."""
    flagged = [entry for entry in census_entries.values() if bool(entry.get("needs_enumeration"))]
    total_flagged = len(flagged)
    bucket_counts: Counter[str] = Counter()
    truncated_keys: list[str] = []
    overflow_keys: list[str] = []
    failed_keys: list[str] = []

    for entry in sorted(flagged, key=lambda item: str(item["inchikey_27"])):
        ik27 = str(entry["inchikey_27"])
        is_trunc = bool(entry.get("is_truncated", False))
        if entry.get("status") != "ok":
            failed_keys.append(ik27)
        else:
            bucket_counts[_bucket_label(int(entry.get("n_isomers_kept", 0)), is_trunc)] += 1
        if is_trunc:
            truncated_keys.append(ik27)
        if bool(entry.get("unflagged_theoretical_overflow", False)):
            overflow_keys.append(ik27)

    ordered_buckets = {label: int(bucket_counts[label]) for label in FREQUENCY_BUCKET_ORDER}
    return {
        "total_unique_molecules": len(census_entries),
        "flagged_molecules": total_flagged,
        "total_isomers_all_molecules": sum(
            int(e.get("n_isomers_kept", 0)) for e in census_entries.values()
        ),
        "total_isomers_flagged_molecules": sum(int(e.get("n_isomers_kept", 0)) for e in flagged),
        "truncated_count": len(truncated_keys),
        "truncated_fraction": (len(truncated_keys) / total_flagged) if total_flagged else 0.0,
        "truncated_inchikeys": truncated_keys,
        "unflagged_theoretical_overflow_count": len(overflow_keys),
        "unflagged_theoretical_overflow_inchikeys": overflow_keys,
        "failed_enumeration_count": len(failed_keys),
        "failed_enumeration_inchikeys": failed_keys,
        "frequency_buckets": ordered_buckets,
        "bucket_conserved": (sum(ordered_buckets.values()) + len(failed_keys)) == total_flagged,
    }


def aggregate_isomer_outcomes(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    score_direction: str,
    n_isomers_enumerated: int,
    is_truncated: bool,
) -> dict[str, Any]:
    """Aggregate per-isomer tool outputs using best winning score and summed runtime."""
    if score_direction not in {"higher", "lower"}:
        raise ValueError(f"Expected 'higher' or 'lower' direction, got '{score_direction}'.")
    total_runtime = sum(float(item.get("runtime_sec", 0.0)) for item in outcomes)
    succeeded = [
        item for item in outcomes if item.get("status") == "ok" and item.get("score") is not None
    ]
    if not succeeded:
        err = str(outcomes[0].get("error_code", "docking_failed")) if outcomes else "prep_failed"
        return {
            "status": "failed",
            "error_code": err or "docking_failed",
            "primary_score": None,
            "mean_score": None,
            "winning_isomer_index": None,
            "winning_pose_path": None,
            "n_isomers_enumerated": n_isomers_enumerated,
            "n_isomers_succeeded": 0,
            "is_truncated": is_truncated,
            "runtime_sec": total_runtime,
        }

    sign = 1.0 if score_direction == "higher" else -1.0
    winner = max(succeeded, key=lambda item: sign * float(item["score"]))
    scores = [float(item["score"]) for item in succeeded]
    return {
        "status": "ok",
        "error_code": "",
        "primary_score": float(winner["score"]),
        "mean_score": float(statistics.fmean(scores)),
        "winning_isomer_index": winner.get("isomer_index"),
        "winning_pose_path": winner.get("pose_path"),
        "n_isomers_enumerated": n_isomers_enumerated,
        "n_isomers_succeeded": len(succeeded),
        "is_truncated": is_truncated,
        "runtime_sec": total_runtime,
    }


def summarize_ambiguous_14_groups(
    molecules: Sequence[LabelFreeMolecule],
    scores_by_inchikey: Mapping[str, float | None],
) -> list[dict[str, Any]]:
    """Record zero-label score spread within ambiguous 14-char stereoisomer groups."""
    grouped: dict[str, list[LabelFreeMolecule]] = {}
    for mol in molecules:
        if mol.is_ambiguous_14_group and mol.ambiguous_14_group_id:
            grouped.setdefault(mol.ambiguous_14_group_id, []).append(mol)

    summaries: list[dict[str, Any]] = []
    for group_id in sorted(grouped):
        members = grouped[group_id]
        vals = [
            float(scores_by_inchikey[m.inchikey_27])
            for m in members
            if scores_by_inchikey.get(m.inchikey_27) is not None
        ]
        summaries.append(
            {
                "group_id": group_id,
                "inchikey_14": members[0].inchikey_14,
                "member_count": len(members),
                "scored_count": len(vals),
                "score_min": min(vals) if vals else None,
                "score_max": max(vals) if vals else None,
                "score_spread": (max(vals) - min(vals)) if len(vals) >= 2 else None,
            }
        )
    return summaries
