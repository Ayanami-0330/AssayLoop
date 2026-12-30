"""Three-tier leakage auditing with target-isolated snapshots and 2D template similarity.

All cheminformatics imports remain inside functions so pure-Python overlap and snapshot
isolation tests execute cleanly on lightweight local Windows environments.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from assayloop.tools.gates import evaluate_direct_overlap_gate
from assayloop.tools.schema import LabelFreeMolecule


def classify_danazol_overlap(
    ext_inchikey_27: str | None,
    ext_inchikey_14: str | None,
    ext_has_unspecified_stereo: bool,
    *,
    pool_27: set[str],
    pool_by_14: Mapping[str, Sequence[LabelFreeMolecule]],
) -> str:
    """Apply the 27/14-char danazol rule returning exact/ambiguous/distinct/none."""
    if ext_inchikey_27 and ext_inchikey_27 in pool_27:
        return "exact_27"
    if not ext_inchikey_14 or ext_inchikey_14 not in pool_by_14:
        return "none"
    if ext_has_unspecified_stereo or any(
        m.needs_3d_stereo_enumeration for m in pool_by_14[ext_inchikey_14]
    ):
        return "ambiguous_14"
    return "distinct_stereoisomer_14"


def _compute_continuous_quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(float(v) for v in values)
    p90_idx = min(len(ordered) - 1, int(round(0.90 * (len(ordered) - 1))))
    return {
        "min": ordered[0],
        "p50": float(statistics.median(ordered)),
        "p90": ordered[p90_idx],
        "max": ordered[-1],
    }


def _match_record_sets(
    records: Sequence[Mapping[str, Any]],
    pool_27: set[str],
    pool_by_14: Mapping[str, Sequence[LabelFreeMolecule]],
) -> tuple[list[str], list[str], list[str]]:
    exact: set[str] = set()
    amb: set[str] = set()
    stereo: set[str] = set()
    for rec in records:
        ext_27 = rec.get("inchikey_27")
        ext_14 = rec.get("inchikey_14")
        ext_unspec = bool(rec.get("has_unspecified_stereo", False))
        if ext_27 and ext_27 in pool_27:
            exact.add(str(ext_27))
            continue
        if ext_14 and ext_14 in pool_by_14:
            for member in pool_by_14[str(ext_14)]:
                if ext_unspec or member.needs_3d_stereo_enumeration:
                    amb.add(member.inchikey_27)
                else:
                    stereo.add(member.inchikey_27)
    return sorted(exact), sorted(amb - exact), sorted(stereo - exact - amb)


def classify_three_tier_leakage(
    *,
    task_id: str,
    tool_id: str,
    pool_molecules: Sequence[LabelFreeMolecule],
    direct_label_records: Sequence[Mapping[str, Any]] | None,
    overlap_cfg: Mapping[str, Any],
    tier2_records: Sequence[Mapping[str, Any]] | None = None,
    template_2d_max_tanimoto: Sequence[float] | None = None,
    direct_snapshot_expected: bool = True,
) -> dict[str, Any]:
    """Classify leakage strictly into Tier 1 direct, Tier 2 non-label/3D, and Tier 3 2D."""
    pool_27 = {m.inchikey_27 for m in pool_molecules}
    pool_by_14: dict[str, list[LabelFreeMolecule]] = {}
    for mol in pool_molecules:
        pool_by_14.setdefault(mol.inchikey_14, []).append(mol)

    if direct_label_records is None and direct_snapshot_expected:
        t1_exact, t1_amb, t1_stereo = [], [], []
        gate4 = evaluate_direct_overlap_gate(
            0, len(pool_molecules), (), overlap_cfg=overlap_cfg, snapshot_available=False
        )
    else:
        t1_exact, t1_amb, t1_stereo = _match_record_sets(
            direct_label_records or (), pool_27, pool_by_14
        )
        union = sorted(set(t1_exact) | set(t1_amb))
        gate4 = evaluate_direct_overlap_gate(
            len(union), len(pool_molecules), union, overlap_cfg=overlap_cfg, snapshot_available=True
        )
    t2_exact, t2_amb, _ = _match_record_sets(tier2_records or (), pool_27, pool_by_14)
    return {
        "task_id": task_id, "tool_id": tool_id,
        "tier1_direct_label": {
            "snapshot_available": not (direct_label_records is None and direct_snapshot_expected),
            "exact_27_count": len(t1_exact), "ambiguous_14_count": len(t1_amb),
            "distinct_stereoisomer_14_count": len(t1_stereo),
            "exact_27_inchikeys": t1_exact, "ambiguous_14_inchikeys": t1_amb,
        },
        "tier2_nonlabel_or_3d": {
            "exact_27_count": len(t2_exact), "ambiguous_14_count": len(t2_amb),
            "inchikeys": sorted(set(t2_exact) | set(t2_amb)),
        },
        "tier3_template_similarity_2d_part1": {
            "metric": "max_2d_ecfp4_tanimoto_continuous",
            "note": "Continuous 2D similarity only; SuCOS-pocket 0.40/0.70 bins run in Part 2.",
            "n_molecules": len(template_2d_max_tanimoto or ()),
            "quantiles": _compute_continuous_quantiles(template_2d_max_tanimoto or ()),
        },
        "gate4_direct_overlap": gate4,
    }


def standardize_external_smiles_batch(
    smiles_list: Sequence[str],
    *,
    standardizer_fn: Callable[[str | None], Any] | None = None,
) -> list[dict[str, Any]]:
    """Standardize external snapshot SMILES via Stage 1 standardize_smiles_chembl."""
    if standardizer_fn is None:
        from assayloop.data.chemistry import standardize_smiles_chembl

        standardizer_fn = standardize_smiles_chembl
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    for smi in smiles_list:
        if smi in seen:
            continue
        seen.add(smi)
        std = standardizer_fn(smi)
        if std.inchikey_27 is None:
            continue
        has_unspec = (
            std.stereo_profile.needs_3d_stereo_enumeration if std.stereo_profile else False
        )
        records.append(
            {
                "inchikey_27": std.inchikey_27,
                "inchikey_14": std.inchikey_14,
                "has_unspecified_stereo": has_unspec,
            }
        )
    return records


def compute_2d_template_similarity_summary(
    query_smiles: Sequence[str],
    reference_smiles: Sequence[str],
) -> list[float]:
    """Compute per-query max 2D Morgan (ECFP4, r=2, 2048-bit) Tanimoto vs reference ligands."""
    from rdkit import Chem
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fps = [
        gen.GetFingerprint(mol)
        for smi in reference_smiles
        if (mol := Chem.MolFromSmiles(smi)) is not None
    ]
    if not ref_fps:
        return []
    out: list[float] = []
    for smi in query_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(0.0)
            continue
        fp = gen.GetFingerprint(mol)
        out.append(float(max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))))
    return out


def _row_matches_target(
    row: Mapping[str, str],
    tid_col: str | None,
    uni_col: str | None,
    task_id: str,
    uniprot_id: str | None,
) -> bool:
    if tid_col is not None and (row[tid_col] or "").strip() == task_id:
        return True
    return (
        uni_col is not None
        and uniprot_id is not None
        and (row[uni_col] or "").strip().upper() == uniprot_id.upper()
    )


def _resolve_snapshot_columns(
    fieldnames: Sequence[str],
    csv_path: Path,
    require_target_filter: bool,
) -> tuple[str, str | None, str | None]:
    cols = {c.lower(): c for c in fieldnames}
    smi_col = next((cols[k] for k in ("smiles", "canonical_smiles", "drug") if k in cols), None)
    if smi_col is None:
        raise ValueError(f"No SMILES column found in snapshot {csv_path}")
    tid_col, uni_col = cols.get("task_id"), cols.get("uniprot_id")
    if require_target_filter and tid_col is None and uni_col is None:
        raise ValueError(
            f"Shared snapshot {csv_path} requires 'task_id' or 'uniprot_id' column."
        )
    return smi_col, tid_col, uni_col


def _read_smiles_csv(
    csv_path: Path,
    *,
    task_id: str,
    uniprot_id: str | None,
    require_target_filter: bool,
) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        smi_col, tid_col, uni_col = _resolve_snapshot_columns(
            reader.fieldnames, csv_path, require_target_filter
        )
        rows = (
            row for row in reader
            if not require_target_filter
            or _row_matches_target(row, tid_col, uni_col, task_id, uniprot_id)
        )
        return [val for row in rows if (val := (row[smi_col] or "").strip())]


def load_target_filtered_snapshot_smiles(
    snapshots_dir: Path | None,
    snapshot_name: str,
    *,
    task_id: str,
    uniprot_id: str | None = None,
    require_target_filter: bool = False,
) -> list[str] | None:
    """Load task-scoped snapshot SMILES, preferring {task_id}_{snapshot_name}.csv."""
    if snapshots_dir is None:
        return None
    dedicated = snapshots_dir / f"{task_id}_{snapshot_name}.csv"
    if dedicated.is_file():
        return _read_smiles_csv(
            dedicated, task_id=task_id, uniprot_id=uniprot_id, require_target_filter=False
        )
    shared = snapshots_dir / f"{snapshot_name}.csv"
    if shared.is_file():
        return _read_smiles_csv(
            shared,
            task_id=task_id,
            uniprot_id=uniprot_id,
            require_target_filter=require_target_filter,
        )
    return None


def _resolve_tool_snapshot_records(
    snapshots_dir: Path | None,
    snapshot_name: str | None,
    *,
    task_id: str,
    uniprot_id: str | None,
    require_target_filter: bool,
    cache: dict[tuple[str, bool], list[dict[str, Any]] | None] | None = None,
) -> list[dict[str, Any]] | None:
    if not snapshot_name:
        return []
    cache_key = (snapshot_name, require_target_filter)
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    smiles = load_target_filtered_snapshot_smiles(
        snapshots_dir,
        snapshot_name,
        task_id=task_id,
        uniprot_id=uniprot_id,
        require_target_filter=require_target_filter,
    )
    records = None if smiles is None else standardize_external_smiles_batch(smiles)
    if cache is not None:
        cache[cache_key] = records
    return records


def run_task_leakage_audits(
    *,
    task_id: str,
    tool_configs: Mapping[str, Mapping[str, Any]],
    pool_molecules: Sequence[LabelFreeMolecule],
    snapshots_dir: Path | None,
    overlap_cfg: Mapping[str, Any],
    uniprot_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run three-tier leakage audits for all candidate tools assigned to task_id."""
    is_structure_task = task_id in {"t1_mmp8", "t2_fxa"}
    ref_smiles = (
        load_target_filtered_snapshot_smiles(
            snapshots_dir, "template_pdbs_incl_sanofi", task_id=task_id, uniprot_id=uniprot_id
        )
        if is_structure_task
        else None
    )
    t3_sims = (
        compute_2d_template_similarity_summary(
            [m.standardized_smiles for m in pool_molecules], ref_smiles
        )
        if ref_smiles
        else []
    )

    snapshot_cache: dict[tuple[str, bool], list[dict[str, Any]] | None] = {}
    results: dict[str, dict[str, Any]] = {}
    for tool_id, cfg in sorted(tool_configs.items()):
        if task_id not in cfg["tasks"]:
            continue
        direct_name = cfg.get("direct_label_snapshot")
        direct_records = _resolve_tool_snapshot_records(
            snapshots_dir,
            str(direct_name) if direct_name else None,
            task_id=task_id,
            uniprot_id=uniprot_id,
            require_target_filter=is_structure_task,
            cache=snapshot_cache,
        )
        tier2_name = cfg.get("tier2_snapshot")
        tier2_records = _resolve_tool_snapshot_records(
            snapshots_dir,
            str(tier2_name) if tier2_name else None,
            task_id=task_id,
            uniprot_id=uniprot_id,
            require_target_filter=False,
            cache=snapshot_cache,
        )
        results[tool_id] = classify_three_tier_leakage(
            task_id=task_id,
            tool_id=tool_id,
            pool_molecules=pool_molecules,
            direct_label_records=direct_records,
            overlap_cfg=overlap_cfg,
            tier2_records=tier2_records,
            template_2d_max_tanimoto=t3_sims if is_structure_task else [],
            direct_snapshot_expected=bool(direct_name),
        )
    return results
