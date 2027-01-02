"""Sharded Stage 2 full pre-run engine (pure Python at module top level).

Provides deterministic sharding, SHA-verified shard resume, atomic bundle merging,
T5 migration, sub100 Gate 1 redundancy evaluation, and T1 shared-trunk export.
"""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from assayloop.data.pool_builder import spearman_rank_corr
from assayloop.tools.adapters import build_tool_adapter
from assayloop.tools.adapters.boltz2 import export_boltz2_conf_from_aff_predictions
from assayloop.tools.gates import align_scores_higher_is_better
from assayloop.tools.sanitizer import audit_tool_output_bundle, build_forbidden_token_set
from assayloop.tools.schema import (
    LabelFreeMolecule,
    ToolOutputBundle,
    ToolScoreRow,
    read_tool_output_bundle,
    write_tool_output_bundle,
)

EXPECTED_FORMAL_COUNTS: dict[str, int] = {
    "t1_mmp8": 430,
    "t2_fxa": 1015,
    "t5_openadmet_hlm": 1010,
}

_CPU_CLI_TOOLS: frozenset[str] = frozenset({"autodock4", "autodock4zn"})


def _isomer_count(mol: LabelFreeMolecule, isomers_by_key: Mapping[str, Mapping[str, Any]]) -> int:
    entry = isomers_by_key.get(mol.inchikey_27, {})
    return max(1, int(entry.get("n_isomers_kept", 1)))


def _pack_molecules_into_shards(
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    target_isomers: int,
) -> list[list[LabelFreeMolecule]]:
    if not molecules:
        return []
    ordered = sorted(molecules, key=lambda item: item.inchikey_27)
    shards: list[list[LabelFreeMolecule]] = []
    current: list[LabelFreeMolecule] = []
    cur_iso = 0
    for mol in ordered:
        n_iso = _isomer_count(mol, isomers_by_key)
        if current and cur_iso + n_iso > target_isomers:
            shards.append(current)
            current = []
            cur_iso = 0
        current.append(mol)
        cur_iso += n_iso
    if current:
        shards.append(current)
    return shards


def build_deterministic_shards(
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    *,
    target_isomers_per_shard: int,
    lead_inchikeys: Collection[str] = (),
) -> list[list[LabelFreeMolecule]]:
    """Deterministically bin molecules into atomic shards with optional lead-prefix isolation."""
    if target_isomers_per_shard <= 0:
        raise ValueError("target_isomers_per_shard must be positive.")
    lead_set = set(lead_inchikeys)
    lead_mols = [mol for mol in molecules if mol.inchikey_27 in lead_set]
    rest_mols = [mol for mol in molecules if mol.inchikey_27 not in lead_set]
    lead_shards = _pack_molecules_into_shards(lead_mols, isomers_by_key, target_isomers_per_shard)
    rest_shards = _pack_molecules_into_shards(rest_mols, isomers_by_key, target_isomers_per_shard)
    return [*lead_shards, *rest_shards]


def count_lead_shards(
    shards: Sequence[Sequence[LabelFreeMolecule]],
    lead_inchikeys: Collection[str],
) -> int:
    """Count leading shards composed entirely of molecules in lead_inchikeys."""
    lead_set = set(lead_inchikeys)
    if not lead_set:
        return 0
    count = 0
    for shard in shards:
        if shard and all(mol.inchikey_27 in lead_set for mol in shard):
            count += 1
        else:
            break
    return count


def _collect_all_pdb_ids(tools_cfg: Mapping[str, Any]) -> list[str]:
    pdbs: set[str] = set()
    for task_id in ("t1_mmp8", "t2_fxa"):
        sec = tools_cfg["receptors"][task_id]
        pdbs.update(str(p).upper() for p in sec["excluded_pdb_ids"])
        pdbs.update(str(cand["pdb_id"]).upper() for cand in sec["candidates"])
    return sorted(pdbs)


def _task_forbidden_tokens(
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
) -> dict[str, list[str]]:
    san_cfg = tools_cfg["sanitizer"]
    return build_forbidden_token_set(
        private_gt_dir=paths.private_gt,
        task_id=task_id,
        static_terms=san_cfg["static_forbidden_terms"],
        pdb_ids=_collect_all_pdb_ids(tools_cfg),
        censor_tokens=san_cfg["censor_tokens"],
    )


def _ensure_no_scratch_dirs(bundle_dir: Path) -> None:
    hits = list(bundle_dir.rglob("_scratch*"))
    if hits:
        raise RuntimeError(f"Leftover _scratch directory detected in {bundle_dir}: {hits[:3]}")


def is_valid_completed_shard(shard_dir: Path, expected_keys: Collection[str]) -> bool:
    """Return True if shard_dir passes SHA-256 verification and holds exact expected keys."""
    if not (shard_dir / "manifest.json").is_file():
        return False
    if list(shard_dir.rglob("_scratch*")):
        return False
    try:
        bundle = read_tool_output_bundle(shard_dir, verify_sha256=True)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        return False
    actual_keys = [row.inchikey_27 for row in bundle.rows]
    return len(actual_keys) == len(set(actual_keys)) and set(actual_keys) == set(expected_keys)


def _adapter_kwargs(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
    tool_id: str,
    spec: Mapping[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "receptor_dir": paths.receptors / task_id if task_id in {"t1_mmp8", "t2_fxa"} else None,
        "seed": int(tools_cfg["smoke_test"]["deterministic_seed"]),
        "work_dir": work_dir,
        "runtime_cfg": tools_cfg["gates"]["runtime"],
    }
    if bool(spec["is_cofolding"]):
        extra["ions"] = dict(tools_cfg["receptors"][task_id]["retained_ions"])
    if tool_id in _CPU_CLI_TOOLS:
        extra["backend"] = "cli"
    return extra


def _should_export_paired_conf(
    tools_cfg: Mapping[str, Any],
    task_id: str,
    tool_id: str,
    export_paired_conf_shards: bool,
) -> bool:
    if not export_paired_conf_shards or tool_id != "boltz2_aff":
        return False
    mapping = tools_cfg["tools"].get("boltz2_conf", {}).get("shared_trunk_source_by_task", {})
    return mapping.get(task_id) == "boltz2_aff"


def _export_paired_conf_shard(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
    shard_mols: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    work_dir: Path,
    conf_shard_dir: Path,
) -> dict[str, Any]:
    if conf_shard_dir.exists():
        shutil.rmtree(conf_shard_dir)
    conf_shard_dir.mkdir(parents=True, exist_ok=True)
    conf_res = export_boltz2_conf_from_aff_predictions(
        task_id=task_id,
        molecules=shard_mols,
        isomers_by_key=isomers_by_key,
        aff_predictions_root=work_dir / "boltz2_aff",
        output_bundle_dir=conf_shard_dir,
        conf_config=tools_cfg["tools"]["boltz2_conf"],
        receptor_dir=paths.receptors / task_id,
        write_bundle=True,
    )
    _ensure_no_scratch_dirs(conf_shard_dir)
    read_tool_output_bundle(conf_shard_dir, verify_sha256=True)
    return {
        "n_ok": sum(1 for row in conf_res.rows if row.status == "ok"),
        "n_failed": sum(1 for row in conf_res.rows if row.status == "failed"),
        "incremental_gpu_runtime_sec": 0.0,
    }


def _execute_single_shard(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
    tool_id: str,
    shard_idx: int,
    shard_mols: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    shard_dir: Path,
    work_dir: Path,
    conf_shard_dir: Path | None = None,
) -> dict[str, Any]:
    spec = tools_cfg["tools"][tool_id]
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    paired_summary: dict[str, Any] | None = None
    try:
        adapter = build_tool_adapter(tool_id, spec)
        extra_kw = _adapter_kwargs(
            paths=paths, tools_cfg=tools_cfg, task_id=task_id,
            tool_id=tool_id, spec=spec, work_dir=work_dir,
        )
        res = adapter.run_molecules(
            task_id=task_id, molecules=shard_mols, isomers_by_key=isomers_by_key,
            output_bundle_dir=shard_dir, **extra_kw,
        )
        if tool_id in _CPU_CLI_TOOLS and res.diagnostics.get("backend") != "cli":
            raise RuntimeError(
                f"Expected backend=='cli' for {tool_id}, got {res.diagnostics.get('backend')!r}"
            )
        write_tool_output_bundle(
            shard_dir, task_id=res.task_id, tool_id=res.tool_id, rows=res.rows,
            pose_format=res.pose_format, require_primary_score=res.require_primary_score,
            tool_version=res.tool_version,
        )
        _ensure_no_scratch_dirs(shard_dir)
        read_tool_output_bundle(shard_dir, verify_sha256=True)
        if conf_shard_dir is not None:
            paired_summary = _export_paired_conf_shard(
                paths=paths, tools_cfg=tools_cfg, task_id=task_id,
                shard_mols=shard_mols, isomers_by_key=isomers_by_key,
                work_dir=work_dir, conf_shard_dir=conf_shard_dir,
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    summary: dict[str, Any] = {
        "shard_index": shard_idx, "skipped": False, "n_molecules": len(shard_mols),
        "n_ok": sum(1 for row in res.rows if row.status == "ok"),
        "n_failed": sum(1 for row in res.rows if row.status == "failed"),
        "positive_energy_count": int(res.diagnostics.get("positive_energy_count", 0)),
        "runtime_sec": round(sum(row.runtime_sec for row in res.rows), 3),
        "paired_conf_exported": conf_shard_dir is not None,
    }
    if paired_summary is not None:
        summary["paired_conf"] = paired_summary
    return summary


def run_prerun_shards(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
    tool_id: str,
    shards: Sequence[Sequence[LabelFreeMolecule]],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    shards_root: Path,
    shard_start: int = 0,
    shard_end: int | None = None,
    work_root: Path | None = None,
    export_paired_conf_shards: bool = False,
) -> dict[str, Any]:
    """Execute a contiguous shard range with SHA-verified skip-on-resume semantics."""
    end_idx = len(shards) if shard_end is None else min(len(shards), shard_end)
    if shard_start < 0 or shard_start > end_idx:
        raise ValueError(f"Invalid shard range [{shard_start}, {end_idx}) for {len(shards)}.")
    paired_conf = _should_export_paired_conf(
        tools_cfg, task_id, tool_id, export_paired_conf_shards
    )
    task_shards_dir = shards_root / task_id / tool_id
    conf_shards_dir = shards_root / task_id / "boltz2_conf"
    base_work = work_root or (shards_root / "_work" / task_id / tool_id)
    results: list[dict[str, Any]] = []
    for idx in range(shard_start, end_idx):
        shard_mols = shards[idx]
        shard_dir = task_shards_dir / f"shard_{idx:04d}"
        conf_shard_dir = (conf_shards_dir / f"shard_{idx:04d}") if paired_conf else None
        expected_keys = [mol.inchikey_27 for mol in shard_mols]
        aff_ok = is_valid_completed_shard(shard_dir, expected_keys)
        conf_ok = conf_shard_dir is None or is_valid_completed_shard(conf_shard_dir, expected_keys)
        if aff_ok and conf_ok:
            results.append({"shard_index": idx, "skipped": True, "n_molecules": len(shard_mols)})
            continue
        results.append(
            _execute_single_shard(
                paths=paths, tools_cfg=tools_cfg, task_id=task_id, tool_id=tool_id,
                shard_idx=idx, shard_mols=shard_mols, isomers_by_key=isomers_by_key,
                shard_dir=shard_dir, work_dir=base_work / f"shard_{idx:04d}",
                conf_shard_dir=conf_shard_dir,
            )
        )
    return {"task_id": task_id, "tool_id": tool_id, "shards": results}


def _copy_shard_poses(bundle: ToolOutputBundle, dest_poses: Path) -> None:
    src_poses = bundle.bundle_dir / "poses"
    if not src_poses.is_dir():
        return
    dest_poses.mkdir(parents=True, exist_ok=True)
    for pose in sorted(src_poses.iterdir()):
        if pose.is_file():
            shutil.copy2(pose, dest_poses / pose.name)


def _count_positive_energy(rows: Sequence[ToolScoreRow]) -> int:
    hits = 0
    for row in rows:
        flag = str(row.extra_metrics.get("positive_energy_flag", "")).strip().lower()
        if flag in {"true", "1"}:
            hits += 1
    return hits


def _atomic_replace_dir(stage_dir: Path, final_dir: Path) -> None:
    backup_dir = final_dir.with_name(final_dir.name + ".bak")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if final_dir.exists():
        final_dir.replace(backup_dir)
    try:
        stage_dir.replace(final_dir)
    except Exception:
        if backup_dir.exists() and not final_dir.exists():
            backup_dir.replace(final_dir)
        raise
    if backup_dir.exists():
        shutil.rmtree(backup_dir)


def _audit_formal_bundle(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
    bundle_dir: Path,
    expected_inchikeys: Collection[str],
) -> dict[str, Any]:
    _ensure_no_scratch_dirs(bundle_dir)
    audit = audit_tool_output_bundle(
        bundle_dir,
        expected_inchikeys=expected_inchikeys,
        forbidden_tokens=_task_forbidden_tokens(paths, tools_cfg, task_id),
        manifest_exempt_keys=tools_cfg["sanitizer"]["manifest_exempt_keys"],
        formal_mode=True,
        expected_formal_count=EXPECTED_FORMAL_COUNTS[task_id],
        private_gt_dir=paths.private_gt,
    )
    if not audit["passed"]:
        raise RuntimeError(
            f"Formal audit failed for {task_id}/{bundle_dir.name}: {audit['issues']}"
        )
    return audit


def merge_prerun_shards(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    task_id: str,
    tool_id: str,
    expected_molecules: Sequence[LabelFreeMolecule],
    shards_root: Path,
    n_shards: int,
) -> dict[str, Any]:
    """Merge SHA-verified shards atomically into tool_outputs/ and run formal audit."""
    expected_keys = {mol.inchikey_27 for mol in expected_molecules}
    task_shards_dir = shards_root / task_id / tool_id
    final_dir = paths.tool_outputs / task_id / tool_id
    stage_dir = final_dir.with_name(f".{tool_id}.staging")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    merged_rows: dict[str, ToolScoreRow] = {}
    pose_format, require_primary, tool_version = "none", True, tool_id
    for idx in range(n_shards):
        bundle = read_tool_output_bundle(task_shards_dir / f"shard_{idx:04d}", verify_sha256=True)
        pose_format = bundle.pose_format
        require_primary = bool(bundle.manifest.get("require_primary_score", True))
        tool_version = str(bundle.manifest.get("tool_version", tool_id))
        _copy_shard_poses(bundle, stage_dir / "poses")
        for row in bundle.rows:
            if row.inchikey_27 in merged_rows:
                raise ValueError(f"Duplicate inchikey_27 across shards: {row.inchikey_27}")
            merged_rows[row.inchikey_27] = row
    if set(merged_rows) != expected_keys:
        raise ValueError(
            f"Shard union mismatch for {task_id}/{tool_id}: "
            f"got {len(merged_rows)}, expected {len(expected_keys)}."
        )
    rows_list = [merged_rows[k] for k in sorted(merged_rows)]
    write_tool_output_bundle(
        stage_dir, task_id=task_id, tool_id=tool_id, rows=rows_list,
        pose_format=pose_format, require_primary_score=require_primary, tool_version=tool_version,
    )
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    _atomic_replace_dir(stage_dir, final_dir)
    audit = _audit_formal_bundle(
        paths=paths, tools_cfg=tools_cfg, task_id=task_id,
        bundle_dir=final_dir, expected_inchikeys=expected_keys,
    )
    total_iso = sum(max(1, row.n_isomers_enumerated) for row in rows_list)
    total_rt = sum(row.runtime_sec for row in rows_list)
    n_failed = sum(1 for row in rows_list if row.status == "failed")
    return {
        "task_id": task_id, "tool_id": tool_id, "bundle_dir": str(final_dir),
        "row_count": len(rows_list), "n_ok": len(rows_list) - n_failed, "n_failed": n_failed,
        "failure_rate": n_failed / max(1, len(rows_list)),
        "positive_energy_count": _count_positive_energy(rows_list),
        "total_runtime_sec": round(total_rt, 3),
        "sec_per_isomer": round(total_rt / max(1, total_iso), 3),
        "audit": audit,
    }


def migrate_t5_smoke_to_formal(*, paths: Any, tools_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Copy verified T5 1,010-row smoke bundles into tool_outputs/ and run formal audits."""
    from assayloop.tools.schema import load_label_free_pool

    t5_pool = load_label_free_pool(paths.private_gt, "t5_openadmet_hlm")
    expected_keys = {mol.inchikey_27 for mol in t5_pool}
    t5_tools = sorted(
        tid for tid, spec in tools_cfg["tools"].items() if "t5_openadmet_hlm" in spec["tasks"]
    )
    migrated: dict[str, dict[str, Any]] = {}
    for tool_id in t5_tools:
        src_dir = paths.tool_outputs_smoke / "t5_openadmet_hlm" / tool_id
        read_tool_output_bundle(src_dir, verify_sha256=True)
        dst_dir = paths.tool_outputs / "t5_openadmet_hlm" / tool_id
        stage_dir = dst_dir.with_name(f".{tool_id}.staging")
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("scores.csv", "manifest.json", "details.json"):
            src_file = src_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, stage_dir / fname)
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        _atomic_replace_dir(stage_dir, dst_dir)
        migrated[tool_id] = _audit_formal_bundle(
            paths=paths, tools_cfg=tools_cfg, task_id="t5_openadmet_hlm",
            bundle_dir=dst_dir, expected_inchikeys=expected_keys,
        )
    return {"task_id": "t5_openadmet_hlm", "migrated_tools": migrated}


def _fisher_z_ci95(rho: float, n_obs: int) -> list[float] | None:
    if n_obs <= 3:
        return None
    clamped = max(-0.999999, min(0.999999, rho))
    z_val = math.atanh(clamped)
    se = 1.0 / math.sqrt(n_obs - 3)
    return [round(math.tanh(z_val - 1.96 * se), 6), round(math.tanh(z_val + 1.96 * se), 6)]


def _bootstrap_spearman_ci95(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    reps: int,
    seed: int,
) -> tuple[list[float] | None, int]:
    n_obs = len(xs)
    if n_obs < 3 or reps <= 0:
        return None, 0
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(reps):
        idxs = [rng.randrange(n_obs) for _ in range(n_obs)]
        bx = [xs[i] for i in idxs]
        by = [ys[i] for i in idxs]
        if len(set(bx)) < 2 or len(set(by)) < 2:
            continue
        draws.append(float(spearman_rank_corr(bx, by)))
    if not draws:
        return None, 0
    draws.sort()
    lo_idx = int(0.025 * (len(draws) - 1))
    hi_idx = int(0.975 * (len(draws) - 1))
    return [round(draws[lo_idx], 6), round(draws[hi_idx], 6)], len(draws)


def evaluate_sub100_gate1_decision(
    *,
    reference_bundle_dir: Path,
    candidate_bundle_dirs: Sequence[Path],
    ref_direction: str,
    cand_direction: str,
    sub100_inchikeys: Collection[str],
    threshold: float = 0.85,
    bootstrap_reps: int = 10000,
    seed: int = 2025,
) -> dict[str, Any]:
    """Compute signed Spearman and 95% CIs on sub100 for Gate 1 redundancy pruning."""
    ref_bundle = read_tool_output_bundle(reference_bundle_dir, verify_sha256=True)
    ref_raw = {
        r.inchikey_27: float(r.primary_score)
        for r in ref_bundle.rows if r.status == "ok" and r.primary_score is not None
    }
    cand_raw: dict[str, float] = {}
    for bdir in candidate_bundle_dirs:
        bundle = read_tool_output_bundle(bdir, verify_sha256=True)
        for row in bundle.rows:
            if row.status == "ok" and row.primary_score is not None:
                cand_raw[row.inchikey_27] = float(row.primary_score)
    ref_aligned = align_scores_higher_is_better(ref_raw, ref_direction)
    cand_aligned = align_scores_higher_is_better(cand_raw, cand_direction)
    sub_set = set(sub100_inchikeys)
    shared = sorted(sub_set & set(ref_aligned) & set(cand_aligned))
    if len(shared) < 10:
        raise ValueError(f"Insufficient shared successful sub100 molecules: {len(shared)}.")
    xs = [ref_aligned[k] for k in shared]
    ys = [cand_aligned[k] for k in shared]
    rho = float(spearman_rank_corr(xs, ys))
    boot_ci, valid_reps = _bootstrap_spearman_ci95(xs, ys, reps=bootstrap_reps, seed=seed)
    decision = "prune_redundant" if rho > threshold else "retain_independent"
    return {
        "n_sub100_requested": len(sub_set),
        "n_shared_ok": len(shared),
        "signed_spearman_rho": round(rho, 6),
        "threshold": threshold,
        "fisher_z_ci95": _fisher_z_ci95(rho, len(shared)),
        "bootstrap_ci95": boot_ci,
        "bootstrap_valid_reps": valid_reps,
        "decision": decision,
    }


def export_t1_boltz2_conf(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    aff_predictions_root: Path,
    isomers_by_key: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Export formal T1 boltz2_conf bundle from completed boltz2_aff predictions."""
    from assayloop.tools.schema import load_label_free_pool

    t1_pool = load_label_free_pool(paths.private_gt, "t1_mmp8")
    out_dir = paths.tool_outputs / "t1_mmp8" / "boltz2_conf"
    res = export_boltz2_conf_from_aff_predictions(
        task_id="t1_mmp8",
        molecules=t1_pool,
        isomers_by_key=isomers_by_key,
        aff_predictions_root=aff_predictions_root,
        output_bundle_dir=out_dir,
        conf_config=tools_cfg["tools"]["boltz2_conf"],
        receptor_dir=paths.receptors / "t1_mmp8",
        write_bundle=True,
    )
    audit = _audit_formal_bundle(
        paths=paths, tools_cfg=tools_cfg, task_id="t1_mmp8",
        bundle_dir=out_dir, expected_inchikeys={mol.inchikey_27 for mol in t1_pool},
    )
    return {
        "task_id": "t1_mmp8",
        "tool_id": "boltz2_conf",
        "diagnostics": res.diagnostics,
        "audit": audit,
    }
