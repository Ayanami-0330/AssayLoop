"""Thin CLI orchestrator for AssayLoop Stage 2 Part 1 (--phase cpu / --phase gpu_smoke).

Reads all thresholds strictly from configs/tools/pilot_tools.yaml and keeps every
function small and free of heavy top-level scientific imports.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop import __version__, load_data_paths, load_pilot_tools
from assayloop.tools.adapters import build_tool_adapter, select_stratified_smoke_subset
from assayloop.tools.gates import (
    build_cpu_pruning_manifest,
    compute_pairwise_positive_spearman,
    estimate_prerun_cu_budget,
    evaluate_checkpoint1,
    evaluate_failure_rate_gate,
    evaluate_reproducibility_gate,
    evaluate_reproducibility_summary,
    evaluate_runtime_gate,
    select_redundant_pruning,
)
from assayloop.tools.leakage import run_task_leakage_audits
from assayloop.tools.receptors import (
    export_selected_receptor,
    prepare_and_audit_candidate_receptors,
)
from assayloop.tools.reporting import write_stage2_audit_reports
from assayloop.tools.sanitizer import audit_tool_output_bundle, build_forbidden_token_set
from assayloop.tools.schema import (
    LabelFreeMolecule,
    load_label_free_pool,
    read_tool_output_bundle,
    write_tool_output_bundle,
)
from assayloop.tools.stereo import run_stereo_census, summarize_stereo_census

_ALL_TASKS = ("t1_mmp8", "t2_fxa", "t5_openadmet_hlm")


def _collect_all_pdb_ids(tools_cfg: Mapping[str, Any]) -> list[str]:
    pdbs: set[str] = set()
    for task_id in ("t1_mmp8", "t2_fxa"):
        sec = tools_cfg["receptors"][task_id]
        pdbs.update(str(p).upper() for p in sec["excluded_pdb_ids"])
        pdbs.update(str(cand["pdb_id"]).upper() for cand in sec["candidates"])
    return sorted(pdbs)


def _smoke_subset_for_task(
    task_id: str,
    pool: Sequence[LabelFreeMolecule],
    smoke_cfg: Mapping[str, Any],
    *,
    sample_size_override: int | None = None,
) -> list[LabelFreeMolecule]:
    if task_id == "t5_openadmet_hlm":
        return list(pool)
    size = int(sample_size_override or smoke_cfg["sample_size_per_task"])
    return select_stratified_smoke_subset(
        pool, sample_size=size, seed=int(smoke_cfg["stratification_seed"])
    )


def _compute_stereo_tables(
    pools: Mapping[str, Sequence[LabelFreeMolecule]],
    selected_tasks: Sequence[str],
    stereo_cfg: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    stereo_raw: dict[str, dict[str, Any]] = {}
    stereo_summary: dict[str, dict[str, Any]] = {}
    combined: dict[str, dict[str, Any]] = {}
    for tid in selected_tasks:
        if tid not in stereo_cfg["tasks_enabled"]:
            continue
        entries = run_stereo_census(pools[tid], stereo_cfg=stereo_cfg)["entries"]
        stereo_raw[tid] = entries
        stereo_summary[tid] = summarize_stereo_census(entries)
        for key, entry in entries.items():
            combined[f"{tid}:{key}"] = entry
    if combined:
        stereo_summary["combined_t1_t2"] = summarize_stereo_census(combined)
    return stereo_raw, stereo_summary


def _repro_mode(spec: Mapping[str, Any]) -> str:
    return str(spec["repro_mode"])


def _repro_record_path(out_dir: Path, task_id: str, tool_id: str) -> Path:
    return out_dir / "repro" / f"{task_id}__{tool_id}.json"


def _save_repro_record(
    out_dir: Path,
    task_id: str,
    tool_id: str,
    result: Mapping[str, Any],
) -> Path:
    target = _repro_record_path(out_dir, task_id, tool_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(dict(result), indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(target)
    return target


def _load_repro_record(out_dir: Path, task_id: str, tool_id: str) -> dict[str, Any] | None:
    target = _repro_record_path(out_dir, task_id, tool_id)
    if not target.is_file():
        return None
    return dict(json.loads(target.read_text(encoding="utf-8")))


def _redundancy_bundle_dir(out_dir: Path, task_id: str, tool_id: str) -> Path:
    return out_dir / "redundancy" / task_id / tool_id


def _is_fast_docking_tool(task_id: str, spec: Mapping[str, Any]) -> bool:
    return (
        task_id in {"t1_mmp8", "t2_fxa"}
        and bool(spec["is_ranking_tool"])
        and not bool(spec["is_cofolding"])
    )


def _run_adapter_with_repro(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path, task_id: str,
    tool_id: str, spec: Mapping[str, Any], molecules: Sequence[LabelFreeMolecule],
    isomers_map: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    bundle_dir = paths.tool_outputs_smoke / task_id / tool_id
    rerun_dir = out_dir / "reruns" / task_id / tool_id
    adapter = build_tool_adapter(tool_id, spec)
    extra_kw: dict[str, Any] = {
        "receptor_dir": paths.receptors / task_id if task_id in {"t1_mmp8", "t2_fxa"} else None,
        "seed": int(tools_cfg["smoke_test"]["deterministic_seed"]),
        "private_gt_dir": paths.private_gt,
        "model_output_dir": out_dir / "models",
        "runtime_cfg": tools_cfg["gates"]["runtime"],
    }
    if bool(spec["is_cofolding"]):
        extra_kw["ions"] = dict(tools_cfg["receptors"][task_id]["retained_ions"])
    if spec.get("upstream_docking_tool"):
        extra_kw["upstream_bundle_dir"] = (
            paths.tool_outputs_smoke / task_id / str(spec["upstream_docking_tool"])
        )
    res_a = adapter.run_molecules(
        task_id=task_id, molecules=molecules, isomers_by_key=isomers_map,
        output_bundle_dir=bundle_dir, **extra_kw,
    )
    write_tool_output_bundle(
        bundle_dir, task_id=res_a.task_id, tool_id=res_a.tool_id, rows=res_a.rows,
        pose_format=res_a.pose_format, require_primary_score=res_a.require_primary_score,
        tool_version=res_a.tool_version,
    )
    res_b = adapter.run_molecules(
        task_id=task_id, molecules=molecules, isomers_by_key=isomers_map,
        output_bundle_dir=rerun_dir, **extra_kw,
    )
    repro_result = evaluate_reproducibility_gate(
        res_a.rows, res_b.rows, mode=_repro_mode(spec),
        repro_cfg=tools_cfg["gates"]["reproducibility"],
        require_primary_score=res_a.require_primary_score,
    )
    _save_repro_record(out_dir, task_id, tool_id, repro_result)
    return repro_result


def _run_cpu_smoke_tools(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path,
    selected_tasks: Sequence[str], filtered_specs: Mapping[str, Mapping[str, Any]],
    pools: Mapping[str, Sequence[LabelFreeMolecule]],
    stereo_raw: Mapping[str, Mapping[str, Any]], pruning_manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    san_cfg, all_pdbs = tools_cfg["sanitizer"], _collect_all_pdb_ids(tools_cfg)
    sanitization: dict[str, dict[str, Any]] = {}
    repro: dict[str, dict[str, Any]] = {}
    for tid in selected_tasks:
        molecules = _smoke_subset_for_task(tid, pools[tid], tools_cfg["smoke_test"])
        expected_keys = {m.inchikey_27 for m in molecules}
        forbidden = build_forbidden_token_set(
            private_gt_dir=paths.private_gt, task_id=tid,
            static_terms=san_cfg["static_forbidden_terms"],
            pdb_ids=all_pdbs, censor_tokens=san_cfg["censor_tokens"],
        )
        sanitization[tid], repro[tid] = {}, {}
        for tool_id, spec in sorted(filtered_specs.items()):
            if tid not in spec["tasks"] or spec["compute_tier"] not in {"cpu", "cpu_high_mem"}:
                continue
            if not pruning_manifest["by_task"][tid][tool_id]["eligible_for_gpu_smoke"]:
                continue
            repro[tid][tool_id] = _run_adapter_with_repro(
                paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=tid,
                tool_id=tool_id, spec=spec, molecules=molecules,
                isomers_map=stereo_raw.get(tid, {}),
            )
            sanitization[tid][tool_id] = audit_tool_output_bundle(
                paths.tool_outputs_smoke / tid / tool_id,
                expected_inchikeys=expected_keys, forbidden_tokens=forbidden,
                manifest_exempt_keys=san_cfg["manifest_exempt_keys"],
                private_gt_dir=paths.private_gt,
            )
            if _is_fast_docking_tool(tid, spec):
                _run_and_persist_redundancy_bundle(
                    paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=tid,
                    pool=pools[tid], tool_id=tool_id, spec=spec,
                    stereo_map=stereo_raw.get(tid, {}),
                )
    return sanitization, repro


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return dict(loaded) if isinstance(loaded, Mapping) else {}


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(dict(payload), indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _merge_nested_task_map(
    existing: Mapping[str, Any],
    incoming: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {
        str(tid): dict(vals) for tid, vals in existing.items() if isinstance(vals, Mapping)
    }
    for tid, vals in incoming.items():
        if not isinstance(vals, Mapping):
            continue
        bucket = merged.setdefault(str(tid), {})
        bucket.update(dict(vals))
    return {tid: merged[tid] for tid in sorted(merged)}


def _merge_pruning_manifest(
    existing: Mapping[str, Any],
    incoming: Mapping[str, Any],
) -> dict[str, Any]:
    merged_by_task = _merge_nested_task_map(
        existing.get("by_task", {}),
        incoming.get("by_task", {}),
    )
    excluded: list[dict[str, str]] = []
    for task_id in sorted(merged_by_task):
        for tool_id, info in sorted(merged_by_task[task_id].items()):
            if not bool(info.get("eligible_for_gpu_smoke", True)):
                excluded.append(
                    {
                        "task_id": task_id,
                        "tool_id": tool_id,
                        "reason": str(info.get("reason", "")),
                    }
                )
    return {"by_task": merged_by_task, "excluded_gpu_pairs": excluded}


def _persist_cpu_state(
    out_dir: Path,
    pruning_manifest: Mapping[str, Any],
    stereo_raw: Mapping[str, Any],
    repro: Mapping[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pruning_path = out_dir / "cpu_pruning_manifest.json"
    stereo_path = out_dir / "stereo_census.json"
    repro_path = out_dir / "cpu_reproducibility.json"
    _write_json_atomic(
        pruning_path,
        _merge_pruning_manifest(_load_json_dict(pruning_path), pruning_manifest),
    )
    _write_json_atomic(
        stereo_path,
        _merge_nested_task_map(_load_json_dict(stereo_path), stereo_raw),
    )
    _write_json_atomic(
        repro_path,
        _merge_nested_task_map(_load_json_dict(repro_path), repro),
    )


def _run_cpu_phase(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path,
    selected_tasks: Sequence[str], selected_tools: set[str] | None,
    snapshots_dir: Path | None, enable_network: bool,
) -> dict[str, Any]:
    pools = {
        tid: load_label_free_pool(paths.private_gt, tid, include_cluster_key=True)
        for tid in selected_tasks
    }
    stereo_raw, stereo_summary = _compute_stereo_tables(
        pools, selected_tasks, tools_cfg["stereo_enumeration"]
    )
    receptors = {
        tid: prepare_and_audit_candidate_receptors(
            task_id=tid, receptor_cfg=tools_cfg["receptors"][tid],
            quality_gates=tools_cfg["receptors"]["quality_gates"],
            pool_molecules=pools[tid], receptors_root=paths.receptors,
            enable_network=enable_network,
            runtime_cfg=tools_cfg["gates"]["runtime"],
        )
        for tid in selected_tasks if tid in {"t1_mmp8", "t2_fxa"}
    }
    filtered = {
        k: v for k, v in tools_cfg["tools"].items() if selected_tools is None or k in selected_tools
    }
    leakage = {
        tid: run_task_leakage_audits(
            task_id=tid, tool_configs=filtered, pool_molecules=pools[tid],
            snapshots_dir=snapshots_dir, overlap_cfg=tools_cfg["gates"]["direct_label_overlap"],
            uniprot_id=tools_cfg["receptors"][tid]["uniprot_id"] if tid in {
                "t1_mmp8", "t2_fxa"
            } else None,
        )
        for tid in selected_tasks
    }
    pruning = build_cpu_pruning_manifest(leakage)
    san, repro = _run_cpu_smoke_tools(
        paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, selected_tasks=selected_tasks,
        filtered_specs=filtered, pools=pools, stereo_raw=stereo_raw, pruning_manifest=pruning,
    )
    _persist_cpu_state(out_dir, pruning, stereo_raw, repro)
    return {
        "metadata": {
            "phase": "cpu", "assayloop_version": __version__,
            "reference_gpu": tools_cfg["smoke_test"]["reference_gpu"],
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "label_free_whitelist_enforced": True,
        },
        "stereo_summary": stereo_summary, "receptors": receptors, "leakage": leakage,
        "cpu_pruning_manifest": pruning, "sanitization": san, "reproducibility": repro,
    }


def _evaluate_single_bundle(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path, task_id: str,
    tool_id: str, spec: Mapping[str, Any], smoke_mols: Sequence[LabelFreeMolecule],
    expected_keys: set[str], forbidden: Mapping[str, Sequence[str]],
    stereo_map: Mapping[str, Mapping[str, Any]], prior_repro: Mapping[str, Any],
    aggregate_only: bool,
) -> dict[str, Any] | None:
    bundle_dir = paths.tool_outputs_smoke / task_id / tool_id
    if not aggregate_only and spec["compute_tier"] == "gpu":
        repro_entry = _run_adapter_with_repro(
            paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=task_id,
            tool_id=tool_id, spec=spec, molecules=smoke_mols, isomers_map=stereo_map,
        )
    else:
        persisted = _load_repro_record(out_dir, task_id, tool_id)
        repro_entry = persisted if persisted is not None else prior_repro.get(tool_id)
    if not (bundle_dir / "manifest.json").is_file():
        return None
    gates_cfg, san_cfg = tools_cfg["gates"], tools_cfg["sanitizer"]
    loaded = read_tool_output_bundle(bundle_dir, verify_sha256=True)
    if repro_entry is not None and (aggregate_only or spec["compute_tier"] != "gpu"):
        repro_entry = evaluate_reproducibility_summary(
            repro_entry,
            mode=_repro_mode(spec),
            repro_cfg=gates_cfg["reproducibility"],
            require_primary_score=bool(
                loaded.manifest.get("require_primary_score", bool(spec["is_ranking_tool"]))
            ),
        )
    san_res = audit_tool_output_bundle(
        bundle_dir, expected_inchikeys=expected_keys, forbidden_tokens=forbidden,
        manifest_exempt_keys=san_cfg["manifest_exempt_keys"], private_gt_dir=paths.private_gt,
    )
    fail_res = evaluate_failure_rate_gate(
        sum(1 for r in loaded.rows if r.status == "failed"), len(loaded.rows),
        is_cofolding=bool(spec["is_cofolding"]), failure_cfg=gates_cfg["failure_rate"],
    )
    sec_iso = sum(r.runtime_sec for r in loaded.rows) / max(
        1, sum(max(1, r.n_isomers_enumerated) for r in loaded.rows)
    )
    rt_res = evaluate_runtime_gate(
        sec_iso,
        is_cofolding=bool(spec["is_cofolding"]),
        runtime_cfg=gates_cfg["runtime"],
        compute_tier=str(spec["compute_tier"]),
    )
    repro_ok = bool(repro_entry.get("passed", False)) if repro_entry else False
    return {
        "bundle": loaded, "san": san_res, "repro": repro_entry, "sec_per_iso": sec_iso,
        "fail_rate": fail_res["failure_rate"],
        "passed": bool(san_res["passed"] and fail_res["passed"] and rt_res["passed"] and repro_ok),
    }


def _load_persisted_redundancy_scores(
    out_dir: Path,
    task_id: str,
    tool_id: str,
) -> dict[str, float] | None:
    red_dir = _redundancy_bundle_dir(out_dir, task_id, tool_id)
    if not (red_dir / "manifest.json").is_file():
        return None
    bundle = read_tool_output_bundle(red_dir, verify_sha256=True)
    return {
        r.inchikey_27: float(r.primary_score)
        for r in bundle.rows if r.status == "ok" and r.primary_score is not None
    }


def _run_and_persist_redundancy_bundle(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path, task_id: str,
    pool: Sequence[LabelFreeMolecule], tool_id: str, spec: Mapping[str, Any],
    stereo_map: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    subset = _smoke_subset_for_task(
        task_id, pool, tools_cfg["smoke_test"],
        sample_size_override=int(tools_cfg["smoke_test"]["redundancy_sample_size"]),
    )
    red_dir = _redundancy_bundle_dir(out_dir, task_id, tool_id)
    extra_kw: dict[str, Any] = {
        "receptor_dir": paths.receptors / task_id,
        "seed": int(tools_cfg["smoke_test"]["deterministic_seed"]),
        "runtime_cfg": tools_cfg["gates"]["runtime"],
    }
    if spec.get("upstream_docking_tool"):
        extra_kw["upstream_bundle_dir"] = _redundancy_bundle_dir(
            out_dir, task_id, str(spec["upstream_docking_tool"])
        )
    res = build_tool_adapter(tool_id, spec).run_molecules(
        task_id=task_id, molecules=subset, isomers_by_key=stereo_map,
        output_bundle_dir=red_dir, **extra_kw,
    )
    write_tool_output_bundle(
        red_dir, task_id=res.task_id, tool_id=res.tool_id, rows=res.rows,
        pose_format=res.pose_format, require_primary_score=res.require_primary_score,
        tool_version=res.tool_version,
    )
    return {
        r.inchikey_27: float(r.primary_score)
        for r in res.rows if r.status == "ok" and r.primary_score is not None
    }


def _compute_task_redundancy(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path, task_id: str,
    pool: Sequence[LabelFreeMolecule], stereo_map: Mapping[str, Mapping[str, Any]],
    passed_tools: Sequence[Mapping[str, Any]], bundle_scores: Mapping[str, dict[str, float]],
    rho_dirs: Mapping[str, str], rho_meta: Mapping[str, Mapping[str, Any]],
    aggregate_only: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores = {tid: dict(vals) for tid, vals in bundle_scores.items()}
    for spec in passed_tools:
        if not _is_fast_docking_tool(task_id, spec):
            continue
        tid = str(spec["tool_id"])
        persisted = _load_persisted_redundancy_scores(out_dir, task_id, tid)
        if persisted is not None:
            scores[tid] = persisted
        elif not aggregate_only and spec["compute_tier"] == "gpu":
            ext = _run_and_persist_redundancy_bundle(
                paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=task_id,
                pool=pool, tool_id=tid, spec=spec, stereo_map=stereo_map,
            )
            if ext:
                scores[tid] = ext
    red_cfg = tools_cfg["gates"]["redundancy"]
    rho_matrix = compute_pairwise_positive_spearman(
        scores, rho_dirs, min_shared=int(red_cfg["min_shared_samples"])
    )
    prune_rho = select_redundant_pruning(rho_matrix, rho_meta, redundancy_cfg=red_cfg)
    dropped = set(prune_rho["pruned_tools"])
    admitted = [item for item in passed_tools if item["tool_id"] not in dropped]
    return {"matrix": rho_matrix, "pruning": prune_rho}, admitted


def _record_single_bundle_result(
    tool_id: str,
    spec: Mapping[str, Any],
    res: Mapping[str, Any],
    san_map: dict[str, Any],
    repro_map: dict[str, Any],
    timing_map: dict[str, float],
    rho_scores: dict[str, dict[str, float]],
    rho_dirs: dict[str, str],
    rho_meta: dict[str, dict[str, Any]],
    passed_tools: list[dict[str, Any]],
) -> None:
    san_map[tool_id], timing_map[tool_id] = res["san"], res["sec_per_iso"]
    if res["repro"] is not None:
        repro_map[tool_id] = res["repro"]
    if not res["passed"]:
        return
    if bool(spec["is_ranking_tool"]):
        rho_scores[tool_id] = {
            r.inchikey_27: float(r.primary_score)
            for r in res["bundle"].rows if r.status == "ok" and r.primary_score is not None
        }
        rho_dirs[tool_id] = str(spec["score_direction"])
        rho_meta[tool_id] = {
            "tool_id": tool_id, "training_regime": spec["training_regime"],
            "failure_rate": res["fail_rate"], "runtime_sec_per_isomer": res["sec_per_iso"],
        }
    passed_tools.append({"tool_id": tool_id, **spec})


def _evaluate_task_bundles(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path, task_id: str,
    pool: Sequence[LabelFreeMolecule], selected_tools: set[str] | None,
    stereo_raw: Mapping[str, Mapping[str, Any]], pruning_manifest: Mapping[str, Any],
    prior_repro: Mapping[str, Any], aggregate_only: bool,
) -> dict[str, Any]:
    smoke_cfg, san_cfg = tools_cfg["smoke_test"], tools_cfg["sanitizer"]
    smoke_mols = _smoke_subset_for_task(task_id, pool, smoke_cfg)
    expected_keys = {m.inchikey_27 for m in smoke_mols}
    forbidden = build_forbidden_token_set(
        private_gt_dir=paths.private_gt, task_id=task_id,
        static_terms=san_cfg["static_forbidden_terms"],
        pdb_ids=_collect_all_pdb_ids(tools_cfg), censor_tokens=san_cfg["censor_tokens"],
    )
    san_map, repro_map, timing_map = {}, dict(prior_repro), {}
    rho_scores, rho_dirs, rho_meta, passed_tools = {}, {}, {}, []
    for tool_id, spec in sorted(tools_cfg["tools"].items()):
        if task_id not in spec["tasks"] or (selected_tools and tool_id not in selected_tools):
            continue
        if not pruning_manifest["by_task"][task_id][tool_id]["eligible_for_gpu_smoke"]:
            continue
        res = _evaluate_single_bundle(
            paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=task_id,
            tool_id=tool_id, spec=spec, smoke_mols=smoke_mols, expected_keys=expected_keys,
            forbidden=forbidden, stereo_map=stereo_raw.get(task_id, {}),
            prior_repro=prior_repro, aggregate_only=aggregate_only,
        )
        if res is not None:
            _record_single_bundle_result(
                tool_id, spec, res, san_map, repro_map, timing_map,
                rho_scores, rho_dirs, rho_meta, passed_tools,
            )
    redundancy, admitted = _compute_task_redundancy(
        paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=task_id, pool=pool,
        stereo_map=stereo_raw.get(task_id, {}), passed_tools=passed_tools,
        bundle_scores=rho_scores, rho_dirs=rho_dirs, rho_meta=rho_meta,
        aggregate_only=aggregate_only,
    )
    return {
        "sanitization": san_map, "reproducibility": repro_map, "timings": timing_map,
        "redundancy": redundancy, "admitted": admitted,
    }


def _load_cpu_state(out_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prune_path = out_dir / "cpu_pruning_manifest.json"
    if not prune_path.is_file():
        raise FileNotFoundError(f"Missing CPU pruning manifest at {prune_path}. Run --phase cpu.")
    pruning = json.loads(prune_path.read_text(encoding="utf-8"))
    stereo_p, repro_p = out_dir / "stereo_census.json", out_dir / "cpu_reproducibility.json"
    stereo = json.loads(stereo_p.read_text(encoding="utf-8")) if stereo_p.is_file() else {}
    repro = json.loads(repro_p.read_text(encoding="utf-8")) if repro_p.is_file() else {}
    return pruning, stereo, repro


def _locked_receptor_map(receptors_root: Path) -> dict[str, str | None]:
    locked: dict[str, str | None] = {}
    for tid in ("t1_mmp8", "t2_fxa"):
        target = receptors_root / tid / "receptor_clean.pdb"
        locked[tid] = str(target) if target.is_file() else None
    return locked


def _resolve_isomer_counts(
    selected_tasks: Sequence[str],
    pools: Mapping[str, Sequence[LabelFreeMolecule]],
    stereo_summary: Mapping[str, Mapping[str, Any]],
) -> dict[str, int]:
    return {
        tid: int(stereo_summary[tid]["total_isomers_all_molecules"])
        if tid in stereo_summary else len(pools[tid])
        for tid in selected_tasks
    }


def _all_admitted_entries_passed(
    admitted_ids: Mapping[str, Sequence[str]],
    task_out: Mapping[str, Mapping[str, Any]],
    field_name: str,
) -> bool:
    if not any(admitted_ids.values()):
        return False
    for tid, tool_ids in admitted_ids.items():
        field_map = task_out[tid][field_name]
        for tool_id in tool_ids:
            entry = field_map.get(tool_id)
            if not entry or not bool(entry.get("passed", False)):
                return False
    return True


def _collect_shared_trunk_sources(
    tools_cfg: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    by_task: dict[str, dict[str, str]] = {}
    for tool_id, spec in tools_cfg["tools"].items():
        mapping = spec.get("shared_trunk_source_by_task") or {}
        for tid, src_tool in mapping.items():
            by_task.setdefault(str(tid), {})[str(tool_id)] = str(src_tool)
    return by_task


def _assemble_budget_and_cp1(
    *,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    selected_tasks: Sequence[str],
    pools: Mapping[str, Sequence[LabelFreeMolecule]],
    stereo_summary: Mapping[str, Mapping[str, Any]],
    task_out: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    ref_gpu_tier = str(tools_cfg["budget_and_checkpoint1"]["reference_gpu_tier"])
    tiers = {
        k: (ref_gpu_tier if v["compute_tier"] == "gpu" else str(v["compute_tier"]))
        for k, v in tools_cfg["tools"].items()
    }
    admitted_ids = {
        tid: [item["tool_id"] for item in res["admitted"]] for tid, res in task_out.items()
    }
    budget = estimate_prerun_cu_budget(
        isomer_counts_by_task=_resolve_isomer_counts(selected_tasks, pools, stereo_summary),
        measured_sec_per_isomer={tid: res["timings"] for tid, res in task_out.items()},
        tool_compute_tiers=tiers,
        budget_cfg=tools_cfg["budget_and_checkpoint1"],
        admitted_tool_ids_by_task=admitted_ids,
        shared_trunk_sources_by_task=_collect_shared_trunk_sources(tools_cfg),
    )
    cp1 = evaluate_checkpoint1(
        locked_receptors=_locked_receptor_map(paths.receptors),
        admitted_tools_by_task={tid: res["admitted"] for tid, res in task_out.items()},
        smoke_sanitization_passed=_all_admitted_entries_passed(
            admitted_ids, task_out, "sanitization"
        ),
        smoke_reproducibility_passed=_all_admitted_entries_passed(
            admitted_ids, task_out, "reproducibility"
        ),
        budget_summary=budget,
        budget_cfg=tools_cfg["budget_and_checkpoint1"],
    )
    return budget, cp1


def _run_gpu_smoke_phase(
    *, paths: Any, tools_cfg: Mapping[str, Any], out_dir: Path,
    selected_tasks: Sequence[str], selected_tools: set[str] | None, aggregate_only: bool,
) -> dict[str, Any]:
    pruning, stereo_raw, cpu_repro = _load_cpu_state(out_dir)
    stereo_summary = {tid: summarize_stereo_census(e) for tid, e in stereo_raw.items()}
    pools = {
        tid: load_label_free_pool(paths.private_gt, tid, include_cluster_key=True)
        for tid in selected_tasks
    }
    task_out = {
        tid: _evaluate_task_bundles(
            paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, task_id=tid, pool=pools[tid],
            selected_tools=selected_tools, stereo_raw=stereo_raw, pruning_manifest=pruning,
            prior_repro=cpu_repro.get(tid, {}), aggregate_only=aggregate_only,
        )
        for tid in selected_tasks
    }
    budget, cp1 = _assemble_budget_and_cp1(
        paths=paths, tools_cfg=tools_cfg, selected_tasks=selected_tasks,
        pools=pools, stereo_summary=stereo_summary, task_out=task_out,
    )
    return {
        "metadata": {
            "phase": "gpu_smoke", "assayloop_version": __version__,
            "reference_gpu": tools_cfg["smoke_test"]["reference_gpu"],
            "redundancy_sample_size": int(tools_cfg["smoke_test"]["redundancy_sample_size"]),
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "label_free_whitelist_enforced": True,
        },
        "stereo_summary": stereo_summary, "cpu_pruning_manifest": pruning,
        "sanitization": {tid: res["sanitization"] for tid, res in task_out.items()},
        "reproducibility": {tid: res["reproducibility"] for tid, res in task_out.items()},
        "redundancy": {tid: res["redundancy"] for tid, res in task_out.items()},
        "budget": budget, "checkpoint1": cp1,
    }


def _load_cpu_receptor_audit(out_dir: Path) -> dict[str, dict[str, Mapping[str, Any]]]:
    report_path = out_dir / "stage2_cpu_audit_report.json"
    if not report_path.is_file():
        return {}
    data = json.loads(report_path.read_text(encoding="utf-8"))
    receptors = data.get("receptors", {})
    return {
        tid: {str(entry["pdb_id"]).upper(): entry for entry in entries}
        for tid, entries in receptors.items()
    }


def _parse_lock_spec(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Expected TASK=PDB_ID for --lock-receptor, got '{spec}'.")
    raw_task, raw_pdb = spec.split("=", 1)
    task_id, pdb_id = raw_task.strip(), raw_pdb.strip().upper()
    if task_id not in {"t1_mmp8", "t2_fxa"}:
        raise ValueError(f"Unsupported receptor lock task '{task_id}'.")
    if len(pdb_id) != 4:
        raise ValueError(f"Expected 4-character PDB ID in '{spec}'.")
    return task_id, pdb_id


def _apply_receptor_locks(
    lock_specs: Sequence[str],
    *,
    paths: Any,
    out_dir: Path,
) -> list[dict[str, str]]:
    cpu_receptors = _load_cpu_receptor_audit(out_dir)
    locked: list[dict[str, str]] = []
    for spec in lock_specs:
        task_id, pdb_id = _parse_lock_spec(spec)
        cand_dir = paths.receptors / task_id / "candidates_clean" / pdb_id
        if not (cand_dir / "receptor_clean.pdb").is_file():
            raise FileNotFoundError(
                f"Cleaned candidate receptor not found for {task_id}={pdb_id}: {cand_dir}"
            )
        audit_entry = cpu_receptors.get(task_id, {}).get(pdb_id)
        if audit_entry is not None and not bool(audit_entry.get("all_passed", False)):
            raise ValueError(f"Receptor {task_id}={pdb_id} did not pass Gates 1-3.")
        dest_dir = paths.receptors / task_id
        export_selected_receptor(cand_dir, dest_dir)
        print(f"Locked receptor {task_id}={pdb_id} -> {dest_dir}")
        locked.append({"task_id": task_id, "pdb_id": pdb_id, "dest_dir": str(dest_dir)})
    return locked


def _dispatch_phase(
    args: argparse.Namespace,
    paths: Any,
    tools_cfg: Mapping[str, Any],
    out_dir: Path,
    selected_tools: set[str] | None,
) -> int:
    if args.phase == "cpu":
        report = _run_cpu_phase(
            paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, selected_tasks=args.tasks,
            selected_tools=selected_tools, snapshots_dir=args.snapshots_dir,
            enable_network=bool(args.enable_network),
        )
        write_stage2_audit_reports(report, out_dir, prefix="stage2_cpu_audit")
        return 0
    report = _run_gpu_smoke_phase(
        paths=paths, tools_cfg=tools_cfg, out_dir=out_dir, selected_tasks=args.tasks,
        selected_tools=selected_tools, aggregate_only=bool(args.aggregate_only),
    )
    write_stage2_audit_reports(report, out_dir, prefix="stage2_audit")
    status = report["checkpoint1"]["status"]
    print(f"Checkpoint 1 status: {status}")
    return 0 if (status == "PASS" or args.allow_hold) else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run AssayLoop Stage 2 Part 1 audit.")
    parser.add_argument("--phase", choices=["cpu", "gpu_smoke"], default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tasks", nargs="+", default=list(_ALL_TASKS))
    parser.add_argument("--tools", nargs="+", default=None)
    parser.add_argument("--snapshots-dir", type=Path, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument(
        "--lock-receptor",
        nargs="+",
        default=None,
        metavar="TASK=PDB",
        help="Export audited receptor assets into receptors/<task_id>/ (e.g. t1_mmp8=4QKZ).",
    )
    parser.add_argument("--network", dest="enable_network", action="store_true", default=True)
    parser.add_argument("--no-network", dest="enable_network", action="store_false")
    parser.add_argument("--allow-hold", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.phase is None and not args.lock_receptor:
        parser.error("Provide --phase, --lock-receptor, or both.")
    paths = load_data_paths(data_root=args.data_root)
    tools_cfg = load_pilot_tools()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (
        paths.reports / "stage2_audit"
    )
    selected_tools = set(args.tools) if args.tools else None
    exit_code = 0
    if args.phase is not None:
        exit_code = _dispatch_phase(args, paths, tools_cfg, out_dir, selected_tools)
    if args.lock_receptor:
        _apply_receptor_locks(args.lock_receptor, paths=paths, out_dir=out_dir)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
