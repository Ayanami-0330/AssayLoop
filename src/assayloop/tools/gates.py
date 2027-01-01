"""Pure-Python admission gates, positive Spearman pruning, CU budgeting, and Checkpoint 1.

All business thresholds are supplied explicitly from configs/tools/pilot_tools.yaml so a
single source of truth governs runtime decisions and unit tests.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

from assayloop.data.pool_builder import spearman_rank_corr
from assayloop.tools.schema import ToolScoreRow

_LEAKAGE_TIER_RANK: dict[str, int] = {
    "tier0_clean": 0,
    "tier2_nonlabel_or_3d": 1,
    "tier1_le_1pct": 2,
    "tier1_1_to_5pct": 3,
    "tier1_gt_5pct": 4,
    "missing_snapshot": 5,
}


def align_scores_higher_is_better(
    scores: Mapping[str, float],
    direction: str,
) -> dict[str, float]:
    """Align raw tool scores so larger numeric values represent stronger predictions."""
    if direction == "higher":
        return {k: float(v) for k, v in scores.items()}
    if direction == "lower":
        return {k: -float(v) for k, v in scores.items()}
    raise ValueError(f"Expected optimization direction 'higher' or 'lower', got '{direction}'.")


def compute_pairwise_positive_spearman(
    tool_scores: Mapping[str, Mapping[str, float]],
    tool_directions: Mapping[str, str],
    *,
    min_shared: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute signed direction-aligned Spearman correlation matrix across ranking tools.

    Values stay strictly signed so strong negative correlation (e.g. -0.90) is preserved
    as informative disagreement rather than pruned as redundant.
    """
    aligned = {
        tid: align_scores_higher_is_better(scores, tool_directions[tid])
        for tid, scores in tool_scores.items()
    }
    tool_ids = sorted(aligned.keys())
    matrix: dict[str, dict[str, dict[str, Any]]] = {tid: {} for tid in tool_ids}
    for idx_a, tid_a in enumerate(tool_ids):
        for tid_b in tool_ids[idx_a + 1:]:
            shared = sorted(set(aligned[tid_a]) & set(aligned[tid_b]))
            if len(shared) < min_shared:
                entry: dict[str, Any] = {"spearman": None, "n_shared": len(shared)}
            else:
                xs = [aligned[tid_a][key] for key in shared]
                ys = [aligned[tid_b][key] for key in shared]
                entry = {"spearman": float(spearman_rank_corr(xs, ys)), "n_shared": len(shared)}
            matrix[tid_a][tid_b] = entry
            matrix[tid_b][tid_a] = dict(entry)
    return matrix


def _tie_breaker_key(meta: Mapping[str, Any]) -> tuple[int, float, float, int, str]:
    leak_rank = _LEAKAGE_TIER_RANK.get(str(meta.get("leakage_bucket", "tier0_clean")), 5)
    return (
        leak_rank,
        float(meta.get("failure_rate", 1.0)),
        float(meta.get("runtime_sec_per_isomer", math.inf)),
        int(meta.get("dependency_complexity", 1)),
        str(meta.get("tool_id", "")),
    )


def _decide_redundant_pair(
    pair: tuple[str, str],
    rho: float,
    n_shared: int,
    threshold: float,
    tool_metadata: Mapping[str, Mapping[str, Any]],
    pruned: dict[str, str],
) -> dict[str, Any]:
    meta_a = {"tool_id": pair[0], **tool_metadata.get(pair[0], {})}
    meta_b = {"tool_id": pair[1], **tool_metadata.get(pair[1], {})}
    hist_a = str(meta_a.get("training_regime", "zero_shot_public")) == "in_domain_historical"
    hist_b = str(meta_b.get("training_regime", "zero_shot_public")) == "in_domain_historical"
    if hist_a != hist_b:
        return {
            "pair": list(pair),
            "spearman": rho,
            "n_shared": n_shared,
            "action": "exempt_historical_vs_zero_shot",
            "kept": pair[1] if hist_a else pair[0],
            "pruned": None,
        }
    if pair[0] in pruned or pair[1] in pruned:
        return {
            "pair": list(pair),
            "spearman": rho,
            "n_shared": n_shared,
            "action": "already_pruned",
            "kept": None,
            "pruned": None,
        }
    kept, dropped = (
        (pair[0], pair[1])
        if _tie_breaker_key(meta_a) <= _tie_breaker_key(meta_b)
        else (pair[1], pair[0])
    )
    pruned[dropped] = f"positive_spearman={rho:.4f}>{threshold:.2f} vs {kept}"
    return {
        "pair": list(pair),
        "spearman": rho,
        "n_shared": n_shared,
        "action": "pruned_redundant",
        "kept": kept,
        "pruned": dropped,
    }


def select_redundant_pruning(
    pairwise_matrix: Mapping[str, Mapping[str, Mapping[str, Any]]],
    tool_metadata: Mapping[str, Mapping[str, Any]],
    *,
    redundancy_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Prune redundant tools strictly when signed Spearman > +positive_spearman_threshold."""
    threshold = float(redundancy_cfg["positive_spearman_threshold"])
    pruned: dict[str, str] = {}
    flagged_pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for tid_a in sorted(pairwise_matrix.keys()):
        for tid_b, cell in sorted(pairwise_matrix[tid_a].items()):
            pair = (min(tid_a, tid_b), max(tid_a, tid_b))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            rho = cell.get("spearman")
            if rho is None or float(rho) <= threshold:
                continue
            flagged_pairs.append(
                _decide_redundant_pair(
                    pair,
                    float(rho),
                    int(cell.get("n_shared", 0)),
                    threshold,
                    tool_metadata,
                    pruned,
                )
            )
    return {"threshold": threshold, "flagged_pairs": flagged_pairs, "pruned_tools": pruned}


def evaluate_direct_overlap_gate(
    overlap_count: int,
    total_count: int,
    overlapping_inchikeys: Sequence[str],
    *,
    overlap_cfg: Mapping[str, Any],
    snapshot_available: bool = True,
) -> dict[str, Any]:
    """Evaluate Gate 4 direct label overlap and flag mandatory Stage 3 Top-40 sensitivity."""
    if not snapshot_available:
        return {
            "passed": False,
            "decision": "missing_snapshot",
            "leakage_bucket": "missing_snapshot",
            "overlap_count": None,
            "total_count": total_count,
            "overlap_fraction": None,
            "overlapping_inchikeys": [],
            "require_stage3_top40_sensitivity": False,
            "reason": "Direct training snapshot unavailable; overlap remains uncertified.",
        }
    if total_count <= 0:
        raise ValueError("total_count must be positive for direct overlap gate evaluation.")

    retain_max = float(overlap_cfg["retain_with_sensitivity_max"])
    replace_max = float(overlap_cfg["replace_preferred_max"])
    fraction = overlap_count / total_count
    if overlap_count == 0:
        decision, bucket, passed = "admit_clean", "tier0_clean", True
        reason = "Zero direct label overlap under 27/14-char danazol rule."
    elif fraction <= retain_max:
        decision, bucket, passed = "retain_with_sensitivity", "tier1_le_1pct", True
        reason = "Direct overlap <= retain limit; report Stage 3 Top-40 sensitivity."
    elif fraction <= replace_max:
        decision, bucket, passed = "replace_preferred_with_sensitivity", "tier1_1_to_5pct", True
        reason = "Direct overlap in replace band; prefer clean replacement or report sensitivity."
    else:
        decision, bucket, passed = "exclude_gt_5pct", "tier1_gt_5pct", False
        reason = "Direct label overlap exceeds exclusion threshold."
    return {
        "passed": passed,
        "decision": decision,
        "leakage_bucket": bucket,
        "overlap_count": overlap_count,
        "total_count": total_count,
        "overlap_fraction": fraction,
        "overlapping_inchikeys": sorted(set(overlapping_inchikeys)),
        "require_stage3_top40_sensitivity": overlap_count > 0,
        "reason": reason,
    }


def evaluate_failure_rate_gate(
    failed_count: int,
    total_count: int,
    *,
    is_cofolding: bool,
    failure_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate Gate 2 (co-folding) or Gate 3 (classical/ADMET) failure-rate limits."""
    if total_count <= 0:
        raise ValueError("total_count must be positive for failure-rate evaluation.")
    limit = float(
        failure_cfg["cofolding_max"] if is_cofolding else failure_cfg["classical_or_admet_max"]
    )
    rate = failed_count / total_count
    gate_id = "gate2_cofolding_failure_rate" if is_cofolding else "gate3_classical_failure_rate"
    return {
        "gate_id": gate_id,
        "passed": rate <= limit + 1e-12,
        "failed_count": failed_count,
        "total_count": total_count,
        "failure_rate": rate,
        "max_allowed": limit,
        "source_type": str(
            failure_cfg["cofolding_source_type"]
            if is_cofolding
            else failure_cfg["classical_source_type"]
        ),
    }


VALID_REPRO_MODES: frozenset[str] = frozenset(
    {
        "cpu",
        "gpu_deterministic_docking",
        "gpu_mc_docking",
        "cofolding_aff",
        "cofolding_conf",
    }
)


def evaluate_runtime_gate(
    sec_per_isomer: float,
    *,
    is_cofolding: bool,
    runtime_cfg: Mapping[str, Any],
    compute_tier: str = "gpu",
) -> dict[str, Any]:
    """Evaluate Gate 5 uncached per-isomer runtime using three compute-matched tiers."""
    if is_cofolding:
        limit = float(runtime_cfg["cofolding_max_sec_per_isomer"])
        runtime_tier = "cofolding"
    elif compute_tier in {"cpu", "cpu_high_mem"}:
        limit = float(runtime_cfg["cpu_physics_docking_max_sec_per_isomer"])
        runtime_tier = "cpu_physics_docking"
    else:
        limit = float(runtime_cfg["fast_tool_max_sec_per_isomer"])
        runtime_tier = "fast_gpu_tool"
    return {
        "passed": sec_per_isomer <= limit + 1e-12,
        "runtime_tier": runtime_tier,
        "sec_per_isomer": float(sec_per_isomer),
        "max_allowed_sec": limit,
        "reference_gpu": str(runtime_cfg["reference_gpu"]),
        "source_type": str(runtime_cfg["source_type"]),
    }


def _collect_rerun_diffs(
    keys: Sequence[str],
    map_a: Mapping[str, ToolScoreRow],
    map_b: Mapping[str, ToolScoreRow],
) -> tuple[list[float], list[float], list[float], str | None]:
    xs: list[float] = []
    ys: list[float] = []
    diffs: list[float] = []
    for key in keys:
        ra = map_a[key]
        rb = map_b[key]
        if ra.status != "ok" or rb.status != "ok":
            continue
        if ra.primary_score is None or rb.primary_score is None:
            return [], [], [], f"Missing primary_score for successful row {key}."
        xs.append(float(ra.primary_score))
        ys.append(float(rb.primary_score))
        diffs.append(abs(float(ra.primary_score) - float(rb.primary_score)))
    return xs, ys, diffs, None


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _validate_repro_mode(mode: str) -> None:
    if mode not in VALID_REPRO_MODES:
        raise ValueError(f"Unsupported reproducibility mode '{mode}'.")


_REPRO_TOLERANCE_SPECS: dict[str, tuple[str, str | None, str | None, str, str]] = {
    "gpu_deterministic_docking": (
        "gpu_deterministic_docking_min_spearman",
        None,
        None,
        "gpu_deterministic_docking_max_abs_diff_kcal",
        "Deterministic GPU tolerance failed.",
    ),
    "gpu_mc_docking": (
        "gpu_mc_docking_min_spearman",
        "gpu_mc_docking_median_abs_diff_kcal",
        "gpu_mc_docking_max_pose_rmsd_angstrom",
        "gpu_mc_docking_max_abs_diff_kcal",
        "GPU MC docking tolerance failed.",
    ),
    "cofolding_aff": (
        "cofolding_aff_min_spearman",
        "cofolding_aff_median_abs_diff_pic50",
        None,
        "cofolding_aff_max_abs_diff_pic50",
        "Co-folding affinity tolerance failed.",
    ),
    "cofolding_conf": (
        "cofolding_conf_min_spearman",
        "cofolding_conf_median_abs_diff_iptm",
        None,
        "cofolding_conf_max_abs_diff_iptm",
        "Co-folding confidence tolerance failed.",
    ),
}


def _missing_repro_metric(
    mode: str,
    rho: float | None,
    med_diff: float | None,
    max_pose_rmsd: float | None,
    med_key: str | None,
    rmsd_key: str | None,
) -> str | None:
    if rho is None:
        return f"Missing spearman for reproducibility mode '{mode}'."
    if med_key is not None and med_diff is None:
        return f"Missing median_abs_diff for reproducibility mode '{mode}'."
    if rmsd_key is not None and max_pose_rmsd is None:
        return f"Missing pose_rmsd_max_angstrom for {mode}."
    return None


def _check_repro_tolerance(
    mode: str,
    rho: float | None,
    med_diff: float | None,
    max_diff: float,
    max_pose_rmsd: float | None,
    repro_cfg: Mapping[str, Any],
) -> tuple[bool, str]:
    if mode == "cpu":
        ok = max_diff <= float(repro_cfg["cpu_max_abs_diff"])
        return ok, "Reproducibility gate passed." if ok else "CPU max_abs_diff exceeded."
    rho_key, med_key, rmsd_key, max_key, fail_msg = _REPRO_TOLERANCE_SPECS[mode]
    missing = _missing_repro_metric(mode, rho, med_diff, max_pose_rmsd, med_key, rmsd_key)
    if missing is not None:
        return False, missing
    checks = [float(rho) >= float(repro_cfg[rho_key]), max_diff <= float(repro_cfg[max_key])]
    if med_key is not None:
        checks.append(float(med_diff) <= float(repro_cfg[med_key]))
    if rmsd_key is not None:
        checks.append(float(max_pose_rmsd) <= float(repro_cfg[rmsd_key]))
    ok = all(checks)
    return ok, "Reproducibility gate passed." if ok else fail_msg


def _evaluate_numeric_repro(
    keys: Sequence[str],
    map_a: Mapping[str, ToolScoreRow],
    map_b: Mapping[str, ToolScoreRow],
    mode: str,
    status_ok: bool,
    status_frac: float,
    max_pose_rmsd_angstrom: float | None,
    repro_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    xs, ys, diffs, err = _collect_rerun_diffs(keys, map_a, map_b)
    if err or not diffs:
        return {
            "passed": False, "mode": mode, "n_molecules": len(keys),
            "status_match_fraction": status_frac,
            "pose_rmsd_max_angstrom": max_pose_rmsd_angstrom,
            "reason": err or "Zero mutually successful molecules available for comparison.",
        }
    max_diff = max(diffs)
    med_diff = float(statistics.median(diffs))
    rho = spearman_rank_corr(xs, ys) if len(xs) >= 2 else 1.0
    tol_ok, tol_reason = _check_repro_tolerance(
        mode, rho, med_diff, max_diff, max_pose_rmsd_angstrom, repro_cfg
    )
    passed = status_ok and tol_ok
    reason = tol_reason if status_ok else "Status code mismatch detected."
    return {
        "passed": passed, "mode": mode, "n_molecules": len(keys), "n_compared_ok": len(diffs),
        "status_match_fraction": status_frac, "spearman": rho,
        "median_abs_diff": med_diff, "max_abs_diff": max_diff,
        "pose_rmsd_max_angstrom": max_pose_rmsd_angstrom,
        "reason": reason,
    }


def evaluate_reproducibility_gate(
    run_a: Sequence[ToolScoreRow],
    run_b: Sequence[ToolScoreRow],
    *,
    mode: str,
    repro_cfg: Mapping[str, Any],
    require_primary_score: bool = True,
    max_pose_rmsd_angstrom: float | None = None,
) -> dict[str, Any]:
    """Evaluate Gate 6 fixed-seed rerun consistency using config-driven tolerances."""
    _validate_repro_mode(mode)
    map_a = {r.inchikey_27: r for r in run_a}
    map_b = {r.inchikey_27: r for r in run_b}
    if not map_a or set(map_a) != set(map_b):
        return {
            "passed": False, "mode": mode, "status_match_fraction": 0.0,
            "pose_rmsd_max_angstrom": max_pose_rmsd_angstrom,
            "reason": "Empty or mismatched inchikey_27 sets between reruns.",
        }
    keys = sorted(map_a)
    matches = sum(1 for k in keys if map_a[k].status == map_b[k].status)
    status_frac = matches / len(keys)
    status_ok = matches == len(keys) if bool(repro_cfg["require_identical_status_codes"]) else True
    if not require_primary_score:
        return {
            "passed": status_ok, "mode": mode, "n_molecules": len(keys),
            "status_match_fraction": status_frac, "spearman": None,
            "median_abs_diff": None, "max_abs_diff": None,
            "pose_rmsd_max_angstrom": max_pose_rmsd_angstrom,
            "reason": "Status codes match." if status_ok else "Status code mismatch detected.",
        }
    return _evaluate_numeric_repro(
        keys, map_a, map_b, mode, status_ok, status_frac, max_pose_rmsd_angstrom, repro_cfg
    )


def evaluate_reproducibility_summary(
    summary: Mapping[str, Any],
    *,
    mode: str,
    repro_cfg: Mapping[str, Any],
    require_primary_score: bool = True,
) -> dict[str, Any]:
    """Re-evaluate a persisted Gate 6 reproducibility summary against current thresholds."""
    _validate_repro_mode(mode)
    out = dict(summary)
    out["mode"] = mode
    raw_status = summary.get("status_match_fraction")
    if not _is_finite_number(raw_status):
        out["passed"] = False
        out["reason"] = "Missing status_match_fraction in persisted reproducibility summary."
        return out
    status_ok = (
        float(raw_status) >= 1.0 - 1e-12
        if bool(repro_cfg["require_identical_status_codes"])
        else True
    )
    if not status_ok:
        out["passed"] = False
        out["reason"] = "Status code mismatch detected."
        return out
    if not require_primary_score:
        out["passed"] = True
        out["reason"] = "Status codes match."
        return out
    raw_max = summary.get("max_abs_diff")
    if not _is_finite_number(raw_max):
        out["passed"] = False
        out["reason"] = "Missing max_abs_diff in persisted reproducibility summary."
        return out
    raw_rho = summary.get("spearman")
    raw_med = summary.get("median_abs_diff")
    raw_rmsd = summary.get("pose_rmsd_max_angstrom")
    rho = float(raw_rho) if _is_finite_number(raw_rho) else None
    med = float(raw_med) if _is_finite_number(raw_med) else None
    rmsd = float(raw_rmsd) if _is_finite_number(raw_rmsd) else None
    tol_ok, tol_reason = _check_repro_tolerance(mode, rho, med, float(raw_max), rmsd, repro_cfg)
    out["passed"] = tol_ok
    out["reason"] = tol_reason
    return out


def build_cpu_pruning_manifest(
    leakage_results: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build CPU pre-pruning decisions marking tools eligible for GPU smoke testing."""
    excluded_gpu_pairs: list[dict[str, str]] = []
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for task_id, tool_map in sorted(leakage_results.items()):
        by_task[task_id] = {}
        for tool_id, audit in sorted(tool_map.items()):
            gate4 = audit["gate4_direct_overlap"]
            eligible = gate4["decision"] != "exclude_gt_5pct"
            by_task[task_id][tool_id] = {
                "eligible_for_gpu_smoke": eligible,
                "decision": gate4["decision"],
                "reason": gate4["reason"],
            }
            if not eligible:
                excluded_gpu_pairs.append(
                    {"task_id": task_id, "tool_id": tool_id, "reason": str(gate4["reason"])}
                )
    return {"by_task": by_task, "excluded_gpu_pairs": excluded_gpu_pairs}


def _budget_entry_for_tool(
    *,
    task_id: str,
    tool_id: str,
    n_isomers: int,
    sec_per_iso: float,
    tier: str,
    hourly_rates: Mapping[str, Any],
    gpu_oh: float,
    cpu_oh: float,
    shared_src: str | None,
) -> dict[str, Any]:
    rate = float(hourly_rates[tier])
    if shared_src is not None:
        return {
            "task_id": task_id,
            "tool_id": tool_id,
            "compute_tier": tier,
            "hourly_cu_rate": rate,
            "n_isomers": n_isomers,
            "sec_per_isomer": 0.0,
            "estimated_hours": 0.0,
            "estimated_cu": 0.0,
            "derived_from_tool": shared_src,
            "incremental_gpu_runtime_sec": 0.0,
        }
    overhead = cpu_oh if tier in {"cpu", "cpu_high_mem"} else gpu_oh
    hours = (n_isomers * sec_per_iso) / 3600.0 + overhead
    return {
        "task_id": task_id,
        "tool_id": tool_id,
        "compute_tier": tier,
        "hourly_cu_rate": rate,
        "n_isomers": n_isomers,
        "sec_per_isomer": sec_per_iso,
        "estimated_hours": hours,
        "estimated_cu": hours * rate,
    }


def _resolve_shared_trunk_source(
    tool_id: str,
    task_shared: Mapping[str, str],
    tool_timings: Mapping[str, float],
    admitted_set: set[str] | None,
) -> str | None:
    cand_src = task_shared.get(tool_id)
    if cand_src is None or cand_src not in tool_timings:
        return None
    if admitted_set is not None and cand_src not in admitted_set:
        return None
    return cand_src


def estimate_prerun_cu_budget(
    *,
    isomer_counts_by_task: Mapping[str, int],
    measured_sec_per_isomer: Mapping[str, Mapping[str, float]],
    tool_compute_tiers: Mapping[str, str],
    budget_cfg: Mapping[str, Any],
    admitted_tool_ids_by_task: Mapping[str, Sequence[str]] | None = None,
    shared_trunk_sources_by_task: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Project Part 2 Colab CU spend for admitted tools with shared-trunk deduplication."""
    hourly_rates = budget_cfg["gpu_hourly_cu_rates"]
    gpu_oh = float(budget_cfg["fixed_overhead_hours_per_gpu_tool"])
    cpu_oh = float(budget_cfg["fixed_overhead_hours_per_cpu_tool"])
    warning_limit = float(budget_cfg["total_cu_warning_limit"])
    balance_cu = float(budget_cfg["colab_pro_balance_cu_snapshot"])
    breakdown: list[dict[str, Any]] = []
    excluded_tools: list[dict[str, str]] = []
    total_cu = 0.0
    for task_id, tool_timings in sorted(measured_sec_per_isomer.items()):
        admitted_set = (
            set(admitted_tool_ids_by_task[task_id])
            if admitted_tool_ids_by_task is not None and task_id in admitted_tool_ids_by_task
            else None
        )
        task_shared = (shared_trunk_sources_by_task or {}).get(task_id, {})
        n_isomers = int(isomer_counts_by_task[task_id])
        for tool_id, sec_per_iso in sorted(tool_timings.items()):
            if admitted_set is not None and tool_id not in admitted_set:
                excluded_tools.append({"task_id": task_id, "tool_id": tool_id})
                continue
            item = _budget_entry_for_tool(
                task_id=task_id, tool_id=tool_id, n_isomers=n_isomers,
                sec_per_iso=float(sec_per_iso), tier=tool_compute_tiers[tool_id],
                hourly_rates=hourly_rates, gpu_oh=gpu_oh, cpu_oh=cpu_oh,
                shared_src=_resolve_shared_trunk_source(
                    tool_id, task_shared, tool_timings, admitted_set
                ),
            )
            total_cu += float(item["estimated_cu"])
            breakdown.append(item)
    return {
        "breakdown": breakdown, "excluded_from_budget": excluded_tools,
        "total_estimated_cu": total_cu, "warning_limit_cu": warning_limit,
        "balance_cu_snapshot": balance_cu, "projected_remaining_cu": balance_cu - total_cu,
        "within_budget": total_cu <= warning_limit,
    }


def _evaluate_task_tool_quota(
    tools: Sequence[Mapping[str, Any]],
    *,
    min_total: int,
    min_ranking: int,
) -> dict[str, Any]:
    primary = [t for t in tools if str(t.get("arena_role", "primary_candidate")) != (
        "optional_r2_contingency"
    )]
    contingency = [t for t in tools if str(t.get("arena_role", "primary_candidate")) == (
        "optional_r2_contingency"
    )]
    ranking_primary = sum(1 for item in primary if bool(item.get("is_ranking_tool", False)))
    passed = len(primary) >= min_total and ranking_primary >= min_ranking
    return {
        "total_admitted_primary": len(primary),
        "ranking_admitted_primary": ranking_primary,
        "contingency_admitted": [str(item["tool_id"]) for item in contingency],
        "min_total_required": min_total,
        "min_ranking_required": min_ranking,
        "passed": passed,
    }


def evaluate_checkpoint1(
    *,
    locked_receptors: Mapping[str, str | None],
    admitted_tools_by_task: Mapping[str, Sequence[Mapping[str, Any]]],
    smoke_sanitization_passed: bool,
    smoke_reproducibility_passed: bool,
    budget_summary: Mapping[str, Any],
    budget_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the 4 Checkpoint 1 gates governing entry into full GPU pre-run."""
    min_total = int(budget_cfg["min_admitted_tools_per_task"])
    min_ranking = int(budget_cfg["min_independent_ranking_tools_per_task"])
    receptor_missing = [tid for tid in ("t1_mmp8", "t2_fxa") if not locked_receptors.get(tid)]
    cond1_ok = len(receptor_missing) == 0

    task_checks = {
        tid: _evaluate_task_tool_quota(tools, min_total=min_total, min_ranking=min_ranking)
        for tid, tools in sorted(admitted_tools_by_task.items())
    }
    cond2_ok = bool(task_checks) and all(item["passed"] for item in task_checks.values())
    cond3_ok = bool(smoke_sanitization_passed) and bool(smoke_reproducibility_passed)
    cond4_ok = bool(budget_summary["within_budget"])
    checks = {
        "locked_receptors": {
            "passed": cond1_ok,
            "missing_tasks": receptor_missing,
            "locked": dict(locked_receptors),
        },
        "minimum_admitted_tools": {"passed": cond2_ok, "by_task": task_checks},
        "smoke_sanitization_and_repro": {
            "passed": cond3_ok,
            "sanitization_passed": bool(smoke_sanitization_passed),
            "reproducibility_passed": bool(smoke_reproducibility_passed),
        },
        "compute_budget": {
            "passed": cond4_ok,
            "total_estimated_cu": float(budget_summary["total_estimated_cu"]),
            "warning_limit_cu": float(budget_summary["warning_limit_cu"]),
        },
    }
    overall = cond1_ok and cond2_ok and cond3_ok and cond4_ok
    return {"status": "PASS" if overall else "HOLD", "overall_passed": overall, "checks": checks}
