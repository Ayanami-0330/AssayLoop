"""Pure rendering module for Stage 2 audit reports (zero heavy dependencies).

All numbers and verdicts are rendered dynamically from structured audit outputs produced
by stereo.py, receptors.py, leakage.py, sanitizer.py, and gates.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from assayloop.tools.stereo import FREQUENCY_BUCKET_ORDER
from assayloop.utils.common import fmt_float, fmt_pct


def _render_stereo_section(stereo_summary: Mapping[str, Any]) -> list[str]:
    lines = ["## Stereoisomer Enumeration & Truncation Audit", ""]
    if not stereo_summary:
        return [*lines, "Not executed in this phase.", ""]

    lines.append(
        "| Scope | Unique Mols | Flagged (3D Enum) | Total Isomers (All) | "
        "Total Isomers (Flagged) | Truncated (`>8`) | Truncated Share | "
        "Unflagged Theoretical Overflow | Bucket Conserved |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for scope in ("t1_mmp8", "t2_fxa", "combined_t1_t2"):
        row = stereo_summary.get(scope)
        if not row:
            continue
        lines.append(
            f"| `{scope}` | {row['total_unique_molecules']} | {row['flagged_molecules']} | "
            f"{row['total_isomers_all_molecules']} | {row['total_isomers_flagged_molecules']} | "
            f"{row['truncated_count']} | {fmt_pct(float(row['truncated_fraction']))} | "
            f"{row['unflagged_theoretical_overflow_count']} | "
            f"{'YES' if row['bucket_conserved'] else 'NO'} |"
        )
    lines.append("")
    header_cols = ["Scope", *FREQUENCY_BUCKET_ORDER, "Failed"]
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("| :--- | " + " | ".join(["---:"] * (len(header_cols) - 1)) + " |")
    for scope in ("t1_mmp8", "t2_fxa", "combined_t1_t2"):
        row = stereo_summary.get(scope)
        if not row:
            continue
        buckets = row.get("frequency_buckets", {})
        vals = [str(buckets.get(label, 0)) for label in FREQUENCY_BUCKET_ORDER]
        vals.append(str(row.get("failed_enumeration_count", 0)))
        lines.append(f"| `{scope}` | " + " | ".join(vals) + " |")
    lines.append("")

    trunc_keys = [
        f"{scope}:{key}"
        for scope in ("t1_mmp8", "t2_fxa")
        for key in stereo_summary.get(scope, {}).get("truncated_inchikeys", ())
    ]
    if trunc_keys:
        return [*lines, f"**Truncated `inchikey_27` list ({len(trunc_keys)}):**", "", "```text",
                *trunc_keys, "```", ""]
    return [*lines, "No molecules triggered `is_truncated == True`.", ""]


def _format_min_buffer_dist(item: Mapping[str, Any]) -> str:
    bufs = item.get("buffer_distances_to_ligand") or {}
    if not bufs:
        return "none"
    nearest_name, nearest_info = min(
        bufs.items(),
        key=lambda kv: float(kv[1]["min_distance_to_ligand_angstrom"]),
    )
    return f"{nearest_name} {fmt_float(nearest_info['min_distance_to_ligand_angstrom'], 2)}"


def _render_receptor_section(receptors: Mapping[str, Any]) -> list[str]:
    lines = ["## Independent Holo Receptor Comparison", ""]
    if not receptors:
        return [*lines, "Not executed in this phase.", ""]

    lines.append(
        "| Task | PDB | Res (A) | R_work | R_free | Delta R | Ions OK | Min Buf Dist (A) | "
        "Max 2D Tanimoto | RMSD (A) | Gate 1 | Gate 2 | Gate 3 | Status |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- | ---: | ---: | "
        ":---: | :---: | :---: | :--- |"
    )
    for task_id, entries in sorted(receptors.items()):
        for item in entries:
            ions_ok = item.get("retained_ion_count_passed", "n/a")
            lines.append(
                f"| `{task_id}` | `{item.get('pdb_id')}` | "
                f"{fmt_float(item.get('resolution_angstrom'), 2)} | "
                f"{fmt_float(item.get('r_work'), 3)} | "
                f"{fmt_float(item.get('r_free'), 3)} | "
                f"{fmt_float(item.get('delta_r'), 3)} | "
                f"{ions_ok} | {_format_min_buffer_dist(item)} | "
                f"{fmt_float(item.get('max_2d_ecfp4_tanimoto'), 3)} | "
                f"{fmt_float(item.get('redock_rmsd_angstrom'), 2)} | "
                f"{item.get('gate1_quality_and_metal', 'n/a')} | "
                f"{item.get('gate2_exact_zero_overlap', 'n/a')} | "
                f"{item.get('gate3_redock_rmsd', 'n/a')} | "
                f"{item.get('status', 'n/a')} |"
            )
    return [*lines, ""]


def _render_leakage_section(
    leakage: Mapping[str, Any],
    pruning_manifest: Mapping[str, Any],
) -> list[str]:
    lines = ["## Three-Tier Leakage Audit & CPU Pruning Manifest", ""]
    if not leakage:
        return [*lines, "Not executed in this phase.", ""]

    lines.append(
        "| Task | Tool | Direct Exact 27 | Direct Amb 14 | Tier 2 Non-Label/3D | "
        "Gate 4 Decision | Eligible for GPU Smoke |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | :---: |")
    prune_map = pruning_manifest.get("by_task", {})
    for task_id, tool_map in sorted(leakage.items()):
        for tool_id, audit in sorted(tool_map.items()):
            t1 = audit.get("tier1_direct_label", {})
            t2 = audit.get("tier2_nonlabel_or_3d", {})
            g4 = audit.get("gate4_direct_overlap", {})
            eligible = prune_map.get(task_id, {}).get(tool_id, {}).get(
                "eligible_for_gpu_smoke", True
            )
            t2_total = int(t2.get("exact_27_count", 0)) + int(t2.get("ambiguous_14_count", 0))
            lines.append(
                f"| `{task_id}` | `{tool_id}` | {t1.get('exact_27_count', 'n/a')} | "
                f"{t1.get('ambiguous_14_count', 'n/a')} | {t2_total} | "
                f"`{g4.get('decision', 'n/a')}` | {'YES' if eligible else 'NO'} |"
            )
    return [*lines, ""]


def _render_sanitization_section(sanitization: Mapping[str, Any]) -> list[str]:
    if not sanitization:
        return []
    lines = [
        "## Smoke Bundle Sanitization & Consistency", "",
        "| Task | Tool | Rows | OK | Failed | Dev-Train Overlap | Passed |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for task_id, tool_map in sorted(sanitization.items()):
        for tool_id, res in sorted(tool_map.items()):
            lines.append(
                f"| `{task_id}` | `{tool_id}` | {res.get('row_count', 0)} | "
                f"{res.get('n_ok', 0)} | {res.get('n_failed', 0)} | "
                f"{res.get('dev_train_overlap_count', 0)} | "
                f"{'PASS' if res.get('passed') else 'FAIL'} |"
            )
    return [*lines, ""]


def _render_budget_and_cp1(budget: Mapping[str, Any], cp1: Mapping[str, Any]) -> list[str]:
    lines = ["## Compute Budget Projection & Checkpoint 1 Verdict", ""]
    if budget:
        lines.append(
            f"- Projected total compute (admitted tools only): "
            f"**{fmt_float(budget.get('total_estimated_cu'), 2)} CU** "
            f"(warning limit: {fmt_float(budget.get('warning_limit_cu'), 1)} CU, "
            f"snapshot balance: {fmt_float(budget.get('balance_cu_snapshot'), 2)} CU)."
        )
        lines.append("")
        breakdown = budget.get("breakdown", [])
        if breakdown:
            lines.append("| Task | Tool | Tier | Isomers | sec/isomer | Est. Hours | Est. CU |")
            lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
            for item in breakdown:
                tier_label = (
                    f"{item['compute_tier']} (shared:{item['derived_from_tool']})"
                    if item.get("derived_from_tool")
                    else str(item["compute_tier"])
                )
                lines.append(
                    f"| `{item['task_id']}` | `{item['tool_id']}` | `{tier_label}` | "
                    f"{item['n_isomers']} | {fmt_float(item['sec_per_isomer'], 2)} | "
                    f"{fmt_float(item['estimated_hours'], 2)} | "
                    f"{fmt_float(item['estimated_cu'], 2)} |"
                )
            lines.append("")
        excluded = budget.get("excluded_from_budget", [])
        if excluded:
            names = ", ".join(f"`{e['task_id']}:{e['tool_id']}`" for e in excluded)
            lines.extend([f"- Excluded from budget projection: {names}.", ""])
    if cp1:
        lines.extend([f"**Checkpoint 1 status: `{cp1.get('status', 'HOLD')}`**", ""])
        for name, check in cp1.get("checks", {}).items():
            lines.append(f"- [{'PASS' if check.get('passed') else 'HOLD'}] `{name}`")
        lines.append("")
    return lines


def render_stage2_audit_markdown(report: Mapping[str, Any]) -> str:
    """Render the dynamic Stage 2 Part 1 audit summary as academic-English Markdown."""
    meta = report.get("metadata", {})
    cp1 = report.get("checkpoint1", {})
    lines = [
        "# AssayLoop Stage 2 Part 1 Audit Summary", "",
        "## Executive Summary", "",
        f"- Phase: `{meta.get('phase', 'unknown')}`",
        f"- AssayLoop version: `{meta.get('assayloop_version', 'unknown')}`",
        f"- Reference GPU: `{meta.get('reference_gpu', 'unknown')}`",
        f"- Timestamp (UTC): `{meta.get('utc_timestamp', 'unknown')}`",
        f"- Label-free pool guarantee: `{meta.get('label_free_whitelist_enforced', True)}`",
    ]
    if cp1:
        lines.append(f"- Checkpoint 1 verdict: **`{cp1.get('status', 'HOLD')}`**")
    lines.append("")
    lines.extend(_render_stereo_section(report.get("stereo_summary", {})))
    lines.extend(_render_receptor_section(report.get("receptors", {})))
    lines.extend(
        _render_leakage_section(report.get("leakage", {}), report.get("cpu_pruning_manifest", {}))
    )
    lines.extend(_render_sanitization_section(report.get("sanitization", {})))
    lines.extend(_render_budget_and_cp1(report.get("budget", {}), cp1))
    return "\n".join(lines).rstrip() + "\n"


def write_stage2_audit_reports(
    report: Mapping[str, Any],
    output_dir: Path | str,
    *,
    prefix: str = "stage2_audit",
) -> dict[str, Path]:
    """Persist structured JSON and rendered Markdown audit reports into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}_report.json"
    md_path = out_dir / f"{prefix}_summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_stage2_audit_markdown(report), encoding="utf-8")
    return {"json_path": json_path, "md_path": md_path}
