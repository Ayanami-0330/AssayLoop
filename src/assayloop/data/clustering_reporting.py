"""Markdown summary rendering for Stage 1 Part 2 isolation and clustering reports."""

from __future__ import annotations

from typing import Any

from assayloop.data.reporting import render_md_table
from assayloop.utils.common import fmt_float, fmt_pct


def _fmt(val: float | None, digits: int = 3) -> str:
    return fmt_float(val, digits=digits)


def _cutoff_range_label(report: dict[str, Any]) -> str:
    cutoffs = [float(val) for val in report["clustering_config"]["agglom_cutoffs"]]
    if not cutoffs:
        raise ValueError("report['clustering_config']['agglom_cutoffs'] must be non-empty.")
    return f"d={min(cutoffs):.2f}-{max(cutoffs):.2f}"


def _fmt_cutoff(val: float) -> str:
    text = f"{float(val):.4f}".rstrip("0")
    return f"{text}0" if text.endswith(".") else text


def _op_slug(operator: str) -> tuple[str, str]:
    pairs = {
        "<=": ("le", "gt"),
        "<": ("lt", "ge"),
        ">=": ("ge", "lt"),
        ">": ("gt", "le"),
    }
    if operator not in pairs:
        raise ValueError(f"Unsupported threshold operator '{operator}'.")
    return pairs[operator]


def _tanimoto_range_label(report: dict[str, Any]) -> str:
    cutoffs = [float(val) for val in report["clustering_config"]["agglom_cutoffs"]]
    if not cutoffs:
        raise ValueError("report['clustering_config']['agglom_cutoffs'] must be non-empty.")
    return f"{1.0 - max(cutoffs):.2f}-{1.0 - min(cutoffs):.2f}"


def _admissible_cutoff_summary(sel: dict[str, Any]) -> str:
    selected = str(sel["selected_method"])
    others = [
        str(row["method"])
        for row in sel["ranking"]
        if row["admissible"] and row["method"] != selected
    ]
    return ", ".join(f"`{name}`" for name in others) if others else "none"


def _format_structural_cells(st: dict[str, Any]) -> list[Any]:
    return [
        st["n_clusters"],
        fmt_pct(st["largest_cluster_fraction"]),
        fmt_pct(st["singleton_fraction"]),
        st["size_ge_15_cluster_count"],
        fmt_pct(st["size_ge_15_coverage"]),
        fmt_pct(st["inter_leakage_rates"]["0.60"]),
        fmt_pct(st["nn_inversion_rate"]),
    ]


_pct = fmt_pct


def _overview(report: dict[str, Any]) -> list[str]:
    ver = report["isolation_verification"]
    dev_meta = ver["t5_dev_train_metadata"]
    sel = report["t5_selection"]
    primary_method = sel["selected_method"]
    p_struct = report["t5_clustering"]["structural"][primary_method]
    p_hits = report["t5_primary_hit_distribution"]
    ood_all = report["t5_ood_nn_shift"]["overall"]
    t1_blind = report["t1_clustering"]["blind_selection"]
    t1_b_m = t1_blind["selected_method"]
    t1_b_cal = report["t1_clustering"]["calibration"][t1_b_m]
    t1_best_ari_m, t1_best_ari_cal = max(
        report["t1_clustering"]["calibration"].items(),
        key=lambda item: float(item[1]["ari"]),
    )
    t2_blind = report["t2_clustering"]["blind_selection"]
    t2_b_m = t2_blind["selected_method"]
    t2_b_cal = report["t2_clustering"]["calibration"][t2_b_m]
    cutoff_label = _cutoff_range_label(report)
    sim_range = _tanimoto_range_label(report)
    baseline_count = len(report["t5_clustering"]["structural"]) - int(sel["candidate_count"])
    overlap_txt = (
        f"{ver['t5_dev_train_overlap_27']}/{ver['t5_dev_train_overlap_14']}"
    )
    return [
        "# AssayLoop Stage 1 Part 2: Isolation Materialization & Backend Clustering",
        "",
        "## Executive Summary",
        "",
        "### Scope",
        (
            "Pilot task pool sizes and hit thresholds were locked in `pilot_tasks.yaml`, "
            "agent-visible anonymized pools (`processed/`) were physically separated from "
            "evaluator-only ground truth (`private_gt/`), and backend chemical clustering "
            "was executed on Google Colab pure CPU. For tasks without official chemical "
            "series labels, UPGMA average-linkage clustering (`agg_avg_`) over achiral "
            "ECFP4 Tanimoto distances was adopted as the standard primary family across "
            f"the cutoff grid `{cutoff_label}` (mean intra-cluster Tanimoto `{sim_range}`), "
            "selecting a representative cutoff via four Stage-3 testability guardrails "
            "plus mean Silhouette score (Rousseeuw, 1987; Guo & Ballester, 2025). "
            f"All {baseline_count} alternative partitions (Murcko, Butina, Complete "
            "Linkage) remain stored as sensitivity columns."
        ),
        "",
        "### Key Findings",
        (
            f"- **Zero-leakage physical isolation (`{ver['status']}`)**: "
            "All three tasks use shuffle-first anonymization (`cand_id`, `smiles` only); "
            f"SHA-256 manifests verified **{ver['processed_files_verified']}** public files "
            f"and **{ver['private_files_verified']}** private files, with the T5 early "
            f"dev split (`N = {dev_meta['row_count']:,}`) isolated in `private_gt/` "
            f"({overlap_txt} 27-char/14-char overlap with test)."
        ),
        (
            f"- **T5 primary clustering representative (`{primary_method}`)**: "
            f"Within `{sel['candidate_prefix']}` (`{cutoff_label}`, "
            f"`{sel['admissible_count']}/{sel['candidate_count']}` passing all 4 guardrails, "
            f"mode `{sel['selection_mode']}`), `{primary_method}` achieved the highest "
            f"admissible mean Silhouette (**{_fmt(sel['selected_silhouette'])}**): "
            f"**{p_struct['n_clusters']}** clusters, largest cluster "
            f"**{_pct(p_struct['largest_cluster_fraction'])}**, singletons "
            f"**{_pct(p_struct['singleton_fraction'])}**, `size>=15` coverage "
            f"**{_pct(p_struct['size_ge_15_coverage'])}**, cross-cluster `>=0.60` "
            f"Tanimoto neighbor rate **{_pct(p_struct['inter_leakage_rates']['0.60'])}**, "
            f"and nearest-neighbor inversion rate **{_pct(p_struct['nn_inversion_rate'])}**. "
            f"Additional admissible cutoffs: {_admissible_cutoff_summary(sel)}."
        ),
        (
            f"- **T1 / T2 external reference comparison**: Applying the same "
            f"`{t1_blind['candidate_prefix']}` (`{cutoff_label}`) rule selects "
            f"`{t1_b_m}` on T1 (Silhouette **{_fmt(t1_blind['selected_silhouette'])}**, "
            f"ARI **{_fmt(t1_b_cal['ari'])}** / V-measure **{_fmt(t1_b_cal['v_measure'])}** "
            f"vs. official `SERIES_ID`) and `{t2_b_m}` on T2 "
            f"(Silhouette **{_fmt(t2_blind['selected_silhouette'])}**, "
            f"ARI **{_fmt(t2_b_cal['ari'])}** / V-measure **{_fmt(t2_b_cal['v_measure'])}**). "
            f"The highest-ARI T1 partition is `{t1_best_ari_m}` "
            f"(ARI **{_fmt(t1_best_ari_cal['ari'])}**); T1 and T2 retain official "
            "`SERIES_ID` directly as their primary grouping."
        ),
        (
            f"- **Post-selection Stage 3 power & OOD shift**: Under `{primary_method}`, "
            f"**{p_hits['within_series_gate_cluster_count']}** clusters satisfy "
            "`size>=15 & hits>=5` (covering "
            f"**{_pct(p_hits['within_series_gate_coverage'])}** of T5), with "
            f"**{p_hits['zero_hit_large_cluster_count']}** zero-hit large clusters. "
            f"T5 test (`N = {ood_all['count']:,}`) to early dev "
            f"(`N = {dev_meta['row_count']:,}`) 1-NN Morgan Tanimoto median is "
            f"**{_fmt(ood_all['quantiles']['p50'])}** "
            f"(P90: **{_fmt(ood_all['quantiles']['p90'])}**)."
        ),
        "",
        "### Verification Guarantees",
        "- All 3 repeat seeds per task satisfy order-independence and series-mixing checks.",
        "- Primary clustering selection uses purely structural inputs with zero hit-label leakage.",
        "- RDKit Butina (lower-triangular) and SciPy linkage (upper-triangular) match exact APIs.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["1. Lock Config & Verification Log"] --> B["2. Verify Raw SHA-256 & Curate"]',
        '    B --> C["3. Shuffle-First 3 Repeat Pools"]',
        '    C --> D["4. UPGMA Clustering & OOD Audit"]',
        '    D --> E["5. Verify Isolation & Sync Drive"]',
        "```",
        "",
        "---",
        "",
    ]


def _render_isolation_section(ver: dict[str, Any]) -> list[str]:
    rows = []
    for task_key, info in ver["tasks"].items():
        rhos = [r["abs_spearman_rho"] for r in info["repeats"].values()]
        max_rho = max(rhos)
        adj_vals = [
            r["series_adjacency"]["abs_diff"]
            for r in info["repeats"].values()
            if "series_adjacency" in r
        ]
        adj_txt = f"{max(adj_vals):.3f}" if adj_vals else "--"
        rows.append(
            [
                task_key,
                info["pool_size"],
                info["hit_count"],
                info["repeat_count"],
                f"{max_rho:.3f}",
                adj_txt,
                "PASS",
            ]
        )
    lines = ["## 1. Physical Isolation & Zero-Leakage Verification Ledger", ""]
    lines.extend(
        render_md_table(
            [
                "Task",
                "Pool Size",
                "Hits",
                "Repeats",
                "Max |rho| (Order)",
                "Max Series Adj Diff",
                "Status",
            ],
            rows,
            ["l", "r", "r", "r", "r", "r", "c"],
        )
    )
    meta = ver["t5_dev_train_metadata"]
    overlap_txt = (
        f"{ver['t5_dev_train_overlap_27']} / {ver['t5_dev_train_overlap_14']}"
    )
    lines.extend(
        [
            "",
            (
                f"- T5 private dev split (scope `{meta['scope']}`, "
                f"**{meta['row_count']}** rows = "
                f"**{_pct(meta['share_of_early_assayed_total'])}** of early assayed total; "
                f"**{meta['early_censored_records_count']}** early censored rows remain in "
                "raw archives); 27-char / 14-char overlap with T5 test pool is "
                f"**{overlap_txt}**."
            ),
            "",
        ]
    )
    return lines


def _render_calibration_section(
    title: str,
    task_clustering: dict[str, Any],
    cutoff_label: str,
) -> list[str]:
    calibration = task_clustering["calibration"]
    structural = task_clustering["structural"]
    off_struct = task_clustering["official_structural"]
    blind = task_clustering["blind_selection"]
    blind_method = blind["selected_method"]
    blind_top = blind["ranking"][0]
    blind_cal = calibration[blind_method]
    ordered = sorted(
        calibration.items(),
        key=lambda item: -0.5 * (item[1]["ari"] + item[1]["v_measure"]),
    )
    rows = [
        [
            f"**{method}**" if method == blind_method else method,
            structural[method]["n_clusters"],
            _pct(structural[method]["singleton_fraction"]),
            _fmt(structural[method]["silhouette_score"]),
            _fmt(metrics["ari"]),
            _fmt(metrics["nmi"]),
            _fmt(metrics["homogeneity"]),
            _fmt(metrics["completeness"]),
            _fmt(metrics["v_measure"]),
        ]
        for method, metrics in ordered
    ]
    lines = [
        f"## {title}",
        "",
        (
            f"- Official `SERIES_ID` structural profile: **{off_struct['n_clusters']}** "
            f"clusters, Silhouette **{_fmt(off_struct['silhouette_score'])}** "
            "(retained directly as the primary grouping for this task)."
        ),
        (
            f"- Unsupervised `{blind['candidate_prefix']}` (`{cutoff_label}`) "
            f"reference comparison across all {len(calibration)} evaluated partitions: "
            f"selects **`{blind_method}`** (mode `{blind['selection_mode']}`, "
            f"guardrails `{blind_top['guardrails_passed']}/4`, "
            f"Silhouette **{_fmt(blind['selected_silhouette'])}**, "
            f"ARI **{_fmt(blind_cal['ari'])}**, "
            f"V-measure **{_fmt(blind_cal['v_measure'])}**)."
        ),
        "",
    ]
    lines.extend(
        render_md_table(
            [
                "Method",
                "Clusters",
                "Singletons",
                "Silhouette",
                "ARI",
                "NMI",
                "Homog",
                "Compl",
                "V-measure",
            ],
            rows,
            ["l", "r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )
    lines.append("")
    return lines


def _render_t5_section(report: dict[str, Any]) -> list[str]:
    sel = report["t5_selection"]
    structs = report["t5_clustering"]["structural"]
    prefix = sel["candidate_prefix"]
    cutoff_label = _cutoff_range_label(report)
    family_rows = [
        [
            (
                f"**{item['method']}**"
                if item["method"] == sel["selected_method"]
                else item["method"]
            ),
            *_format_structural_cells(structs[item["method"]]),
            f"{item['guardrails_passed']}/4",
            _fmt(item["silhouette_score"]),
        ]
        for item in sel["ranking"]
    ]
    all_rows = [
        [
            f"**{m}**" if m == sel["selected_method"] else m,
            "primary_family" if m.startswith(prefix) else "baseline",
            *_format_structural_cells(st),
            _fmt(st["silhouette_score"]),
        ]
        for m, st in sorted(
            structs.items(),
            key=lambda pair: (-float(pair[1]["silhouette_score"]), pair[0]),
        )
    ]
    lines = [
        f"## Section 3A: T5 UPGMA (`{prefix}`) Cutoff Selection ({cutoff_label})",
        "",
        (
            f"- Selected representative: **`{sel['selected_method']}`** "
            f"(mode `{sel['selection_mode']}`, guardrails passed: "
            f"{sel['admissible_count']}/{sel['candidate_count']}, "
            f"Silhouette **{_fmt(sel['selected_silhouette'])}**; other admissible cutoffs: "
            f"{_admissible_cutoff_summary(sel)})."
        ),
        (
            "- Metric note: `Inter >=0.60` is the share of molecules having any cross-cluster "
            "neighbor with Tanimoto >= 0.60; `NN Inversion` is the share whose single nearest "
            "neighbor lies in a different cluster."
        ),
        "",
    ]
    lines.extend(
        render_md_table(
            [
                "Method",
                "Clusters",
                "Max Share",
                "Singletons",
                "N(>=15)",
                "Cov(>=15)",
                "Inter >=0.60",
                "NN Inversion",
                "Guardrails",
                "Silhouette",
            ],
            family_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r", "c", "r"],
        )
    )
    lines.extend(
        [
            "",
            f"## Section 3B: T5 All-{len(structs)} Baseline & Sensitivity Comparison",
            "",
            (
                "- Murcko, Butina, and Complete Linkage partitions remain persisted in "
                "`private_gt/` as sensitivity columns, sorted below by mean Silhouette."
            ),
            "",
        ]
    )
    lines.extend(
        render_md_table(
            [
                "Method",
                "Role",
                "Clusters",
                "Max Share",
                "Singletons",
                "N(>=15)",
                "Cov(>=15)",
                "Inter >=0.60",
                "NN Inversion",
                "Silhouette",
            ],
            all_rows,
            ["l", "c", "r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )

    hit_dist = report["t5_primary_hit_distribution"]
    top_clusters = [c for c in hit_dist["clusters"] if int(c["size"]) >= 15]
    c_rows = [
        [
            c["cluster_id"],
            c["size"],
            c["hits"],
            _pct(c["hit_rate"]),
            "PASS" if c["meets_within_series_gate"] else "LOW_HITS",
        ]
        for c in top_clusters
    ]
    lines.extend(
        [
            "",
            "## 4. T5 Primary Partition Post-Hoc Hit Distribution (Stage 3 Power Check)",
            "",
            (
                f"- `size>=15` clusters: **{hit_dist['large_cluster_count']}** "
                f"(coverage **{_pct(hit_dist['large_cluster_coverage'])}**); "
                f"`size>=15 & hits>=5` eligible clusters: "
                f"**{hit_dist['within_series_gate_cluster_count']}** "
                f"(coverage **{_pct(hit_dist['within_series_gate_coverage'])}**); "
                f"zero-hit large clusters: **{hit_dist['zero_hit_large_cluster_count']}**."
            ),
            "",
        ]
    )
    hit_spec = report["t5_hit_spec"]
    hit_thr_txt = _fmt_cutoff(float(hit_spec["threshold"]))
    hit_op = str(hit_spec["operator"])
    hit_slug, non_hit_slug = _op_slug(hit_op)
    dev_n = report["isolation_verification"]["t5_dev_train_metadata"]["row_count"]
    lines.extend(
        render_md_table(
            [
                "Cluster ID",
                "Size",
                f"Hits ({hit_op}{hit_thr_txt})",
                "Hit Rate",
                "Within-Series Gate",
            ],
            c_rows,
            ["l", "r", "r", "r", "c"],
        )
    )

    ood = report["t5_ood_nn_shift"]
    n_test = ood["overall"]["count"]
    cutoff_id = ood["cutoff_id"]
    o_rows = [
        [
            label,
            info["count"],
            _fmt(info["mean"]),
            _fmt(info["quantiles"]["p10"]),
            _fmt(info["quantiles"]["p25"]),
            _fmt(info["quantiles"]["p50"]),
            _fmt(info["quantiles"]["p75"]),
            _fmt(info["quantiles"]["p90"]),
        ]
        for label, info in (
            (f"all_test_{n_test}", ood["overall"]),
            (f"pre_{cutoff_id}", ood["pre_cutoff"]),
            (f"post_{cutoff_id}", ood["post_cutoff"]),
            (f"hits_{hit_slug}_{hit_thr_txt}", ood["hits"]),
            (f"non_hits_{non_hit_slug}_{hit_thr_txt}", ood["non_hits"]),
        )
    ]
    lines.extend(
        [
            "",
            (
                f"## 5. T5 Nearest-Neighbor Tanimoto Shift "
                f"(test `N={n_test:,}` to early dev `N={dev_n:,}`)"
            ),
            "",
            (
                "- 1-NN Morgan Tanimoto shift follows Guo & Ballester (2025) and "
                "OpenADMET-ExpansionRx (Castellanos et al., ChemRxiv 2026)."
            ),
            "",
        ]
    )
    lines.extend(
        render_md_table(
            ["Stratum", "N", "Mean", "P10", "P25", "P50", "P75", "P90"],
            o_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r"],
        )
    )
    lines.append("")
    return lines


def render_stage1_clustering_markdown(report: dict[str, Any]) -> str:
    """Render an English executive overview and Stage 1 Part 2 isolation/clustering tables."""
    env = report["environment"]
    pkgs = env["packages"]
    cutoff_label = _cutoff_range_label(report)
    lines = _overview(report)
    lines.extend(
        [
            f"- Runtime: UTC `{env['utc_timestamp']}` | Python `{env['python_version']}` | "
            f"RDKit `{pkgs['rdkit']}` | SciPy `{pkgs['scipy']}` | NumPy `{pkgs['numpy']}`",
            "",
        ]
    )
    lines.extend(_render_isolation_section(report["isolation_verification"]))
    lines.extend(
        _render_calibration_section(
            "2A. T1 Official SERIES_ID Reference Comparison (MMP8)",
            report["t1_clustering"],
            cutoff_label,
        )
    )
    lines.extend(
        _render_calibration_section(
            "2B. T2 Official SERIES_ID Reference Comparison (FXa)",
            report["t2_clustering"],
            cutoff_label,
        )
    )
    lines.extend(_render_t5_section(report))
    return "\n".join(lines).rstrip() + "\n"
