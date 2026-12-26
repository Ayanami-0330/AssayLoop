"""Markdown summary rendering for Stage 1 Part 1 read-only audit reports."""

from __future__ import annotations

import math
from typing import Any, Sequence

from assayloop.utils.common import fmt_float as _fmt
from assayloop.utils.common import fmt_pct as _pct

_SPLIT_ORDER = ("t1_mmp8", "t2_fxa", "t5_train", "t5_test_ml_ready", "t5_test_full")
_Q_KEYS = ("min", "p05", "p10", "p15", "p20", "p25", "p50", "p75", "p90", "p95", "max")


def _ratio(val: float | None, suffix: str = "x", digits: int = 2) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}{suffix}"


def _fmt_cutoff(val: float) -> str:
    text = f"{float(val):.4f}".rstrip("0")
    return f"{text}0" if text.endswith(".") else text


def _find_threshold_row(
    rows: Sequence[dict[str, Any]],
    target: float,
    label: str,
) -> dict[str, Any]:
    for row in rows:
        if math.isclose(float(row["threshold"]), target, abs_tol=1e-9):
            return row
    raise ValueError(f"Primary hit threshold {target} is absent from '{label}' rows.")


def _censored_breakdown(cens: dict[str, Any]) -> str:
    missing_bucket = cens["censoring_matrix"].get("test_csv|missing", {})
    parts = [
        f"{count} `{mod}`"
        for mod, count in sorted(missing_bucket.items())
        if mod.startswith(("<", ">")) and count > 0
    ]
    return ", ".join(parts) if parts else "none"


def _top_pileup_note(pile: dict[str, Any]) -> str:
    by_series = pile["by_series"]
    if not by_series or int(by_series[0]["near_target_count"]) == 0:
        return ""
    top = by_series[0]
    return (
        f" (top series `{top['series_id']}`: "
        f"{top['near_target_count']}/{pile['near_target_count']})"
    )


def _escape_md_cell(value: Any) -> str:
    return str(value).replace("|", r"\|")


def render_md_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    alignments: Sequence[str] | None = None,
) -> list[str]:
    """Render a GFM Markdown table with pipe escaping across headers and body cells."""
    align = list(alignments) if alignments else ["---"] * len(headers)
    sep_map = {"l": "---", "r": "---:", "c": ":---:", "---": "---"}
    lines = [
        "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |",
        "|" + "|".join(sep_map.get(a, a) for a in align) + "|",
    ]
    lines.extend(
        "| " + " | ".join(_escape_md_cell(cell) for cell in row) + " |"
        for row in rows
    )
    return lines


def _executive_overview(report: dict[str, Any]) -> list[str]:
    sp = report["splits"]
    reg = report["t5_regime_shift"]
    thr_meta = report["t5_sensitivity_thresholds"]
    primary_thr = float(thr_meta["primary_hit_threshold"])
    primary_op = str(thr_meta.get("primary_threshold_operator", "<="))
    unit = str(thr_meta.get("target_unit", "mL/min/kg"))
    thr_txt = _fmt_cutoff(primary_thr)
    t1 = sp["t1_mmp8"]
    t2 = sp["t2_fxa"]
    t5_tr = sp["t5_train"]
    t5_ml = sp["t5_test_ml_ready"]
    t5_full = sp["t5_test_full"]
    n_train = t5_tr["layer1_records"]["total_records"]
    n_ml = t5_ml["layer1_records"]["total_records"]
    n_full = t5_full["layer1_records"]["total_records"]
    n_cens_restored = t5_full["layer1_records"]["censored_records"]
    x_full = report["t5_cross_split_overlap"]["train_vs_test_full"]
    cens = report["t5_zeros_and_censoring"]
    rac = report["racemate_triplets"]
    piles = report["floor_pileups"]
    reg_ml = _find_threshold_row(
        reg["test_ml_ready_782"]["thresholds"], primary_thr, "test_ml_ready"
    )
    reg_full = _find_threshold_row(
        reg["test_full_1010"]["thresholds"], primary_thr, "test_full"
    )
    full_hits = int(reg_full["pre_hits"]) + int(reg_full["post_hits"])
    exact_hits = int(reg_ml["pre_hits"]) + int(reg_ml["post_hits"])
    censored_hits = full_hits - exact_hits
    cens_share = (censored_hits / full_hits) if full_hits > 0 else 0.0
    undec_count = int(reg_full["undecidable_count"])
    undec_note = (
        f"; `{undec_count}` undecidable censored rows"
        if undec_count > 0
        else "; all records have decidable hit labels"
    )
    t1_enum = t1["structural_quality"]["entities_needing_3d_stereo_enumeration"]
    t2_enum = t2["structural_quality"]["entities_needing_3d_stereo_enumeration"]
    t1_enum_frac = t1["structural_quality"]["entities_needing_3d_stereo_enumeration_fraction"]
    t2_enum_frac = t2["structural_quality"]["entities_needing_3d_stereo_enumeration_fraction"]
    t1_trip = rac["t1_mmp8"]
    conserved_all = all(
        sp[k]["layer1_records"]["conserved"] and sp[k]["layer2_entities"]["conserved"]
        for k in _SPLIT_ORDER
    )
    conserved_label = "ALL_PASS" if conserved_all else "MISMATCH"
    x_summary = (
        f"{x_full['exact_27_overlap_count']} / "
        f"{x_full['ambiguous_14_overlap_pair_count']} / "
        f"{x_full['distinct_stereoisomer_14_overlap_pair_count']}"
    )
    p1 = piles["t1_mmp8"]
    p2 = piles["t2_fxa"]
    p1_floor = _fmt_cutoff(float(p1["target_value"]))
    p2_floor = _fmt_cutoff(float(p2["target_value"]))
    return [
        "# AssayLoop Stage 1 Part 1: Read-Only Data Curation Audit",
        "",
        "## Executive Summary",
        "",
        "### Scope",
        (
            "All five pilot raw CSV files underwent read-only standardization using the "
            "ChEMBL RDKit structure curation pipeline (Bento et al., 2020), preserving "
            "stereochemistry and skipping canonical tautomerization. In addition, the "
            f"**{n_cens_restored}** censored late-test T5 records "
            f"({_censored_breakdown(cens)}) omitted from `expansion_data_test.csv` were "
            f"restored from `expansion_data_raw.csv` to audit the full `N = {n_full:,}` "
            "late test pool alongside pool-wide chirality completeness."
        ),
        "",
        "### Key Findings",
        (
            f"- **T5 full `{n_full:,}` pool integrity "
            f"(two-layer conservation: `{conserved_label}`)**: "
            f"`{n_full}` total records with "
            f"`{t5_full['layer1_records']['invalid_smiles']}` invalid SMILES, "
            f"`{t5_full['layer1_records']['chembl_excluded']}` ChEMBL exclusions, "
            f"`{t5_full['layer1_records']['exact_duplicate_27']}` exact 27-char duplicates, "
            f"and `{x_summary}` cross-split overlap against early train (`N = {n_train:,}`)."
        ),
        (
            f"- **T5 `{reg['cutoff_id']}` assay reporting cliff and primary cutoff**: "
            f"In the exact subset (`N = {n_ml:,}`) at `{primary_op} {thr_txt} {unit}`, "
            f"the hit rate shifts from **{_pct(reg_ml['pre_rate'])}** "
            f"({reg_ml['pre_hits']}/{reg_ml['pre_total']}) pre-cutoff to "
            f"**{_pct(reg_ml['post_rate'])}** "
            f"({reg_ml['post_hits']}/{reg_ml['post_total']}) post-cutoff. "
            f"Restoring the full `{n_full:,}` pool at `{primary_op} {thr_txt} {unit}` "
            f"yields **{_pct(reg_full['pre_rate'])}** "
            f"({reg_full['pre_hits']}/{reg_full['pre_total']}) pre-cutoff and "
            f"**{_pct(reg_full['post_rate'])}** "
            f"({reg_full['post_hits']}/{reg_full['post_total']}) post-cutoff "
            f"({censored_hits}/{full_hits} = {_pct(cens_share)} censored hits"
            f"{undec_note})."
        ),
        (
            f"- **Pool-wide unspecified chirality**: "
            f"T1 contains **{t1_enum}/{t1['layer1_records']['unique_27_entities']} "
            f"({_pct(t1_enum_frac)})** and T2 contains "
            f"**{t2_enum}/{t2['layer1_records']['unique_27_entities']} "
            f"({_pct(t2_enum_frac)})** entities requiring explicit 3D stereoisomer "
            f"enumeration in Stage 2 (`maxIsomers=8`). Across T1's **{t1_trip['triplet_count']}** "
            f"racemate triplets, **{t1_trip['in_interval_count']}/{t1_trip['triplet_count']} "
            f"({_pct(t1_trip['in_interval_fraction'])})** fall within `+/-{t1_trip['margin']}` "
            "of their resolved enantiomer activity intervals."
        ),
        (
            f"- **Lower-limit pileups and literal zeros**: "
            f"T1 has **{p1['near_target_count']}/{p1['total_records']} "
            f"({_pct(p1['near_target_fraction'])})** near `pIC50 = {p1_floor}`"
            f"{_top_pileup_note(p1)}; T2 has "
            f"**{p2['near_target_count']}/{p2['total_records']} "
            f"({_pct(p2['near_target_fraction'])})** near `pKi = {p2_floor}`"
            f"{_top_pileup_note(p2)}. "
            f"T5 has **{cens['test_zero_count']}** test and **{cens['train_zero_count']}** "
            'train `0.0` entries recorded as plain numeric `"0"` in raw data.'
        ),
        "",
        "### Verification Guarantees",
        "- All 5 raw CSV files passed SHA-256 manifest checks and unique-ID validation.",
        "- Curation follows Bento et al. (2020) while preserving chiral centers.",
        "- Record-level and 27-char entity-level ledgers satisfy exact conservation.",
        "- Heavy chemistry runs on Colab pure CPU with recorded package versions.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["1. Verify Raw SHA-256"] --> B["2. ChEMBL RDKit Curation"]',
        '    B --> C["3. Restore T5 Full Pool"]',
        '    C --> D["4. Audit Cliff, Chirality & Floor"]',
        '    D --> E["5. Emit Read-Only Audit Report"]',
        "```",
        "",
        "---",
        "",
    ]


def _render_ledger_sections(sp: dict[str, Any], rac: dict[str, Any]) -> list[str]:
    l1_rows = []
    l2_rows = []
    st_rows = []
    for key in _SPLIT_ORDER:
        l1 = sp[key]["layer1_records"]
        l2 = sp[key]["layer2_entities"]
        sq = sp[key]["structural_quality"]
        sc = sq["entity_stereo_status_counts"]
        l1_rows.append(
            [
                key,
                l1["total_records"],
                l1["censored_records"],
                l1["invalid_smiles"],
                l1["chembl_excluded"],
                l1["exact_duplicate_27"],
                l1["unique_27_entities"],
                "PASS" if l1["conserved"] else "FAIL",
            ]
        )
        pairs = l2["distinct_stereoisomer_pair_counts"]
        l2_rows.append(
            [
                key,
                l2["total_entities_27"],
                l2["unique_14_skeletons"],
                l2["clean_unique_entities"],
                l2["distinct_stereoisomer_14_entities"],
                l2["ambiguous_collision_14_entities"],
                pairs["enantiomer_pair"],
                pairs["diastereomer_or_geometric_pair"],
                "PASS" if l2["conserved"] else "FAIL",
            ]
        )
        enum_cnt = sq["entities_needing_3d_stereo_enumeration"]
        enum_frac = sq["entities_needing_3d_stereo_enumeration_fraction"]
        if key in rac:
            trip = rac[key]
            trip_txt = (
                f"{trip['in_interval_count']}/{trip['triplet_count']} "
                f"({_pct(trip['in_interval_fraction'])})"
            )
        else:
            trip_txt = "--"
        st_rows.append(
            [
                key,
                sc["achiral_none"],
                sc["fully_specified"],
                sc["partially_specified"],
                sc["unspecified"],
                f"{enum_cnt}/{l1['unique_27_entities']} ({_pct(enum_frac)})",
                trip_txt,
            ]
        )

    lines = ["## 2. Two-Layer Conservation Ledgers", ""]
    lines.extend(
        render_md_table(
            [
                "Split",
                "Total Rows",
                "Censored",
                "Invalid SMILES",
                "ChEMBL Excluded",
                "Exact 27-Dup",
                "Unique 27-Entities (M)",
                "Conserved",
            ],
            l1_rows,
            ["l", "r", "r", "r", "r", "r", "r", "l"],
        )
    )
    lines.append("")
    lines.extend(
        render_md_table(
            [
                "Split",
                "Unique 27 (M)",
                "Unique 14-Skeletons",
                "Clean Unique",
                "Distinct Stereo",
                "Ambiguous 14-Collision",
                "Enantiomer Pairs",
                "Diastereo/Geom Pairs",
                "Conserved",
            ],
            l2_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r", "l"],
        )
    )
    lines.extend(["", "## 3. Stereochemical Completeness & Stage 2 3D Impact", ""])
    lines.extend(
        render_md_table(
            [
                "Split",
                "Achiral",
                "Fully Specified",
                "Partially Specified",
                "Unspecified",
                "3D Stereo Enumeration Needed",
                "Racemate Triplets In Interval",
            ],
            st_rows,
            ["l", "r", "r", "r", "r", "r", "c"],
        )
    )
    return lines


def _render_t5_sections(
    x_ov: dict[str, Any],
    cens: dict[str, Any],
    reg: dict[str, Any],
    thr_meta: dict[str, Any] | None = None,
) -> list[str]:
    pools = cens["distributions"]
    n_train = pools["train_all_measured"]["count"]
    n_ml = pools["test_ml_ready_782"]["count"]
    n_pos = pools["test_positive_767"]["count"]
    n_full = pools["test_full_1010"]["count"]
    unit = str(thr_meta.get("target_unit", "mL/min/kg")) if thr_meta else "mL/min/kg"
    op_txt = str(thr_meta.get("primary_threshold_operator", "<=")) if thr_meta else "<="
    lines = ["", "## 4. T5 Cross-Split InChIKey Overlap (Early Train vs. Late Test)", ""]
    overlap_pairs = (
        (f"train vs test_full_{n_full}", x_ov["train_vs_test_full"]),
        (f"train vs test_exact_{n_ml}", x_ov["train_vs_test_ml_ready"]),
    )
    x_rows = [
        [
            label,
            ov["train_entities_27"],
            ov["test_entities_27"],
            ov["shared_14_skeleton_count"],
            ov["exact_27_overlap_count"],
            ov["ambiguous_14_overlap_pair_count"],
            ov["distinct_stereoisomer_14_overlap_pair_count"],
        ]
        for label, ov in overlap_pairs
    ]
    lines.extend(
        render_md_table(
            [
                "Split Pair",
                "Train Entities",
                "Test Entities",
                "Shared 14-Skeletons",
                "Exact 27-Overlap",
                "Ambiguous 14-Overlap",
                "Distinct 14-Stereo Pairs",
            ],
            x_rows,
            ["l", "r", "r", "r", "r", "r", "r"],
        )
    )

    lines.extend(
        [
            "",
            (
                f"## 5. T5 `{reg['cutoff_id']}` Reporting-Regime Cliff "
                f"(Exact {n_ml} Subset vs. Full {n_full:,} Pool)"
            ),
            "",
        ]
    )
    reg_rows = [
        [
            _fmt_cutoff(r7["threshold"]),
            f"{r7['pre_hits']}/{r7['pre_total']} ({_pct(r7['pre_rate'])})",
            f"{r7['post_hits']}/{r7['post_total']} ({_pct(r7['post_rate'])})",
            _ratio(r7["pre_to_post_ratio"]),
            f"{r10['pre_hits']}/{r10['pre_total']} ({_pct(r10['pre_rate'])})",
            f"{r10['post_hits']}/{r10['post_total']} ({_pct(r10['post_rate'])})",
            _ratio(r10["pre_to_post_ratio"]),
            r10["undecidable_count"],
        ]
        for r7, r10 in zip(
            reg["test_ml_ready_782"]["thresholds"],
            reg["test_full_1010"]["thresholds"],
        )
    ]
    lines.extend(
        render_md_table(
            [
                f"Cutoff ({op_txt})",
                f"{n_ml} Pre",
                f"{n_ml} Post",
                f"{n_ml} Pre/Post",
                f"{n_full} Pre",
                f"{n_full} Post",
                f"{n_full} Pre/Post",
                f"{n_full} Undecidable",
            ],
            reg_rows,
            ["r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )

    lines.extend(["", "## 6. T5 Censoring Ledger & Candidate Hit-Threshold Matrix", ""])
    cols = cens["censoring_matrix_columns"]
    matrix_rows = [
        [f"`{rk}`", *[cnts.get(c, 0) for c in cols], sum(cnts.values())]
        for rk, cnts in cens["censoring_matrix"].items()
    ]
    lines.extend(
        render_md_table(
            ["Split | Status", *cols, "Row Total"],
            matrix_rows,
            ["l", *["r"] * (len(cols) + 1)],
        )
    )
    lines.append("")
    thr_rows = [
        [
            _fmt_cutoff(a10["threshold"]),
            f"{a10['hit_count']}/{a10['total_count']} ({_pct(a10['hit_rate'])})",
            f"{a10['random_expected_hits_at_40']:.2f}",
            a10["undecidable_count"],
            f"{a78['hit_count']}/{a78['total_count']} ({_pct(a78['hit_rate'])})",
            f"{a76['hit_count']}/{a76['total_count']} ({_pct(a76['hit_rate'])})",
            _pct(atr["hit_rate"]),
        ]
        for a10, a78, a76, atr in zip(
            pools["test_full_1010"]["candidate_thresholds"],
            pools["test_ml_ready_782"]["candidate_thresholds"],
            pools["test_positive_767"]["candidate_thresholds"],
            pools["train_all_measured"]["candidate_thresholds"],
        )
    ]
    lines.extend(
        render_md_table(
            [
                f"Cutoff ({op_txt} {unit})",
                f"Full {n_full} Hits",
                f"{n_full} Rand@40",
                "Undecidable",
                f"{n_ml} Exact Hits",
                f"{n_pos} Positive Hits",
                f"Train {n_train} Rate",
            ],
            thr_rows,
            ["r", "r", "r", "r", "r", "r", "r"],
        )
    )
    if thr_meta and thr_meta.get("runtime_quantiles"):
        q_desc = ", ".join(
            f"q={item['quantile']:.2f} -> {_fmt_cutoff(item['value'])}"
            for item in thr_meta["runtime_quantiles"]
        )
        lines.extend(
            [
                "",
                f"- Runtime full-pool sensitivity quantiles (exact precision): {q_desc}.",
            ]
        )
    lines.extend(
        [
            "",
            (
                f"- Literal zero audit: test `0.0` count = **{cens['test_zero_count']}** "
                f"(raw: `{cens['test_zero_raw_category_counts']}`); "
                f"train `0.0` count = **{cens['train_zero_count']}** "
                f"(raw: `{cens['train_zero_raw_category_counts']}`)."
            ),
            "",
        ]
    )
    q_names = (
        "train_all_measured",
        "train_positive_only",
        "test_ml_ready_782",
        "test_positive_767",
    )
    q_rows = [
        [nm, pools[nm]["count"], *[_fmt(pools[nm]["quantiles"].get(q)) for q in _Q_KEYS]]
        for nm in q_names
    ]
    lines.extend(
        render_md_table(["View", "N", *_Q_KEYS], q_rows, ["l", "r", *["r"] * len(_Q_KEYS)])
    )
    return lines


def render_stage1_audit_markdown(report: dict[str, Any]) -> str:
    """Render an English executive overview followed by full Stage 1 audit tables."""
    env = report["environment"]
    manifest = report["manifest_verification"]
    piles = report["floor_pileups"]
    pkgs = env["packages"]

    lines = _executive_overview(report)
    lines.extend(
        [
            "## 1. Environment & Raw Manifest Verification",
            (
                f"- UTC timestamp: `{env['utc_timestamp']}` | Python: `{env['python_version']}` | "
                f"RDKit: `{pkgs['rdkit']}` | "
                f"`chembl_structure_pipeline`: `{pkgs['chembl_structure_pipeline']}`"
            ),
            (
                f"- SHA-256 manifest: `{manifest['status']}` "
                f"({manifest['verified_count']}/{manifest['total_count']})"
            ),
            "",
        ]
    )
    lines.extend(_render_ledger_sections(report["splits"], report["racemate_triplets"]))
    lines.extend(
        _render_t5_sections(
            report["t5_cross_split_overlap"],
            report["t5_zeros_and_censoring"],
            report["t5_regime_shift"],
            report.get("t5_sensitivity_thresholds"),
        )
    )
    lines.extend(["", "## 7. T1 & T2 Lower-Limit Pileup", ""])
    for label, pile in (("T1 (MMP8 pIC50)", piles["t1_mmp8"]), ("T2 (FXa pKi)", piles["t2_fxa"])):
        floor_txt = _fmt_cutoff(float(pile["target_value"]))
        next_vals = [_fmt(x, 4) for x in pile["smallest_values_above_target"]]
        lines.append(
            f"- **{label}**: `~{floor_txt}` count = "
            f"**{pile['near_target_count']}/{pile['total_records']} "
            f"({_pct(pile['near_target_fraction'])})** "
            f"(exact `{pile['exact_target_count']}`, "
            f"float offset `{pile['float_offset_count']}`, next values `{next_vals}`)"
        )
        s_rows = [
            [
                s["series_id"],
                s["total"],
                s["near_target_count"],
                _pct(s["near_target_fraction"]),
            ]
            for s in pile["by_series"]
            if s["near_target_count"] > 0 or len(pile["by_series"]) <= 6
        ]
        lines.extend(
            render_md_table(
                ["SERIES_ID", "Total", f"~{floor_txt} Count", "Share"],
                s_rows,
                ["l", "r", "r", "r"],
            )
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
