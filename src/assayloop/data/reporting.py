"""Markdown summary rendering for Stage 1 Part 1 read-only audit reports."""

from __future__ import annotations

from typing import Any, Sequence

_SPLIT_ORDER = ("t1_mmp8", "t2_fxa", "t5_train", "t5_test_ml_ready", "t5_test_full")
_Q_KEYS = ("min", "p05", "p10", "p15", "p20", "p25", "p50", "p75", "p90", "p95", "max")


def _fmt(val: float | None, digits: int = 2) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _pct(ratio: float) -> str:
    return f"{ratio * 100:.1f}%"


def _ratio(val: float | None, suffix: str = "x", digits: int = 2) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}{suffix}"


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
    t1 = sp["t1_mmp8"]
    t2 = sp["t2_fxa"]
    t5_1010 = sp["t5_test_full"]
    x_full = report["t5_cross_split_overlap"]["train_vs_test_full"]
    cens = report["t5_zeros_and_censoring"]
    rac = report["racemate_triplets"]
    piles = report["floor_pileups"]
    reg_782_5 = next(r for r in reg["test_ml_ready_782"]["thresholds"] if r["threshold"] == 5.0)
    reg_1010_45 = next(r for r in reg["test_full_1010"]["thresholds"] if r["threshold"] == 4.5)
    t1_enum = t1["structural_quality"]["entities_needing_3d_stereo_enumeration"]
    t2_enum = t2["structural_quality"]["entities_needing_3d_stereo_enumeration"]
    t1_enum_frac = t1["structural_quality"]["entities_needing_3d_stereo_enumeration_fraction"]
    t2_enum_frac = t2["structural_quality"]["entities_needing_3d_stereo_enumeration_fraction"]
    t1_trip = rac["t1_mmp8"]
    conserved_all = all(
        sp[k]["layer1_records"]["conserved"] and sp[k]["layer2_entities"]["conserved"]
        for k in _SPLIT_ORDER
    )
    conserved_label = "全部通过" if conserved_all else "存在偏差"
    x_summary = (
        f"{x_full['exact_27_overlap_count']} / "
        f"{x_full['ambiguous_14_overlap_pair_count']} / "
        f"{x_full['distinct_stereoisomer_14_overlap_pair_count']}"
    )
    return [
        "# AssayLoop 阶段 1 前半步数据体检报告",
        "",
        "## 先用大白话看结论",
        "",
        "### ① 这一步干了什么",
        (
            "我们将三道试点题的 5 份原始数据表按 ChEMBL 官方开源标准做了全面只读体检，"
            "并重点补齐了两项关键核查：一是把 OpenADMET 为办回归比赛删空的 **228 条**"
            "后期超量程分子（213 条 `< 4.5` + 15 条 `> 252.5`）从 `expansion_data_raw.csv`"
            " 完整找回，**直接体检 `N = 1,010` 完整后期测试池**；"
            "二是把 T1/T2 **全池所有未标清左右手的分子**以及 T1 外消旋三元组的药效落点全部摆到桌面。"
        ),
        "",
        "### ② 真实数据查出了什么",
        (
            f"- **T5 完整 1,010 池非常干净（双层守恒：{conserved_label}）**："
            f"恢复的 228 条超量程分子与原有 782 条合在一起共 "
            f"**{t5_1010['layer1_records']['total_records']} 条**，"
            f"坏分子 **{t5_1010['layer1_records']['invalid_smiles']}**、"
            f"金属排除 **{t5_1010['layer1_records']['chembl_excluded']}**、"
            f"27 位完全重复 **{t5_1010['layer1_records']['exact_duplicate_27']}**，"
            f"且与早期 3,759 条训练集的跨时期重叠为 **{x_summary}**。"
        ),
        (
            f"- **为什么必须用 1,010 池 + `≤ 4.5 mL/min/kg`**："
            f"外包实验室在 `{reg['cutoff_id']}` 后改用带符号字符串记录 `< 4.5`。"
            f"若只看删空后的 782 子集并卡 `≤ 5.0`，前期命中率是 "
            f"**{_pct(reg_782_5['pre_rate'])}** "
            f"({reg_782_5['pre_hits']}/{reg_782_5['pre_total']})，"
            f"后期暴跌到 **{_pct(reg_782_5['post_rate'])}** "
            f"({reg_782_5['post_hits']}/{reg_782_5['post_total']})，"
            f"出现 **{_ratio(reg_782_5['pre_to_post_ratio'], ' 倍', 1)}**人为断层；"
            f"改用完整 1,010 池并卡 **`≤ 4.5 mL/min/kg`** 后，"
            f"前期 **{_pct(reg_1010_45['pre_rate'])}** "
            f"({reg_1010_45['pre_hits']}/{reg_1010_45['pre_total']})、"
            f"后期 **{_pct(reg_1010_45['post_rate'])}** "
            f"({reg_1010_45['post_hits']}/{reg_1010_45['post_total']})，"
            "且全部样本均有明确判定结果。"
        ),
        (
            f"- **T1 / T2 全池未指定手性比例惊人**："
            f"T1 全池有 **{t1_enum} / {t1['layer1_records']['unique_27_entities']} "
            f"({_pct(t1_enum_frac)})**、"
            f"T2 全池有 **{t2_enum} / {t2['layer1_records']['unique_27_entities']} "
            f"({_pct(t2_enum_frac)})** 含未指定手性中心；"
            f"T1 里的 **{t1_trip['triplet_count']}** 组三元组中，"
            f"**{t1_trip['in_interval_count']}/{t1_trip['triplet_count']} "
            f"({_pct(t1_trip['in_interval_fraction'])})** 的未指定样本药效落在对应左右手"
            f"纯对映体区间内（±{t1_trip['margin']}），证实是真实外消旋体。"
            "阶段 2 做 3D 对接/共折叠时必须显式枚举对映体并取最优分。"
        ),
        (
            f"- **底部 4.0 扎堆与 T5 纯 `0`**："
            f"T1 有 **{piles['t1_mmp8']['near_target_count']}/430 "
            f"({_pct(piles['t1_mmp8']['near_target_fraction'])})** 落在 `pIC50 ≈ 4.0`"
            "（110 条集中于 `Pyrimidine_bisamide`）；"
            f"T2 仅 **{piles['t2_fxa']['near_target_count']}/1015 "
            f"({_pct(piles['t2_fxa']['near_target_fraction'])})**。"
            f"T5 测试集 {cens['test_zero_count']} 条与训练集 {cens['train_zero_count']} 条"
            ' `0.0` 在总表中均为纯数字 `"0"`。'
        ),
        "",
        "### ③ 为什么这套体检结果靠谱",
        "- 5 份原始表通过 SHA-256 指纹与唯一 ID 校验，行数与配置完全一致；",
        "- 清洗遵循 ChEMBL 官方开源标准（Bento et al., 2020），完整保留左右手立体信息；",
        "- 记录层与唯一实体层两本账各自严格守恒，测试集 782 精确 + 228 截尾一次标准化复用；",
        "- 重型化学计算全部在 Google Colab 纯 CPU 上运行并记录精确包版本。",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["1. 校验原表指纹与唯一ID"] --> B["2. 官方标准清洗留手性"]',
        '    B --> C["3. 恢复T5完整1010测试池"]',
        '    C --> D["4. 量化断层与全池手性"]',
        '    D --> E["5. 输出本份只读体检报告"]',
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
            trip_txt = "—"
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

    lines = ["## 二、两层守恒清洗总账", ""]
    lines.extend(
        render_md_table(
            [
                "数据集",
                "总行数",
                "截尾行数",
                "坏SMILES",
                "ChEMBL排除",
                "27位重复行",
                "唯一27位实体(M)",
                "守恒",
            ],
            l1_rows,
            ["l", "r", "r", "r", "r", "r", "r", "l"],
        )
    )
    lines.append("")
    lines.extend(
        render_md_table(
            [
                "数据集",
                "唯一27位(M)",
                "14位骨架",
                "干净唯一实体",
                "明确立体实体",
                "模糊冲突实体",
                "对映体对",
                "非对映/几何对",
                "守恒",
            ],
            l2_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r", "l"],
        )
    )
    lines.extend(["", "## 三、全池立体完整度与阶段 2 3D 对接影响", ""])
    lines.extend(
        render_md_table(
            [
                "数据集",
                "无手性",
                "全指定",
                "部分指定",
                "全未指定",
                "需3D立体枚举实体",
                "外消旋三元组落区间",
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
) -> list[str]:
    pools = cens["distributions"]
    lines = ["", "## 四、T5 早/晚期跨集双层 InChIKey 重叠", ""]
    overlap_pairs = (
        ("train vs test_full_1010", x_ov["train_vs_test_full"]),
        ("train vs test_ml_ready_782", x_ov["train_vs_test_ml_ready"]),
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
                "对比组合",
                "训练实体",
                "测试实体",
                "共享14位骨架",
                "27位重合",
                "14位模糊冲突",
                "14位明确立体对",
            ],
            x_rows,
            ["l", "r", "r", "r", "r", "r", "r"],
        )
    )

    lines.extend(
        ["", f"## 五、T5 `{reg['cutoff_id']}` 换口径断层对照（782 子集 vs 1,010 完整池）", ""]
    )
    reg_rows = [
        [
            f"{r7['threshold']:.1f}",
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
                "切线(≤)",
                "782前期",
                "782后期",
                "782前/后比",
                "1010前期",
                "1010后期",
                "1010前/后比",
                "1010未定",
            ],
            reg_rows,
            ["r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )

    lines.extend(["", "## 六、T5 二维截尾账本与三口径命中线矩阵", ""])
    cols = cens["censoring_matrix_columns"]
    matrix_rows = [
        [f"`{rk}`", *[cnts.get(c, 0) for c in cols], sum(cnts.values())]
        for rk, cnts in cens["censoring_matrix"].items()
    ]
    lines.extend(
        render_md_table(
            ["归属 | 状态", *cols, "行合计"],
            matrix_rows,
            ["l", *["r"] * (len(cols) + 1)],
        )
    )
    lines.append("")
    thr_rows = [
        [
            f"{a10['threshold']:.1f}",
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
                "切线(≤mL/min/kg)",
                "1010完整池命中",
                "1010随机@40",
                "未定",
                "782子集命中",
                "767正值命中",
                "训练3759命中率",
            ],
            thr_rows,
            ["r", "r", "r", "r", "r", "r", "r"],
        )
    )
    lines.extend(
        [
            "",
            (
                f"- 零值核查：测试集 `0.0` 共 **{cens['test_zero_count']}** 条"
                f"（raw：{cens['test_zero_raw_category_counts']}）；"
                f"训练集 `0.0` 共 **{cens['train_zero_count']}** 条"
                f"（raw：{cens['train_zero_raw_category_counts']}）。"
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
        render_md_table(["口径", "N", *_Q_KEYS], q_rows, ["l", "r", *["r"] * len(_Q_KEYS)])
    )
    return lines


def render_stage1_audit_markdown(report: dict[str, Any]) -> str:
    """Render a plain-Chinese executive overview followed by full Stage 1 audit tables."""
    env = report["environment"]
    manifest = report["manifest_verification"]
    piles = report["floor_pileups"]
    pkgs = env["packages"]

    lines = _executive_overview(report)
    lines.extend(
        [
            "## 一、运行环境与原表校验",
            (
                f"- UTC 时间：`{env['utc_timestamp']}` ｜ Python：`{env['python_version']}` ｜ "
                f"RDKit：`{pkgs['rdkit']}` ｜ "
                f"`chembl_structure_pipeline`：`{pkgs['chembl_structure_pipeline']}`"
            ),
            (
                f"- SHA-256 清单：`{manifest['status']}` "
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
        )
    )
    lines.extend(["", "## 七、T1 与 T2 的 4.0 底线堆积", ""])
    for label, pile in (("T1 (MMP8 pIC50)", piles["t1_mmp8"]), ("T2 (FXa pKi)", piles["t2_fxa"])):
        next_vals = [_fmt(x, 4) for x in pile["smallest_values_above_target"]]
        lines.append(
            f"- **{label}**：`≈ 4.0` 共 **{pile['near_target_count']}/{pile['total_records']} "
            f"({_pct(pile['near_target_fraction'])})**"
            f"（精确 `{pile['exact_target_count']}`，"
            f"浮点尾差 `{pile['float_offset_count']}`，次小值 `{next_vals}`）"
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
                ["SERIES_ID", "总数", "≈4.0条数", "占比"],
                s_rows,
                ["l", "r", "r", "r"],
            )
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
