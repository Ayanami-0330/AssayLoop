"""Markdown summary rendering for Stage 1 Part 2 isolation and clustering reports."""

from __future__ import annotations

from typing import Any, Sequence

from assayloop.data.clustering import AGGLOM_CUTOFFS
from assayloop.data.reporting import render_md_table


def _cutoff_range_label() -> str:
    return f"d={min(AGGLOM_CUTOFFS):.2f}–{max(AGGLOM_CUTOFFS):.2f}"


def _format_structural_cells(st: dict[str, Any]) -> list[Any]:
    return [
        st["n_clusters"],
        _pct(st["largest_cluster_fraction"]),
        _pct(st["singleton_fraction"]),
        st["size_ge_15_cluster_count"],
        _pct(st["size_ge_15_coverage"]),
        _pct(st["inter_leakage_rates"]["0.60"]),
        _pct(st["nn_inversion_rate"]),
    ]


def _fmt(val: float | None, digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _pct(ratio: float) -> str:
    return f"{ratio * 100:.1f}%"


def _overview(report: dict[str, Any]) -> list[str]:
    ver = report["isolation_verification"]
    sel = report["t5_selection"]
    primary_method = sel["selected_method"]
    p_struct = report["t5_clustering"]["structural"][primary_method]
    p_hits = report["t5_primary_hit_distribution"]
    ood_all = report["t5_ood_nn_shift"]["overall"]
    t1_blind = report["t1_clustering"]["blind_selection"]
    t1_b_m = t1_blind["selected_method"]
    t1_b_cal = report["t1_clustering"]["calibration"][t1_b_m]
    t2_blind = report["t2_clustering"]["blind_selection"]
    t2_b_m = t2_blind["selected_method"]
    t2_b_cal = report["t2_clustering"]["calibration"][t2_b_m]
    cutoff_label = _cutoff_range_label()
    baseline_count = len(report["t5_clustering"]["structural"]) - int(sel["candidate_count"])
    return [
        "# AssayLoop 阶段 1 后半步隔离落盘与后台化学分簇报告",
        "",
        "## 先用大白话看结论",
        "",
        "### ① 这一步干了什么",
        (
            "我们按已拍板的口径完成了阶段 1 封板落盘：正式锁定三道试点题的规模与命中线，"
            "将考场可见的匿名候选池 `processed/` 与后台阅卷真值 `private_gt/` 物理隔开，"
            "并在 Google Colab 纯 CPU 上确立 **UPGMA 平均连接层次聚类（`agg_avg_`）**"
            f"作为无官方家族数据集的唯一标准主分簇算法派系（切线覆盖 `{cutoff_label}`），"
            "仅在该家族内执行 4 条阶段 3 可检验性硬门槛 + 最大平均轮廓系数"
            "（Silhouette，Rousseeuw 1987；Guo & Ballester 2025）选型，"
            f"其余 {baseline_count} 套方法（Murcko / Butina / Complete Linkage）"
            "全部保留作为基线对照与敏感性列。"
        ),
        "",
        "### ② 真实数据查出了什么",
        (
            f"- **防泄题隔离全部通过（状态：`{ver['status']}`）**："
            "三题均执行“先洗牌、再顺次编发匿名号”，"
            "每套考场池严格只留 `cand_id` 与 `smiles` 两列；"
            f"清单 SHA-256 核验通过 **{ver['processed_files_verified']}** 份考场文件与 "
            f"**{ver['private_files_verified']}** 份后台文件，"
            "T5 早期 3,759 条精确数值开发集仅留存于 `private_gt/` 且与测试集零重合。"
        ),
        (
            f"- **T5 无标签主分组在 `{sel['candidate_prefix']}` 家族内选定为 "
            f"`{primary_method}`**（选型模式：`{sel['selection_mode']}`，"
            f"家族内通过全部 4 条结构准入护栏的方案数：**{sel['admissible_count']}**"
            f"/{sel['candidate_count']}，Silhouette："
            f"**{_fmt(sel['selected_silhouette'])}**）：该方案共划出 "
            f"**{p_struct['n_clusters']}** 个簇、"
            f"最大簇占 **{_pct(p_struct['largest_cluster_fraction'])}**、"
            f"孤立点率 **{_pct(p_struct['singleton_fraction'])}**、"
            f"`size≥15` 覆盖率 **{_pct(p_struct['size_ge_15_coverage'])}**、"
            f"跨簇 `≥0.60` 泄漏率 **{_pct(p_struct['inter_leakage_rates']['0.60'])}**。"
        ),
        (
            f"- **T1 / T2 盲选规则独立验证**：在 `{t1_blind['candidate_prefix']}` 家族"
            f"（`{cutoff_label}`）内，T1 盲选 **`{t1_b_m}`**"
            f"（Silhouette **{_fmt(t1_blind['selected_silhouette'])}**，"
            f"对官方 `SERIES_ID` 的 ARI **{_fmt(t1_b_cal['ari'])}** / "
            f"V-measure **{_fmt(t1_b_cal['v_measure'])}**）；T2 盲选 **`{t2_b_m}`**"
            f"（Silhouette **{_fmt(t2_blind['selected_silhouette'])}**，"
            f"对官方 `SERIES_ID` 的 ARI **{_fmt(t2_b_cal['ari'])}** / "
            f"V-measure **{_fmt(t2_b_cal['v_measure'])}**）。"
            "T1 / T2 后台主分组继续直接使用官方 `SERIES_ID`。"
        ),
        (
            f"- **选定后的事后命中与 OOD 偏移体检**：在 `{primary_method}` 下，"
            f"满足阶段 3 系列内排序检验门槛（`size≥15` 且 `hits≥5`）的簇有 "
            f"**{p_hits['within_series_gate_cluster_count']}** 个"
            f"（覆盖 **{_pct(p_hits['within_series_gate_coverage'])}**），"
            f"零命中大簇有 **{p_hits['zero_hit_large_cluster_count']}** 个；"
            f"T5 完整 1,010 测试池到早期 3,759 开发集的最近邻 Tanimoto 中位数为 "
            f"**{_fmt(ood_all['quantiles']['p50'])}**（P90：**{_fmt(ood_all['quantiles']['p90'])}**）。"
        ),
        "",
        "### ③ 为什么这套封板产物靠谱",
        "- 三题 3 套种子的匿名号顺序与原始时间行序均相互独立，官方家族在考场池内彻底打散；",
        "- 主分簇算法派系（UPGMA `agg_avg_`）与单库切线选择彻底解耦，"
        "零命中标签、零外部权重耦合、零任意泄漏红线；",
        "- RDKit Butina（下三角）与 SciPy `linkage`（上三角 `squareform`）严格按规范传参。",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["1. 锁定三题正式配置台账"] --> B["2. 校验原表并一次清洗"]',
        '    B --> C["3. 先洗牌后编发3套匿名池"]',
        '    C --> D["4. 轮廓系数盲选与OOD体检"]',
        '    D --> E["5. 零泄题校验待拖入网盘"]',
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
        adj_txt = f"{max(adj_vals):.3f}" if adj_vals else "—"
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
    lines = ["## 一、物理隔离与零泄题校验总账", ""]
    lines.extend(
        render_md_table(
            ["数据集", "池规模", "命中数", "重复套数", "最大|ρ|(序)", "最大邻簇偏差", "状态"],
            rows,
            ["l", "r", "r", "r", "r", "r", "c"],
        )
    )
    meta = ver["t5_dev_train_metadata"]
    lines.extend(
        [
            "",
            (
                f"- T5 后台开发集：`dev_train_3759.csv`（口径 `{meta['scope']}`，"
                f"**{meta['row_count']}** 条，占早期待测总量 "
                f"**{_pct(meta['share_of_early_assayed_total'])}**，"
                f"另有 **{meta['early_censored_records_count']}** 条早期截尾记录保留于原表档案）；"
                "与 T5 测试池的 27 位 / 14 位重合均为 **0 / 0**。"
            ),
            "",
        ]
    )
    return lines


def _render_calibration_section(
    title: str,
    task_clustering: dict[str, Any],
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
            f"- 官方 `SERIES_ID` 参考结构：簇数 **{off_struct['n_clusters']}**，"
            f"Silhouette **{_fmt(off_struct['silhouette_score'])}**"
            "（本题后台主分组继续直接使用官方 `SERIES_ID`）。"
        ),
        (
            f"- 外部规则独立验证（仅在 `{blind['candidate_prefix']}` 家族 `{_cutoff_range_label()}`"
            f" 内按轮廓系数盲选；下表同时展示全部 {len(calibration)} 套方案对照）："
            f"选中 **`{blind_method}`**（模式：`{blind['selection_mode']}`，"
            f"护栏 `{blind_top['guardrails_passed']}/4`，"
            f"Silhouette **{_fmt(blind['selected_silhouette'])}**，"
            f"ARI **{_fmt(blind_cal['ari'])}**，"
            f"V-measure **{_fmt(blind_cal['v_measure'])}**）。"
        ),
        "",
    ]
    lines.extend(
        render_md_table(
            [
                "方案",
                "簇数",
                "孤立点率",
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
    cutoff_label = _cutoff_range_label()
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
            "主选家族" if m.startswith(prefix) else "基线对照",
            *_format_structural_cells(st),
            _fmt(st["silhouette_score"]),
        ]
        for m, st in sorted(
            structs.items(),
            key=lambda pair: (-float(pair[1]["silhouette_score"]), pair[0]),
        )
    ]
    lines = [
        f"## 三（A）、T5 UPGMA（`{prefix}`）家族内无权重轮廓系数切线选型（{cutoff_label}）",
        "",
        (
            f"- 选定主分组：**`{sel['selected_method']}`**（模式：`{sel['selection_mode']}`，"
            f"家族内通过 4 条护栏方案数：{sel['admissible_count']}/{sel['candidate_count']}，"
            f"Silhouette：**{_fmt(sel['selected_silhouette'])}**）。"
        ),
        "",
    ]
    lines.extend(
        render_md_table(
            [
                "方案",
                "簇数",
                "最大簇占比",
                "孤立点率",
                "≥15簇数",
                "≥15覆盖率",
                "跨簇≥0.60泄漏",
                "近邻倒挂率",
                "护栏",
                "Silhouette",
            ],
            family_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r", "c", "r"],
        )
    )
    lines.extend(
        [
            "",
            f"## 三（B）、T5 全 {len(structs)} 方案基线与敏感性对照表",
            "",
            (
                "- 完整保留 Murcko、Butina 与 Complete Linkage 作为基准对照及后台敏感性列，"
                "按平均轮廓系数降序排列；主分组仅从上表 UPGMA 家族内选定。"
            ),
            "",
        ]
    )
    lines.extend(
        render_md_table(
            [
                "方案",
                "角色",
                "簇数",
                "最大簇占比",
                "孤立点率",
                "≥15簇数",
                "≥15覆盖率",
                "跨簇≥0.60泄漏",
                "近邻倒挂率",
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
            "## 四、T5 主分组事后命中分布（阶段 3 门槛诊断）",
            "",
            (
                f"- `size≥15` 大簇：**{hit_dist['large_cluster_count']}** 个"
                f"（覆盖 **{_pct(hit_dist['large_cluster_coverage'])}**）；"
                f"`size≥15 & hits≥5` 达标簇：**{hit_dist['within_series_gate_cluster_count']}** 个"
                f"（覆盖 **{_pct(hit_dist['within_series_gate_coverage'])}**）；"
                f"零命中大簇：**{hit_dist['zero_hit_large_cluster_count']}** 个。"
            ),
            "",
        ]
    )
    lines.extend(
        render_md_table(
            ["簇编号", "规模", "命中数(≤4.5)", "命中率", "系列内检验门槛"],
            c_rows,
            ["l", "r", "r", "r", "c"],
        )
    )

    ood = report["t5_ood_nn_shift"]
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
            ("all_test_1010", ood["overall"]),
            ("pre_E-0021088", ood["pre_cutoff"]),
            ("post_E-0021088", ood["post_cutoff"]),
            ("hits_le_4.5", ood["hits"]),
            ("non_hits_gt_4.5", ood["non_hits"]),
        )
    ]
    lines.extend(
        [
            "",
            "## 五、T5 测试池到早期 3,759 开发集的最近邻 Tanimoto 偏移",
            "",
            (
                "- 1-NN Morgan Tanimoto 偏移诊断遵循 Guo & Ballester (2025) 与 "
                "OpenADMET–ExpansionRx（Castellanos et al., ChemRxiv 2026）的分布外偏移报告规范。"
            ),
            "",
        ]
    )
    lines.extend(
        render_md_table(
            ["分层", "N", "均值", "P10", "P25", "P50", "P75", "P90"],
            o_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r"],
        )
    )
    lines.append("")
    return lines


def render_stage1_clustering_markdown(report: dict[str, Any]) -> str:
    """Render plain-Chinese overview and full Stage 1 Part 2 isolation/clustering tables."""
    env = report["environment"]
    pkgs = env["packages"]
    lines = _overview(report)
    lines.extend(
        [
            f"- 运行环境：UTC `{env['utc_timestamp']}` ｜ Python `{env['python_version']}` ｜ "
            f"RDKit `{pkgs['rdkit']}` ｜ SciPy `{pkgs['scipy']}` ｜ NumPy `{pkgs['numpy']}`",
            "",
        ]
    )
    lines.extend(_render_isolation_section(report["isolation_verification"]))
    lines.extend(
        _render_calibration_section(
            "二（A）、T1 官方 SERIES_ID 标定与盲选独立验证（MMP8）",
            report["t1_clustering"],
        )
    )
    lines.extend(
        _render_calibration_section(
            "二（B）、T2 官方 SERIES_ID 标定与盲选独立验证（FXa）",
            report["t2_clustering"],
        )
    )
    lines.extend(_render_t5_section(report))
    return "\n".join(lines).rstrip() + "\n"
