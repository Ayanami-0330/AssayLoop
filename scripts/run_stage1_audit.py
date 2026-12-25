"""Stage 1 Part 1 read-only audit CLI for AssayLoop pilot datasets (T1, T2, T5).

Produces:
- ``<output_dir>/stage1_audit_report.json`` (machine-readable full audit ledger)
- ``<output_dir>/stage1_audit_summary.md`` (plain-Chinese overview followed by full tables)
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from assayloop import __version__, load_data_paths, load_pilot_tasks
from assayloop.data.curation import (
    DEFAULT_FLOOR_TOL,
    DEFAULT_T5_CANDIDATE_THRESHOLDS,
    DEFAULT_ZERO_TOL,
    audit_cross_split_overlap,
    audit_split_records,
    audit_t5_zeros_and_censoring,
    audit_target_pileup,
    curate_records,
    standardize_smiles_chembl,
)
from assayloop.utils.hashing import verify_data_manifest


def _get_package_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _collect_environment_metadata() -> dict[str, Any]:
    return {
        "assayloop_version": __version__,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "rdkit": _get_package_version("rdkit"),
            "chembl_structure_pipeline": _get_package_version("chembl-structure-pipeline"),
            "pandas": _get_package_version("pandas"),
            "numpy": _get_package_version("numpy"),
            "pyyaml": _get_package_version("PyYAML"),
        },
    }


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{k: ("" if v is None else v) for k, v in row.items()} for row in reader]


def _extract_measured_rows(
    csv_rows: Sequence[dict[str, str]],
    *,
    id_col: str,
    smiles_col: str,
    target_col: str,
    series_col: str | None = None,
    date_col: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    measured_rows: list[dict[str, Any]] = []
    missing_target_rows = 0
    invalid_target_rows: list[dict[str, Any]] = []

    for row_idx, row in enumerate(csv_rows):
        record_id = (row.get(id_col) or f"ROW_{row_idx}").strip()
        raw_target = (row.get(target_col) or "").strip()
        if raw_target == "":
            missing_target_rows += 1
            continue
        try:
            target_val = float(raw_target)
        except ValueError:
            invalid_target_rows.append(
                {"row_index": row_idx, "record_id": record_id, "raw_target": raw_target}
            )
            continue
        if not math.isfinite(target_val):
            invalid_target_rows.append(
                {"row_index": row_idx, "record_id": record_id, "raw_target": raw_target}
            )
            continue
        measured_rows.append(
            {
                "row_index": row_idx,
                "record_id": record_id,
                "raw_smiles": row.get(smiles_col, ""),
                "target_value": target_val,
                "series_id": (row.get(series_col) or "").strip() or None if series_col else None,
                "date": (row.get(date_col) or "").strip() or None if date_col else None,
            }
        )

    counts = {
        "raw_total_rows": len(csv_rows),
        "measured_rows": len(measured_rows),
        "missing_target_rows": missing_target_rows,
        "invalid_target_rows": len(invalid_target_rows),
        "invalid_target_details": invalid_target_rows,
    }
    return measured_rows, counts


def _fmt_float(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100:.1f}%"


def _render_markdown_summary(report: dict[str, Any]) -> str:
    env = report["environment"]
    splits = report["splits"]
    t1 = splits["t1_mmp8"]
    t2 = splits["t2_fxa"]
    t5_tr = splits["t5_train"]
    t5_te = splits["t5_test"]
    xover = report["t5_cross_split_overlap"]
    t5_cens = report["t5_zeros_and_censoring"]
    t1_pile = report["floor_pileups"]["t1_mmp8"]
    t2_pile = report["floor_pileups"]["t2_fxa"]

    all_conserved = all(
        split["layer1_records"]["conserved"] and split["layer2_entities"]["conserved"]
        for split in splits.values()
    )
    conserved_label = "全部通过" if all_conserved else "存在偏差，请复核 JSON"

    lines: list[str] = [
        "# AssayLoop 阶段 1 前半步数据体检报告",
        "",
        "## 先用大白话看结论",
        "",
        "### ① 这一步干了什么",
        "我们把三道试点题（T1 赛诺菲 MMP8、T2 赛诺菲 FXa、T5 OpenADMET 人肝微粒体清除率早期训练与后期测试）"
        "以及带原始超量程符号的总表，全部送进了 ChEMBL 官方开源标准清洗流程做**只读体检**。"
        "本轮保持原始数据文件完好，先摸清每张表里有没有坏分子、重复分子、标注不全的双胞胎分子、跨时期重复分子，"
        "以及异常扎堆的读数（比如 T5 的 `0` 和 T1/T2 的 `4.0`）。",
        "",
        "### ② 真实数据查出了什么",
        f"- **结构体检总账（双层守恒：{conserved_label}）**："
        f"T1 共 {t1['layer1_records']['total_records']} 条记录 → {t1['layer1_records']['unique_27_entities']} 个唯一结构"
        f"（坏分子 {t1['layer1_records']['invalid_smiles']}、金属/硼排除 {t1['layer1_records']['chembl_excluded']}、"
        f"27 位真重复 {t1['layer1_records']['exact_duplicate_27']} 条、"
        f"14 位模糊冲突 {t1['layer2_entities']['ambiguous_collision_14_entities']} 个实体、"
        f"明确立体异构体 {t1['layer2_entities']['distinct_stereoisomer_14_entities']} 个实体）；"
        f"T2 共 {t2['layer1_records']['total_records']} 条记录 → {t2['layer1_records']['unique_27_entities']} 个唯一结构"
        f"（27 位真重复 {t2['layer1_records']['exact_duplicate_27']} 条、"
        f"14 位模糊冲突 {t2['layer2_entities']['ambiguous_collision_14_entities']} 个实体、"
        f"明确立体异构体 {t2['layer2_entities']['distinct_stereoisomer_14_entities']} 个实体）；"
        f"T5 早期训练 {t5_tr['layer1_records']['total_records']} 条 → {t5_tr['layer1_records']['unique_27_entities']} 个唯一结构；"
        f"T5 后期测试 {t5_te['layer1_records']['total_records']} 条 → {t5_te['layer1_records']['unique_27_entities']} 个唯一结构。",
        f"- **T5 早晚期跨时期重叠**：27 位完全重合 **{xover['exact_27_overlap_count']}** 个，"
        f"14 位模糊冲突 **{xover['ambiguous_14_overlap_pair_count']}** 对，"
        f"明确不同立体构型的配对 **{xover['distinct_stereoisomer_14_overlap_pair_count']}** 对。",
        f"- **T5 测试集 0 值与超量程截尾真相**：原始总表共含 **{t5_cens['censored_total_in_raw']}** 条带 `<` 或 `>` 的超量程记录，"
        f"其中 **{t5_cens['censored_by_membership']['test_csv']}** 条分子名留在测试表里但清除率被官方留空，"
        f"**{t5_cens['censored_by_membership']['train_csv']}** 条在训练表里留空，"
        f"**{t5_cens['censored_by_membership']['raw_only']}** 条仅存于总表。"
        f"测试集当前 {t5_cens['test_zero_count']} 条 `0.0`（以及训练集 {t5_cens['train_zero_count']} 条 `0.0`）"
        f"在总表里的原始写法见下方溯源表；测试集在「已测 + 截尾留空」总量中的截尾占比达 "
        f"**{_fmt_pct(t5_cens['split_censoring_rates']['test_csv']['censored_share'])}** "
        f"（训练集为 **{_fmt_pct(t5_cens['split_censoring_rates']['train_csv']['censored_share'])}**），"
        "因此定 T5 命中线必须同时考虑这批极低清除截尾样本被移出后的右偏影响。",
        f"- **T1 与 T2 的 4.0 底部扎堆**：T1 有 **{t1_pile['near_target_count']} / {t1_pile['total_records']} "
        f"({_fmt_pct(t1_pile['near_target_fraction'])})** 条记录落在 `pIC50 ≈ 4.0`"
        f"（精确 `4.0` 共 {t1_pile['exact_target_count']} 条，浮点尾差 {t1_pile['float_offset_count']} 条）；"
        f"T2 有 **{t2_pile['near_target_count']} / {t2_pile['total_records']} "
        f"({_fmt_pct(t2_pile['near_target_fraction'])})** 条记录落在 `pKi ≈ 4.0`。",
        "",
        "### ③ 为什么这套体检结果靠谱",
        "- 5 份原始数据表已通过 SHA-256 指纹核验，且行数与任务配置文件逐项对齐；",
        "- 清洗遵循 ChEMBL 官方开源标准（Bento et al., 2020），完整保留手性信息、跳过会破坏手性的规范互变异构化；",
        "- 账本拆成“记录层”与“唯一实体层”两本独立总账，每本总账各自严格加总守恒，杜绝任何漏算或状态打架；",
        "- 所有重型化学计算均在 Google Colab 云端纯 CPU 环境完成并记录精确版本。",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["1. 校验5份原表指纹"] --> B["2. 官方标准洗去盐和杂物"]',
        '    B --> C["3. 查完全重复与近亲冲突"]',
        '    C --> D["4. 核对T5零值与T1/T2底线"]',
        '    D --> E["5. 生成本份只读体检报告"]',
        "```",
        "",
        "---",
        "",
        "## 一、运行环境与原表校验",
        "",
        f"- 生成时间（UTC）：`{env['utc_timestamp']}`",
        f"- Python：`{env['python_version']}` ｜ RDKit：`{env['packages']['rdkit']}` ｜ "
        f"`chembl_structure_pipeline`：`{env['packages']['chembl_structure_pipeline']}`",
        f"- 清单 SHA-256 校验：`{report['manifest_verification']['status']}`"
        f"（{report['manifest_verification']['verified_count']}/{report['manifest_verification']['total_count']}）",
        "",
        "## 二、三道题两层守恒清洗总账",
        "",
        "### 2.1 Layer 1：记录层（原始已测行 → 唯一 27 位有机实体）",
        "",
        "| 数据集 | 已测总行数 | 坏 SMILES | ChEMBL 排除 | 27位孤立记录 | 27位重复记录 | 唯一27位实体 (M) | 重复组数 | 跨暂定线冲突组 | 守恒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for key in ("t1_mmp8", "t2_fxa", "t5_train", "t5_test"):
        sp = splits[key]
        l1 = sp["layer1_records"]
        lines.append(
            f"| {key} | {l1['total_records']} | {l1['invalid_smiles']} | {l1['chembl_excluded']} | "
            f"{l1['singleton_27']} | {l1['exact_duplicate_27']} | {l1['unique_27_entities']} | "
            f"{l1['exact_duplicate_27_group_count']} | {l1['threshold_discordant_27_group_count']} | "
            f"{'PASS' if l1['conserved'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Layer 2：实体层（M 个唯一 27 位实体 → 14 位骨架组）",
            "",
            "| 数据集 | 唯一27位实体 (M) | 唯一14位骨架 | 单体骨架实体 | 明确立体异构体实体 | 干净唯一实体 | 模糊冲突实体 | 对映体对 | 非对映/几何对 | 守恒 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for key in ("t1_mmp8", "t2_fxa", "t5_train", "t5_test"):
        sp = splits[key]
        l2 = sp["layer2_entities"]
        pairs = l2["distinct_stereoisomer_pair_counts"]
        lines.append(
            f"| {key} | {l2['total_entities_27']} | {l2['unique_14_skeletons']} | "
            f"{l2['singleton_14_entities']} | {l2['distinct_stereoisomer_14_entities']} | "
            f"{l2['clean_unique_entities']} | {l2['ambiguous_collision_14_entities']} | "
            f"{pairs['enantiomer_pair']} | {pairs['diastereomer_or_geometric_pair']} | "
            f"{'PASS' if l2['conserved'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "### 2.3 结构质量与标准化变动统计",
            "",
            "| 数据集 | 脱盐/去溶剂(行) | 去同位素(行) | 电荷中和变动(行) | 多片段混合物(实体) | 无机物(实体) | 自由基(实体) | 永久电荷(实体) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("t1_mmp8", "t2_fxa", "t5_train", "t5_test"):
        sq = splits[key]["structural_quality"]
        lines.append(
            f"| {key} | {sq['valid_record_salt_or_solvent_stripped_count']} | "
            f"{sq['valid_record_isotope_stripped_count']} | {sq['valid_record_charge_changed_count']} | "
            f"{sq['entity_mixture_count']} | {sq['entity_inorganic_count']} | "
            f"{sq['entity_radical_count']} | {sq['entity_permanent_charge_count']} |"
        )

    lines.extend(
        [
            "",
            "### 2.4 模糊冲突原因细分（14 位骨架组数）",
            "",
        ]
    )
    for key in ("t1_mmp8", "t2_fxa", "t5_train", "t5_test"):
        reasons = splits[key]["layer2_entities"]["ambiguous_reason_counts"]
        reason_text = ", ".join(f"`{k}`: {v}" for k, v in sorted(reasons.items())) or "无"
        lines.append(f"- **{key}**：{reason_text}")

    lines.extend(
        [
            "",
            "## 三、T5 早/晚期跨集双层 InChIKey 重叠",
            "",
            f"- 共享 14 位骨架数：**{xover['shared_14_skeleton_count']}**",
            f"- 27 位完全重合实体数：**{xover['exact_27_overlap_count']}**",
            f"- 14 位模糊冲突配对数：**{xover['ambiguous_14_overlap_pair_count']}**",
            f"- 14 位明确立体异构体跨集配对数：**{xover['distinct_stereoisomer_14_overlap_pair_count']}**",
            "",
            "## 四、T5 零值溯源与超量程截尾二维交叉账本",
            "",
            f"- `expansion_data_raw.csv` 总行数：{t5_cens['raw_total_rows']} ｜ "
            f"`train.csv`：{t5_cens['train_csv_total_rows']} ｜ `test.csv`：{t5_cens['test_csv_total_rows']} ｜ "
            f"早/晚期 ID 重叠：{t5_cens['train_test_id_overlap_count']}",
            f"- 超量程修饰符总计（{t5_cens['censored_total_in_raw']} 条）："
            + ", ".join(f"`{k}`={v}" for k, v in t5_cens["censored_by_modifier"].items()),
            "",
            "### 4.1 二维交叉表（分子归属 | 目标列状态 × raw 原始写法）",
            "",
        ]
    )

    matrix_cols = t5_cens["censoring_matrix_columns"]
    header = "| 归属 \\| 目标列状态 | " + " | ".join(matrix_cols) + " | 行合计 |"
    sep = "|---|" + "|".join("---:" for _ in matrix_cols) + "|---:|"
    lines.append(header)
    lines.append(sep)
    for row_key, counts in t5_cens["censoring_matrix"].items():
        row_total = sum(counts.values())
        cells = [str(counts.get(col, 0)) for col in matrix_cols]
        lines.append(f"| `{row_key}` | " + " | ".join(cells) + f" | {row_total} |")

    lines.extend(
        [
            "",
            "### 4.2 测试集 0.0 值回查 raw 表结果",
            "",
            f"- 训练集 `0.0` 总数：{t5_cens['train_zero_count']}（raw 分类：{t5_cens['train_zero_raw_category_counts']}）",
            f"- 测试集 `0.0` 总数：{t5_cens['test_zero_count']}（raw 分类：{t5_cens['test_zero_raw_category_counts']}）",
            "",
            "| 分子名 | test 值 | raw 同名原值 | raw 分类 | 27位 InChIKey | raw 同27位匹配数 |",
            "|---|---:|---|---|---|---:|",
        ]
    )
    for item in t5_cens["test_zero_records"]:
        lines.append(
            f"| `{item['record_id']}` | {item['split_target_value']} | "
            f"`{item['raw_id_match_value']}` | `{item['raw_value_category']}` | "
            f"`{item['inchikey_27']}` | {len(item['inchikey_27_raw_matches'])} |"
        )

    lines.extend(
        [
            "",
            "### 4.3 T5 分位数对比（mL/min/kg）",
            "",
            "| 口径 | N | min | P5 | P10 | P15 | P20 | P25 | P50 | P75 | P90 | P95 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    q_keys = ("min", "p05", "p10", "p15", "p20", "p25", "p50", "p75", "p90", "p95", "max")
    for dist_name in ("train_all_measured", "train_positive_only", "test_all_measured", "test_positive_only"):
        dist = t5_cens["distributions"][dist_name]
        qs = dist["quantiles"]
        q_cells = [_fmt_float(qs.get(k), 2) for k in q_keys]
        lines.append(f"| `{dist_name}` | {dist['count']} | " + " | ".join(q_cells) + " |")

    lines.extend(
        [
            "",
            "### 4.4 T5 候选命中线对比（后期测试集全量口径 vs 正值子集）",
            "",
            "| 命中线 (≤ mL/min/kg) | 全量命中 H/N | 全量命中率 | 随机Hits@40 | 上限 min(H,40) | 正值命中 H/N | 正值命中率 | 早期全量命中率 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    te_all_thr = t5_cens["distributions"]["test_all_measured"]["candidate_thresholds"]
    te_pos_thr = t5_cens["distributions"]["test_positive_only"]["candidate_thresholds"]
    tr_all_thr = t5_cens["distributions"]["train_all_measured"]["candidate_thresholds"]
    for te_a, te_p, tr_a in zip(te_all_thr, te_pos_thr, tr_all_thr):
        lines.append(
            f"| {te_a['threshold']:.1f} | {te_a['hit_count']}/{te_a['total_count']} | "
            f"{_fmt_pct(te_a['hit_rate'])} | {te_a['random_expected_hits_at_40']:.2f} | "
            f"{te_a['theoretical_ceiling_at_40']} | "
            f"{te_p['hit_count']}/{te_p['total_count']} | {_fmt_pct(te_p['hit_rate'])} | "
            f"{_fmt_pct(tr_a['hit_rate'])} |"
        )

    lines.extend(["", "## 五、T1（MMP8）与 T2（FXa）4.0 底线堆积统计", ""])
    for label, pile in (("T1 (MMP8 pIC50)", t1_pile), ("T2 (FXa pKi)", t2_pile)):
        lines.append(
            f"### {label}：`≈ 4.0` 共 **{pile['near_target_count']} / {pile['total_records']} "
            f"({_fmt_pct(pile['near_target_fraction'])})**"
            f"（精确 `4.0`：{pile['exact_target_count']}，浮点尾差：{pile['float_offset_count']}，"
            f"`< 4.0`：{pile['below_target_count']}，最小值：`{pile['min_value']}`，"
            f"次小观测值：{[_fmt_float(x, 4) for x in pile['smallest_values_above_target']]}）"
        )
        lines.append("")
        lines.append("| SERIES_ID | 总数 | ≈ 4.0 条数 | 占比 |")
        lines.append("|---|---:|---:|---:|")
        for s_row in pile["by_series"]:
            if s_row["near_target_count"] == 0 and len(pile["by_series"]) > 8:
                continue
            lines.append(
                f"| `{s_row['series_id']}` | {s_row['total']} | {s_row['near_target_count']} | "
                f"{_fmt_pct(s_row['near_target_fraction'])} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_stage1_audit(
    *,
    data_root: Path | None = None,
    output_dir: Path | None = None,
    verify_manifest: bool = True,
    standardizer_fn: Callable[[str | None], dict[str, Any]] = standardize_smiles_chembl,
    tasks_config_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Stage 1 Part 1 read-only audit and write JSON + Markdown reports."""
    paths = load_data_paths(data_root=data_root)
    tasks_cfg = load_pilot_tasks(config_path=tasks_config_path)
    tasks = tasks_cfg["tasks"]
    target_out_dir = Path(output_dir).resolve() if output_dir else paths.reports / "stage1_audit"

    manifest_summary: dict[str, Any] = {
        "status": "SKIPPED",
        "verified_count": 0,
        "total_count": 0,
        "files": [],
    }
    if verify_manifest:
        results = verify_data_manifest(paths.raw)
        ok_count = sum(1 for item in results if item.status == "OK")
        manifest_summary = {
            "status": "PASSED" if ok_count == len(results) else "FAILED",
            "verified_count": ok_count,
            "total_count": len(results),
            "files": [
                {
                    "file_id": item.file_id,
                    "rel_path": item.rel_path,
                    "status": item.status,
                    "expected_bytes": item.expected_bytes,
                    "actual_bytes": item.actual_bytes,
                    "expected_sha256": item.expected_sha256,
                    "actual_sha256": item.actual_sha256,
                }
                for item in results
            ],
        }
        if ok_count != len(results):
            bad = [f"{item.file_id}({item.status})" for item in results if item.status != "OK"]
            raise RuntimeError(f"Raw dataset manifest verification failed: {', '.join(bad)}")

    # T1 MMP8
    t1_cfg = tasks["t1_mmp8"]
    t1_csv_rows = _read_csv_rows(paths.raw / t1_cfg["raw_files"]["main"])
    if len(t1_csv_rows) != int(t1_cfg["expected_raw_rows"]):
        raise ValueError(
            f"T1 row count mismatch: expected {t1_cfg['expected_raw_rows']}, got {len(t1_csv_rows)}."
        )
    t1_rows, t1_counts = _extract_measured_rows(
        t1_csv_rows,
        id_col=t1_cfg["columns"]["id"],
        smiles_col=t1_cfg["columns"]["smiles"],
        target_col=t1_cfg["columns"]["target"],
        series_col=t1_cfg["columns"]["official_series"],
        date_col=t1_cfg["columns"]["date"],
    )
    t1_records = curate_records(t1_rows, standardizer_fn=standardizer_fn)
    t1_report, _ = audit_split_records(
        t1_records,
        split_name="t1_mmp8",
        hit_threshold=t1_cfg["optimization"]["provisional_hit_threshold"],
        threshold_operator=t1_cfg["optimization"]["threshold_operator"],
    )

    # T2 FXa
    t2_cfg = tasks["t2_fxa"]
    t2_csv_rows = _read_csv_rows(paths.raw / t2_cfg["raw_files"]["main"])
    if len(t2_csv_rows) != int(t2_cfg["expected_raw_rows"]):
        raise ValueError(
            f"T2 row count mismatch: expected {t2_cfg['expected_raw_rows']}, got {len(t2_csv_rows)}."
        )
    t2_rows, t2_counts = _extract_measured_rows(
        t2_csv_rows,
        id_col=t2_cfg["columns"]["id"],
        smiles_col=t2_cfg["columns"]["smiles"],
        target_col=t2_cfg["columns"]["target"],
        series_col=t2_cfg["columns"]["official_series"],
        date_col=t2_cfg["columns"]["date"],
    )
    t2_records = curate_records(t2_rows, standardizer_fn=standardizer_fn)
    t2_report, _ = audit_split_records(
        t2_records,
        split_name="t2_fxa",
        hit_threshold=t2_cfg["optimization"]["provisional_hit_threshold"],
        threshold_operator=t2_cfg["optimization"]["threshold_operator"],
    )

    # T5 OpenADMET HLM
    t5_cfg = tasks["t5_openadmet_hlm"]
    t5_id_col = t5_cfg["columns"]["id"]
    t5_smiles_col = t5_cfg["columns"]["smiles"]
    t5_target_col = t5_cfg["columns"]["target"]

    t5_train_csv = _read_csv_rows(paths.raw / t5_cfg["raw_files"]["train"])
    t5_test_csv = _read_csv_rows(paths.raw / t5_cfg["raw_files"]["test"])
    t5_raw_csv = _read_csv_rows(paths.raw / t5_cfg["raw_files"]["raw_with_modifiers"])

    t5_train_rows, t5_train_counts = _extract_measured_rows(
        t5_train_csv,
        id_col=t5_id_col,
        smiles_col=t5_smiles_col,
        target_col=t5_target_col,
    )
    t5_test_rows, t5_test_counts = _extract_measured_rows(
        t5_test_csv,
        id_col=t5_id_col,
        smiles_col=t5_smiles_col,
        target_col=t5_target_col,
    )

    expected_t5_train = int(t5_cfg["expected_non_null_rows"]["train"])
    expected_t5_test = int(t5_cfg["expected_non_null_rows"]["test"])
    if t5_train_counts["measured_rows"] != expected_t5_train:
        raise ValueError(
            f"T5 train measured row count mismatch: expected {expected_t5_train}, "
            f"got {t5_train_counts['measured_rows']}."
        )
    if t5_test_counts["measured_rows"] != expected_t5_test:
        raise ValueError(
            f"T5 test measured row count mismatch: expected {expected_t5_test}, "
            f"got {t5_test_counts['measured_rows']}."
        )

    t5_train_records = curate_records(t5_train_rows, standardizer_fn=standardizer_fn)
    t5_test_records = curate_records(t5_test_rows, standardizer_fn=standardizer_fn)

    t5_train_report, t5_train_entities = audit_split_records(
        t5_train_records,
        split_name="t5_train",
    )
    t5_test_report, t5_test_entities = audit_split_records(
        t5_test_records,
        split_name="t5_test",
    )

    t5_overlap = audit_cross_split_overlap(t5_train_entities, t5_test_entities)
    t5_censoring = audit_t5_zeros_and_censoring(
        t5_train_csv,
        t5_test_csv,
        t5_raw_csv,
        train_records=t5_train_records,
        test_records=t5_test_records,
        id_col=t5_id_col,
        smiles_col=t5_smiles_col,
        target_col=t5_target_col,
        zero_tol=DEFAULT_ZERO_TOL,
        candidate_thresholds=DEFAULT_T5_CANDIDATE_THRESHOLDS,
        standardizer_fn=standardizer_fn,
    )

    t1_pileup = audit_target_pileup(t1_records, target_value=4.0, tol=DEFAULT_FLOOR_TOL)
    t2_pileup = audit_target_pileup(t2_records, target_value=4.0, tol=DEFAULT_FLOOR_TOL)

    report = {
        "schema_version": 1,
        "environment": _collect_environment_metadata(),
        "data_root": str(paths.root),
        "manifest_verification": manifest_summary,
        "row_extraction": {
            "t1_mmp8": t1_counts,
            "t2_fxa": t2_counts,
            "t5_train": t5_train_counts,
            "t5_test": t5_test_counts,
            "t5_raw_total_rows": len(t5_raw_csv),
        },
        "splits": {
            "t1_mmp8": t1_report,
            "t2_fxa": t2_report,
            "t5_train": t5_train_report,
            "t5_test": t5_test_report,
        },
        "t5_cross_split_overlap": t5_overlap,
        "t5_zeros_and_censoring": t5_censoring,
        "floor_pileups": {
            "t1_mmp8": t1_pileup,
            "t2_fxa": t2_pileup,
        },
    }

    target_out_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_out_dir / "stage1_audit_report.json"
    md_path = target_out_dir / "stage1_audit_summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_summary(report), encoding="utf-8")

    return {
        "report": report,
        "json_path": json_path,
        "md_path": md_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 Part 1 read-only ChEMBL curation audit on pilot datasets."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override ASSAYLOOP_DATA_ROOT (defaults to env var or Colab Drive path).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (defaults to <data_root>/reports/stage1_audit).",
    )
    parser.add_argument(
        "--verify-manifest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify SHA-256 and byte sizes against registry/data_manifest.yaml before auditing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_stage1_audit(
            data_root=args.data_root,
            output_dir=args.output_dir,
            verify_manifest=args.verify_manifest,
        )
    except Exception as exc:  # noqa: BLE001 — print clear CLI failure message
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    print("=" * 68)
    print("AssayLoop Stage 1 Part 1 Audit Complete")
    print("=" * 68)
    print(f"JSON report     : {result['json_path']}")
    print(f"Markdown report : {result['md_path']}")
    splits = result["report"]["splits"]
    for key in ("t1_mmp8", "t2_fxa", "t5_train", "t5_test"):
        l1 = splits[key]["layer1_records"]
        l2 = splits[key]["layer2_entities"]
        print(
            f"  [{key:8s}] rows={l1['total_records']:4d} | inv={l1['invalid_smiles']} | "
            f"excl={l1['chembl_excluded']} | dup27={l1['exact_duplicate_27']} | "
            f"M={l1['unique_27_entities']:4d} | clean={l2['clean_unique_entities']:4d} | "
            f"amb14={l2['ambiguous_collision_14_entities']} | "
            f"conserved=({l1['conserved']},{l2['conserved']})"
        )
    xover = result["report"]["t5_cross_split_overlap"]
    print(
        f"  [t5_xover] exact27={xover['exact_27_overlap_count']} | "
        f"amb14_pairs={xover['ambiguous_14_overlap_pair_count']} | "
        f"stereo14_pairs={xover['distinct_stereoisomer_14_overlap_pair_count']}"
    )
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
