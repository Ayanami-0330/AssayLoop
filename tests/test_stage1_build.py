"""Unit and integration tests for Stage 1 Part 2 isolation, anonymization, and clustering."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

import assayloop.data.clustering as clustering_mod
from assayloop import get_repo_root
from assayloop.data import (
    StandardizedMol,
    StandardizedRecord,
    StereoProfile,
    build_anonymized_repeats,
    cluster_agglomerative_tanimoto,
    cluster_butina,
    cluster_murcko_scaffolds,
    compute_ari,
    compute_cross_set_nn_similarity,
    compute_mean_silhouette,
    compute_morgan_tanimoto_matrix,
    compute_nmi_and_v_measure,
    parse_assay_measurement,
    parse_inchikey_blocks,
    prepare_distance_matrix,
    select_primary_clustering,
    spearman_rank_corr,
    summarize_cluster_hit_distribution,
    summarize_structural_partition,
    verify_stage1_isolation,
    write_artifact_manifest,
    write_t5_dev_train_table,
    write_task_isolated_artifacts,
)
from assayloop.data.pool_builder import (
    _scan_public_csv_for_leaks,
    _scan_public_manifest_for_leaks,
)

_TEST_GUARDRAILS = {
    "max_singleton_fraction": 0.25,
    "min_size_ge_15_coverage": 0.50,
    "min_size_ge_15_cluster_count": 5,
    "max_largest_cluster_fraction": 0.50,
}


def _fake_key(idx: int) -> tuple[str, str, str, str]:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    chars = []
    val = idx
    for _ in range(14):
        chars.append(letters[val % 26])
        val //= 26
    ik14 = "".join(reversed(chars))
    ik27 = f"{ik14}-UHFFFAOYSA-N"
    return ik27, ik14, "UHFFFAOYSA", "N"


def _make_record(
    idx: int,
    raw_id: str,
    val: str,
    *,
    smi: str | None = None,
    series: str | None = None,
    date: str | None = None,
    ik27_override: str | None = None,
) -> StandardizedRecord:
    if ik27_override is not None:
        ik14, b2, b3 = parse_inchikey_blocks(ik27_override)
        ik27 = ik27_override
    else:
        ik27, ik14, b2, b3 = _fake_key(idx)
    smiles = smi if smi is not None else ("C" * ((idx % 5) + 1) + "O")
    mol = StandardizedMol(
        record_outcome="valid_organic",
        standardized_smiles=smiles,
        inchikey_27=ik27,
        inchikey_14=ik14,
        inchikey_block2=b2,
        inchikey_block3=b3,
        standard_inchi=f"InChI=1S/C{(idx % 5) + 1}H4O",
        stereo_profile=StereoProfile(0, 0, 0, 0, 0, 0, 0),
        num_raw_fragments=1,
        num_parent_fragments=1,
        is_organic=True,
    )
    return StandardizedRecord(
        row_index=idx,
        record_id=raw_id,
        raw_smiles=smiles,
        measurement=parse_assay_measurement(val),
        mol=mol,
        series_id=series,
        date=date,
    )


def _mini_tasks_cfg(pool_size: int = 4) -> dict[str, Any]:
    return {
        "protocol": {
            "rounds": 5,
            "batch_size": 8,
            "total_budget": 40,
            "repeat_seeds": [
                {"repeat_id": 1, "seed": 101},
                {"repeat_id": 2, "seed": 202},
                {"repeat_id": 3, "seed": 303},
            ],
        },
        "tasks": {
            "t1_mmp8": {
                "code": "T1",
                "cand_id_prefix": "T1",
                "domain": "potency",
                "expected_pool_size": pool_size,
                "expected_hits": 1,
                "optimization": {"hit_threshold": 8.5, "threshold_operator": ">="},
            },
            "t2_fxa": {
                "code": "T2",
                "cand_id_prefix": "T2",
                "domain": "potency",
                "expected_pool_size": pool_size,
                "expected_hits": 1,
                "optimization": {"hit_threshold": 8.5, "threshold_operator": ">="},
            },
            "t5_openadmet_hlm": {
                "code": "T5",
                "cand_id_prefix": "T5",
                "domain": "admet_metabolism",
                "expected_pool_size": pool_size,
                "expected_hits": 1,
                "optimization": {"hit_threshold": 4.5, "threshold_operator": "<="},
            },
        },
    }


def _populate_mini_root(root: Path, pool_size: int = 12) -> dict[str, Any]:
    cfg = _mini_tasks_cfg(pool_size=pool_size)
    proc_dir = root / "processed"
    priv_dir = root / "private_gt"
    proc_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)
    proc_rels: list[str] = []
    priv_rels: list[str] = []
    for offset, (task_key, task_cfg) in enumerate(cfg["tasks"].items()):
        is_t5 = task_key == "t5_openadmet_hlm"
        recs = [
            _make_record(
                offset * 100 + i,
                f"E-002100{i}" if is_t5 else f"CPD_{offset}_{i:04d}",
                ("< 4.5" if i == 0 else "20.0") if is_t5 else ("9.0" if i == 0 else "6.0"),
                series=None if is_t5 else ("SeriesAlpha" if i < pool_size // 2 else "SeriesBeta"),
                date=None if is_t5 else f"2003-01-{i + 1:02d}",
            )
            for i in range(pool_size)
        ]
        prim = {r.inchikey_27 or "": f"C_{i % 2}" for i, r in enumerate(recs)}
        intra = {r.inchikey_27 or "": 0.8 for r in recs}
        inter = {r.inchikey_27 or "": 0.2 for r in recs}
        cross = {r.inchikey_27 or "": 0.3 for r in recs} if is_t5 else None
        p_rels, g_rels = write_task_isolated_artifacts(
            processed_dir=proc_dir,
            private_dir=priv_dir,
            task_key=task_key,
            task_cfg=task_cfg,
            records=recs,
            ambiguous_14_groups=[],
            repeat_seeds=cfg["protocol"]["repeat_seeds"],
            primary_cluster_map=prim,
            candidate_cluster_maps={"demo": prim},
            primary_nn_intra=intra,
            primary_nn_inter=inter,
            cross_set_nn_sim=cross,
        )
        proc_rels.extend(p_rels)
        priv_rels.extend(g_rels)

    dev_recs = [
        _make_record(900 + i, f"E-000100{i}", "15.0")
        for i in range(2)
    ]
    priv_rels.append(write_t5_dev_train_table(priv_dir, dev_recs))
    write_artifact_manifest(
        proc_dir,
        proc_rels,
        manifest_filename="stage1_processed_manifest.json",
    )
    write_artifact_manifest(
        priv_dir,
        priv_rels,
        manifest_filename="stage1_private_manifest.json",
        metadata={
            "dev_train_3759": {
                "scope": "t5_early_exact_measured_dev_split",
                "row_count": len(dev_recs),
                "early_censored_records_count": 48,
                "share_of_early_assayed_total": len(dev_recs) / (len(dev_recs) + 48),
            }
        },
    )
    return cfg


def test_shuffle_first_anonymization_uniqueness_and_reproducibility() -> None:
    recs = [
        _make_record(i, f"RAW_{i:04d}", "6.0", series="Alpha" if i < 125 else "Beta")
        for i in range(250)
    ]
    dup = _make_record(999, "RAW_DUP", "7.0", ik27_override=recs[0].inchikey_27)
    seeds = [
        {"repeat_id": 1, "seed": 101},
        {"repeat_id": 2, "seed": 202},
        {"repeat_id": 3, "seed": 303},
    ]
    with pytest.raises(ValueError, match="unique inchikey_27"):
        build_anonymized_repeats(
            [*recs, dup], task_key="t1_mmp8", id_prefix="T1", repeat_seeds=seeds
        )

    run_a = build_anonymized_repeats(recs, task_key="t1_mmp8", id_prefix="T1", repeat_seeds=seeds)
    run_b = build_anonymized_repeats(
        list(reversed(recs)), task_key="t1_mmp8", id_prefix="T1", repeat_seeds=seeds
    )
    assert run_a == run_b
    perms = set()
    for rid in (1, 2, 3):
        pub_rows, map_rows = run_a[rid]
        assert [r["cand_id"] for r in pub_rows] == [f"T1_R{rid}_{p:04d}" for p in range(1, 251)]
        rho = spearman_rank_corr(
            [float(r["shuffled_pos"]) for r in map_rows],
            [float(r["raw_row_index"]) for r in map_rows],
        )
        assert abs(rho) < 0.15
        perms.add(tuple(r["inchikey_27"] for r in map_rows))
    assert len(perms) == 3


@pytest.mark.parametrize(
    ("mode", "expected_match"),
    [
        ("extra_col", "columns must be"),
        ("raw_id_leak", "Raw identifier"),
        ("series_leak", "Official series label"),
        ("tampered_smiles_leak", "Official series label"),
        ("unshuffled_order", "matches sorted raw row order"),
        ("dev_overlap", "Overlap detected"),
        ("hit_count_mismatch", "expected 1 hits"),
    ],
)
def test_verify_stage1_isolation_catches_all_leakage_modes(
    tmp_path: Path,
    mode: str,
    expected_match: str,
) -> None:
    root = tmp_path / "AssayLoop_Data"
    cfg = _populate_mini_root(root, pool_size=12)
    assert verify_stage1_isolation(root, cfg)["status"] == "PASSED"

    pub_t1 = root / "processed" / "t1_mmp8" / "pool_repeat1.csv"
    map_t1 = root / "private_gt" / "t1_mmp8" / "repeat1_mapping.csv"
    dev_t5 = root / "private_gt" / "t5_openadmet_hlm" / "dev_train_3759.csv"

    if mode == "extra_col":
        rows = pub_t1.read_text(encoding="utf-8").splitlines()
        pub_t1.write_text(
            "\n".join([rows[0] + ",extra", *[r + ",x" for r in rows[1:]]]) + "\n",
            encoding="utf-8",
        )
    elif mode == "raw_id_leak":
        text = pub_t1.read_text(encoding="utf-8").replace("T1_R1_0001", "CPD_0_0000")
        pub_t1.write_text(text, encoding="utf-8")
    elif mode == "series_leak":
        text = pub_t1.read_text(encoding="utf-8").replace("T1_R1_0001", "T1_SeriesAlpha")
        pub_t1.write_text(text, encoding="utf-8")
    elif mode == "tampered_smiles_leak":
        lines = pub_t1.read_text(encoding="utf-8").splitlines()
        cid, _ = lines[1].split(",", 1)
        lines[1] = f"{cid},SeriesAlpha"
        pub_t1.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif mode == "unshuffled_order":
        with map_t1.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for idx, row in enumerate(rows):
            row["raw_row_index"] = str(idx)
        with map_t1.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif mode == "dev_overlap":
        gt_t5 = root / "private_gt" / "t5_openadmet_hlm" / "ground_truth.csv"
        with gt_t5.open("r", encoding="utf-8", newline="") as handle:
            first_gt = next(csv.DictReader(handle))
        with dev_t5.open("r", encoding="utf-8", newline="") as handle:
            dev_rows = list(csv.DictReader(handle))
        dev_rows[0]["inchikey_27"] = first_gt["inchikey_27"]
        dev_rows[0]["inchikey_14"] = first_gt["inchikey_14"]
        with dev_t5.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(dev_rows[0].keys()), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(dev_rows)
    elif mode == "hit_count_mismatch":
        gt_t1 = root / "private_gt" / "t1_mmp8" / "ground_truth.csv"
        with gt_t1.open("r", encoding="utf-8", newline="") as handle:
            gt_rows = list(csv.DictReader(handle))
        gt_rows[-1]["is_hit"] = "True"
        with gt_t1.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(gt_rows[0].keys()), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(gt_rows)

    # Re-sign manifests for semantic leak checks so verification hits the leak rule directly.
    proc_rels = [
        p.relative_to(root / "processed").as_posix()
        for p in (root / "processed").rglob("*.csv")
    ]
    priv_rels = [
        p.relative_to(root / "private_gt").as_posix()
        for p in (root / "private_gt").rglob("*")
        if p.is_file() and p.name != "stage1_private_manifest.json"
    ]
    write_artifact_manifest(
        root / "processed",
        proc_rels,
        manifest_filename="stage1_processed_manifest.json",
    )
    write_artifact_manifest(
        root / "private_gt",
        priv_rels,
        manifest_filename="stage1_private_manifest.json",
        metadata={
            "dev_train_3759": {
                "scope": "t5_early_exact_measured_dev_split",
                "row_count": 2,
                "early_censored_records_count": 48,
                "share_of_early_assayed_total": 2 / 50,
            }
        },
    )
    with pytest.raises(ValueError, match=expected_match):
        verify_stage1_isolation(root, cfg)


def test_leak_scanner_boundaries_and_smiles_exemption() -> None:
    # Legitimate standardized SMILES cell passes even when a series token resembles SMILES.
    clean_csv = "cand_id,smiles\nT1_R1_0001,CCCCO\n"
    _scan_public_csv_for_leaks(clean_csv, {"C1"}, {"CCCC"}, {"CCCCO"}, "pool.csv")

    # Short raw IDs, underscore-prefixed series, and multi-word series are caught cleanly.
    with pytest.raises(ValueError, match="Raw identifier"):
        _scan_public_csv_for_leaks("cand_id,smiles\nC1,CCO\n", {"C1"}, set(), {"CCO"}, "p.csv")
    with pytest.raises(ValueError, match="Official series label"):
        _scan_public_csv_for_leaks(
            "cand_id,smiles\nT1_SeriesAlpha,CCO\n", set(), {"SeriesAlpha"}, {"CCO"}, "p.csv"
        )
    with pytest.raises(ValueError, match="Official series label"):
        _scan_public_csv_for_leaks(
            "cand_id,smiles\nT1_R1_0001,note Series A\n", set(), {"Series A"}, {"CCO"}, "p.csv"
        )
    with pytest.raises(ValueError, match="Official series label"):
        _scan_public_manifest_for_leaks(
            json.dumps({"files": [{"rel_path": "t1/Series A.csv"}]}),
            set(),
            {"Series A"},
            "manifest.json",
        )


def test_structural_partition_symmetrizes_consistently() -> None:
    sim_asym = [
        [1.0, 1.0, 0.2, 0.0],
        [0.8, 1.0, 0.0, 0.2],
        [0.0, 0.2, 1.0, 0.8],
        [0.2, 0.0, 1.0, 1.0],
    ]
    sim_sym = [
        [1.0, 0.9, 0.1, 0.1],
        [0.9, 1.0, 0.1, 0.1],
        [0.1, 0.1, 1.0, 0.9],
        [0.1, 0.1, 0.9, 1.0],
    ]
    labels = ["A", "A", "B", "B"]
    res_asym = summarize_structural_partition(labels, sim_asym, min_series_size=2)
    res_sym = summarize_structural_partition(labels, sim_sym, min_series_size=2)
    assert res_asym == res_sym
    assert res_asym["silhouette_score"] == pytest.approx(compute_mean_silhouette(labels, sim_asym))


def test_compute_mean_silhouette_exact_and_edge_cases() -> None:
    # Clean 2-cluster partition (N=4): intra dist 0.1, inter dist 0.9 -> s(i) = 8/9.
    sim_two = [
        [1.0, 0.9, 0.1, 0.1],
        [0.9, 1.0, 0.1, 0.1],
        [0.1, 0.1, 1.0, 0.9],
        [0.1, 0.1, 0.9, 1.0],
    ]
    lbl_two = ["A", "A", "B", "B"]
    assert compute_mean_silhouette(lbl_two, sim_two) == pytest.approx(8.0 / 9.0)

    # Clean 3-pair partition (N=6) vs merging two pairs degrades Silhouette (8/9 -> 40/81).
    sim_three = [
        [1.0 if i == j else (0.9 if i // 2 == j // 2 else 0.1) for j in range(6)]
        for i in range(6)
    ]
    lbl_three = ["A", "A", "B", "B", "C", "C"]
    lbl_merged = ["AB", "AB", "AB", "AB", "C", "C"]
    s_three = compute_mean_silhouette(lbl_three, sim_three)
    s_merged = compute_mean_silhouette(lbl_merged, sim_three)
    assert s_three == pytest.approx(8.0 / 9.0)
    assert s_merged == pytest.approx(40.0 / 81.0)
    assert s_merged < s_three

    # Singleton contributes 0.0: (4 * (8/9) + 0) / 5 = 32/45.
    sim_sing = [
        [1.0 if i == j else (0.9 if (i < 4 and j < 4 and i // 2 == j // 2) else 0.1)
         for j in range(5)]
        for i in range(5)
    ]
    lbl_sing = ["A", "A", "B", "B", "S"]
    assert compute_mean_silhouette(lbl_sing, sim_sing) == pytest.approx(32.0 / 45.0)

    # Identical points yield zero denominator -> 0.0.
    sim_ident = [[1.0] * 4 for _ in range(4)]
    assert compute_mean_silhouette(["A", "A", "B", "B"], sim_ident) == pytest.approx(0.0)

    # Asymmetric input is symmetrized before scoring.
    sim_asym = [
        [1.0, 1.0, 0.2, 0.0],
        [0.8, 1.0, 0.0, 0.2],
        [0.0, 0.2, 1.0, 0.8],
        [0.2, 0.0, 1.0, 1.0],
    ]
    assert compute_mean_silhouette(lbl_two, sim_asym) == pytest.approx(8.0 / 9.0)

    # Degenerate partitions return -1.0.
    assert compute_mean_silhouette(["A"], [[1.0]]) == -1.0
    assert compute_mean_silhouette(["A", "A", "A", "A"], sim_two) == -1.0
    assert compute_mean_silhouette(["A", "B", "C", "D"], sim_two) == -1.0

    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.metrics import silhouette_score

        for labels, sim in (
            (lbl_two, sim_two),
            (lbl_three, sim_three),
            (lbl_merged, sim_three),
            (lbl_sing, sim_sing),
            (lbl_two, sim_asym),
        ):
            dist = prepare_distance_matrix(sim)
            expected = float(silhouette_score(dist, labels, metric="precomputed"))
            assert compute_mean_silhouette(labels, sim) == pytest.approx(expected, abs=1e-9)


def test_clustering_metrics_and_label_free_selection_invariance() -> None:
    for removed in (
        "BUTINA_CUTOFFS",
        "AGGLOM_CUTOFFS",
        "PRIMARY_CLUSTERING_PREFIX",
        "GUARDRAIL_MAX_SINGLETON_FRACTION",
        "GUARDRAIL_MIN_SIZE15_COVERAGE",
        "GUARDRAIL_MIN_SIZE15_CLUSTERS",
        "GUARDRAIL_MAX_LARGEST_FRACTION",
    ):
        assert not hasattr(clustering_mod, removed)
    y_true = ["A", "A", "A", "B", "B", "B"]
    assert compute_ari(y_true, ["X", "X", "X", "Y", "Y", "Y"]) == pytest.approx(1.0)
    ext = compute_nmi_and_v_measure(y_true, ["X", "X", "X", "Y", "Y", "Y"])
    assert ext["nmi"] == pytest.approx(1.0)
    assert ext["v_measure"] == pytest.approx(1.0)

    sim = [
        [1.0, 0.9, 0.2, 0.7],
        [0.9, 1.0, 0.2, 0.2],
        [0.2, 0.2, 1.0, 0.2],
        [0.7, 0.2, 0.2, 1.0],
    ]
    st = summarize_structural_partition(
        ["C1", "C1", "C2", "C3"],
        sim,
        min_series_size=2,
    )
    assert "silhouette_score" in st
    assert st["silhouette_score"] == pytest.approx(
        compute_mean_silhouette(["C1", "C1", "C2", "C3"], sim)
    )
    assert st["singleton_count"] == 2
    assert st["largest_cluster_size"] == 2
    assert st["largest_cluster_fraction"] == pytest.approx(0.5)
    assert st["inter_leakage_rates"]["0.60"] == pytest.approx(0.5)

    collapsed = {
        "silhouette_score": 0.95,
        "size_ge_15_cluster_count": 1,
        "size_ge_15_coverage": 1.0,
        "largest_cluster_fraction": 0.95,
        "singleton_fraction": 0.0,
        "inter_leakage_rates": {"0.50": 0.0, "0.60": 0.0, "0.70": 0.0},
        "nn_inversion_rate": 0.0,
    }
    admissible_lo = {
        "silhouette_score": 0.24,
        "size_ge_15_cluster_count": 6,
        "size_ge_15_coverage": 0.90,
        "largest_cluster_fraction": 0.45,
        "singleton_fraction": 0.02,
        "inter_leakage_rates": {"0.50": 0.20, "0.60": 0.08, "0.70": 0.01},
        "nn_inversion_rate": 0.02,
    }
    admissible_hi = {
        "silhouette_score": 0.31,
        "size_ge_15_cluster_count": 8,
        "size_ge_15_coverage": 0.78,
        "largest_cluster_fraction": 0.26,
        "singleton_fraction": 0.12,
        "inter_leakage_rates": {"0.50": 0.30, "0.60": 0.10, "0.70": 0.02},
        "nn_inversion_rate": 0.08,
    }
    summaries = {
        "agg_avg_mega_collapsed": collapsed,
        "agg_avg_coarse_lo_sil": admissible_lo,
        "agg_avg_balanced_hi_sil": admissible_hi,
        "agg_comp_d55": {**admissible_hi, "silhouette_score": 0.99},
    }
    sel = select_primary_clustering(
        summaries,
        candidate_prefix="agg_avg_",
        guardrails=_TEST_GUARDRAILS,
    )
    assert sel["candidate_prefix"] == "agg_avg_"
    assert sel["candidate_count"] == 3
    assert sel["selected_method"] == "agg_avg_balanced_hi_sil"
    assert sel["selected_silhouette"] == pytest.approx(0.31)
    assert sel["admissible_count"] == 2
    assert sel["selection_mode"] == "admissible_best"
    assert all(row["method"].startswith("agg_avg_") for row in sel["ranking"])

    with pytest.raises(ValueError, match="candidate_prefix"):
        select_primary_clustering(
            summaries,
            candidate_prefix="missing_",
            guardrails=_TEST_GUARDRAILS,
        )

    with pytest.raises(KeyError, match="guardrail"):
        select_primary_clustering(
            summaries,
            candidate_prefix="agg_avg_",
            guardrails={"max_singleton_fraction": 0.25},
        )

    # Deterministic fallback ranks by guardrails passed, then Silhouette, then name.
    fb = select_primary_clustering(
        {
            "agg_avg_mega_collapsed": collapsed,
            "agg_avg_partial_hi": {
                **admissible_hi,
                "size_ge_15_cluster_count": 4,
                "silhouette_score": 0.42,
            },
            "agg_avg_partial_lo": {
                **admissible_lo,
                "size_ge_15_cluster_count": 4,
                "silhouette_score": 0.15,
            },
        },
        candidate_prefix="agg_avg_",
        guardrails=_TEST_GUARDRAILS,
    )
    assert fb["selection_mode"] == "guardrail_fallback"
    assert fb["selected_method"] == "agg_avg_partial_hi"

    # Config-driven guardrails actively control admissibility at runtime.
    custom = select_primary_clustering(
        summaries,
        candidate_prefix="agg_avg_",
        guardrails={**_TEST_GUARDRAILS, "min_size_ge_15_cluster_count": 99},
    )
    assert custom["admissible_count"] == 0
    assert custom["guardrail_thresholds"]["min_size_ge_15_cluster_count"] == 99

    # Flipping hit labels leaves selection untouched while updating post-hoc hit summary.
    labels = ["G1"] * 15 + ["G2"] * 15
    hits_a = [True] * 6 + [False] * 9 + [False] * 15
    hits_b = [not flag for flag in hits_a]
    dist_a = summarize_cluster_hit_distribution(labels, hits_a)
    dist_b = summarize_cluster_hit_distribution(labels, hits_b)
    assert dist_a["within_series_gate_cluster_count"] == 1
    assert dist_a["zero_hit_large_cluster_count"] == 1
    assert dist_b["within_series_gate_cluster_count"] == 2
    assert sel == select_primary_clustering(
        summaries,
        candidate_prefix="agg_avg_",
        guardrails=_TEST_GUARDRAILS,
    )


def test_run_stage1_build_cli_end_to_end_fake_chemistry(tmp_path: Path) -> None:
    script_path = get_repo_root() / "scripts" / "run_stage1_build.py"
    spec = importlib.util.spec_from_file_location("run_stage1_build", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw = tmp_path / "AssayLoop_Data" / "raw"
    for d in ("t1_mmp8", "t2_fxa", "t5_openadmet_hlm"):
        (raw / d).mkdir(parents=True)
    (raw / "t1_mmp8" / "data.csv").write_text(
        "DATE,CPD_ID,SERIES_ID,SMILES,pIC50\n"
        + "\n".join(
            f"2001-01-{i + 1:02d},C{i},{'SerA' if i < 6 else 'SerB'},C{i},"
            f"{'9.0' if i < 2 else '5.0'}"
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    (raw / "t2_fxa" / "data.csv").write_text(
        "DATE,CPD_ID,SERIES_ID,SMILES,pKi\n"
        + "\n".join(
            f"2002-01-{i + 1:02d},F{i},{'FamA' if i < 6 else 'FamB'},F{i},"
            f"{'9.1' if i < 2 else '5.1'}"
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_train.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\n"
        "E-0001001,TR1,15.0\n"
        "E-0001002,TR2,0.0\n",
        encoding="utf-8",
    )
    t5_test_lines = ["Molecule Name,SMILES,HLM CLint"]
    t5_raw_lines = [
        "Molecule Name,SMILES,HLM CLint",
        "E-0001001,TR1,15",
        "E-0001002,TR2,0",
    ]
    for i in range(12):
        mid = f"E-00210{i:02d}"
        smi = f"TE{i}"
        if i == 0:
            t5_test_lines.append(f"{mid},{smi},0.0")
            t5_raw_lines.append(f"{mid},{smi},0")
        elif i == 1:
            t5_test_lines.append(f"{mid},{smi},")
            t5_raw_lines.append(f"{mid},{smi},< 4.5")
        elif i == 2:
            t5_test_lines.append(f"{mid},{smi},")
            t5_raw_lines.append(f"{mid},{smi},> 252.5")
        else:
            t5_test_lines.append(f"{mid},{smi},20.0")
            t5_raw_lines.append(f"{mid},{smi},20")
    (raw / "t5_openadmet_hlm" / "expansion_data_test.csv").write_text(
        "\n".join(t5_test_lines) + "\n", encoding="utf-8"
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_raw.csv").write_text(
        "\n".join(t5_raw_lines) + "\n", encoding="utf-8"
    )
    cfg = tmp_path / "tasks.yaml"
    cfg.write_text(
        json.dumps(
            {
                "protocol": {
                    "rounds": 5,
                    "batch_size": 8,
                    "total_budget": 40,
                    "repeat_seeds": [
                        {"repeat_id": 1, "seed": 101},
                        {"repeat_id": 2, "seed": 202},
                        {"repeat_id": 3, "seed": 303},
                    ],
                },
                "clustering": {
                    "primary_family": "agg_avg_",
                    "butina_cutoffs": [0.30, 0.40, 0.50, 0.60, 0.65],
                    "agglom_cutoffs": [0.55, 0.60, 0.65, 0.70, 0.75],
                    "guardrails": _TEST_GUARDRAILS,
                },
                "tasks": {
                    "t1_mmp8": {
                        "code": "T1",
                        "cand_id_prefix": "T1",
                        "domain": "potency",
                        "raw_files": {"main": "t1_mmp8/data.csv"},
                        "columns": {
                            "id": "CPD_ID",
                            "smiles": "SMILES",
                            "target": "pIC50",
                            "date": "DATE",
                            "official_series": "SERIES_ID",
                        },
                        "optimization": {"hit_threshold": 8.5, "threshold_operator": ">="},
                        "expected_raw_rows": 12,
                        "expected_pool_size": 12,
                        "expected_hits": 2,
                    },
                    "t2_fxa": {
                        "code": "T2",
                        "cand_id_prefix": "T2",
                        "domain": "potency",
                        "raw_files": {"main": "t2_fxa/data.csv"},
                        "columns": {
                            "id": "CPD_ID",
                            "smiles": "SMILES",
                            "target": "pKi",
                            "date": "DATE",
                            "official_series": "SERIES_ID",
                        },
                        "optimization": {"hit_threshold": 8.5, "threshold_operator": ">="},
                        "expected_raw_rows": 12,
                        "expected_pool_size": 12,
                        "expected_hits": 2,
                    },
                    "t5_openadmet_hlm": {
                        "code": "T5",
                        "cand_id_prefix": "T5",
                        "domain": "admet_metabolism",
                        "raw_files": {
                            "train": "t5_openadmet_hlm/expansion_data_train.csv",
                            "test": "t5_openadmet_hlm/expansion_data_test.csv",
                            "raw_with_modifiers": "t5_openadmet_hlm/expansion_data_raw.csv",
                        },
                        "columns": {
                            "id": "Molecule Name",
                            "smiles": "SMILES",
                            "target": "HLM CLint",
                        },
                        "optimization": {"hit_threshold": 4.5, "threshold_operator": "<="},
                        "primary_clustering_family": "agg_avg_",
                        "expected_non_null_rows": {"train": 2, "test": 10},
                        "expected_censored_test_rows": 2,
                        "expected_early_censored_train_rows": 48,
                        "expected_pool_size": 12,
                        "expected_hits": 2,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    all_tokens = [
        *[f"C{i}" for i in range(12)],
        *[f"F{i}" for i in range(12)],
        "TR1",
        "TR2",
        *[f"TE{i}" for i in range(12)],
    ]
    key_map = {tok: _fake_key(idx) for idx, tok in enumerate(all_tokens)}

    def fake_std(smi: str | None) -> StandardizedMol:
        ik27, ik14, b2, b3 = key_map[str(smi)]
        return StandardizedMol(
            record_outcome="valid_organic",
            standardized_smiles=str(smi),
            inchikey_27=ik27,
            inchikey_14=ik14,
            inchikey_block2=b2,
            inchikey_block3=b3,
            standard_inchi="InChI=1S/C2H6O",
            stereo_profile=StereoProfile(0, 0, 0, 0, 0, 0, 0),
            num_raw_fragments=1,
            num_parent_fragments=1,
            is_organic=True,
        )

    def fake_sim(items: list[tuple[str, str]]) -> tuple[list[str], list[list[float]]]:
        ordered = sorted(items, key=lambda pair: pair[0])
        n_items = len(ordered)
        mat = [
            [1.0 if i == j else (0.8 if i // 2 == j // 2 else 0.1) for j in range(n_items)]
            for i in range(n_items)
        ]
        return [pair[0] for pair in ordered], mat

    def fake_grid(
        items: list[tuple[str, str, str]],
        sim_matrix: list[list[float]],
        *,
        butina_cutoffs: tuple[float, ...],
        agglom_cutoffs: tuple[float, ...],
    ) -> tuple[list[str], list[list[float]], dict[str, dict[str, str]]]:
        assert butina_cutoffs == (0.30, 0.40, 0.50, 0.60, 0.65)
        assert agglom_cutoffs == (0.55, 0.60, 0.65, 0.70, 0.75)
        ordered = sorted(items, key=lambda triple: triple[0])
        keys = [t[0] for t in ordered]
        cmap = {k: f"CL_{idx // 2}" for idx, k in enumerate(keys)}
        return keys, sim_matrix, {
            "agg_avg_d60": cmap,
            "agg_avg_d70": cmap,
            "agg_comp_d55": cmap,
        }

    def fake_cross_nn(
        query_items: list[tuple[str, str]],
        ref_items: list[tuple[str, str]],
    ) -> dict[str, float]:
        assert len(ref_items) == 2
        return {ik27: 0.42 for ik27, _ in query_items}

    out = mod.run_stage1_build(
        data_root=tmp_path / "AssayLoop_Data",
        verify_manifest=False,
        tasks_config_path=cfg,
        standardizer_fn=fake_std,
        sim_matrix_fn=fake_sim,
        clustering_grid_fn=fake_grid,
        cross_nn_fn=fake_cross_nn,
    )
    assert out["report"]["schema_version"] == 2
    assert out["report"]["clustering_config"]["agglom_cutoffs"] == [0.55, 0.60, 0.65, 0.70, 0.75]
    assert out["report"]["isolation_verification"]["status"] == "PASSED"
    assert "blind_selection" in out["report"]["t1_clustering"]
    assert "official_structural" in out["report"]["t1_clustering"]
    assert "blind_selection" in out["report"]["t2_clustering"]
    assert "official_structural" in out["report"]["t2_clustering"]
    assert "selected_silhouette" in out["report"]["t5_selection"]
    assert out["report"]["t5_selection"]["candidate_prefix"] == "agg_avg_"
    assert out["json_path"].is_file()
    assert out["md_path"].is_file()
    assert out["verification_path"].is_file()
    md = out["md_path"].read_text(encoding="utf-8")
    assert "## Executive Summary" in md and "Hits (<=4.5)" in md
    assert "all_test_12" in md and "pre_E-0021088" in md
    assert "N = 2" in md and "0/0" in md
    assert "Silhouette" in md and "dev_train_3759.csv" not in md
    assert "plateau" not in md and "post-hoc anchored" not in md
    assert "Section 3A" in md and "Section 3B" in md and "Castellanos" in md
    assert "d=0.55-0.75" in md and "d=0.45-0.75" not in md

    # Confirm primary_clustering_family and hit_threshold in YAML drive runtime output.
    cfg_comp = tmp_path / "tasks_comp.yaml"
    cfg_payload = json.loads(cfg.read_text(encoding="utf-8"))
    cfg_payload["tasks"]["t5_openadmet_hlm"]["primary_clustering_family"] = "agg_comp_"
    cfg_payload["tasks"]["t5_openadmet_hlm"]["optimization"]["hit_threshold"] = 8.6
    cfg_comp.write_text(json.dumps(cfg_payload), encoding="utf-8")
    out_comp = mod.run_stage1_build(
        data_root=tmp_path / "AssayLoop_Data",
        verify_manifest=False,
        tasks_config_path=cfg_comp,
        standardizer_fn=fake_std,
        sim_matrix_fn=fake_sim,
        clustering_grid_fn=fake_grid,
        cross_nn_fn=fake_cross_nn,
    )
    assert out_comp["report"]["t5_selection"]["candidate_prefix"] == "agg_comp_"
    assert out_comp["report"]["t5_selection"]["selected_method"] == "agg_comp_d55"
    md_comp = out_comp["md_path"].read_text(encoding="utf-8")
    assert "Hits (<=8.6)" in md_comp and "hits_le_8.6" in md_comp

    # Missing required clustering block raises KeyError with zero silent fallback.
    cfg_no_cl = tmp_path / "tasks_no_clustering.yaml"
    cfg_no_cl_payload = json.loads(cfg.read_text(encoding="utf-8"))
    del cfg_no_cl_payload["clustering"]
    cfg_no_cl.write_text(json.dumps(cfg_no_cl_payload), encoding="utf-8")
    with pytest.raises(KeyError, match="clustering"):
        mod.run_stage1_build(
            data_root=tmp_path / "AssayLoop_Data",
            verify_manifest=False,
            tasks_config_path=cfg_no_cl,
            standardizer_fn=fake_std,
            sim_matrix_fn=fake_sim,
            clustering_grid_fn=fake_grid,
            cross_nn_fn=fake_cross_nn,
        )


def test_rdkit_scipy_safeguards_squareform_murcko_and_order_invariance() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("scipy")
    pytest.importorskip("numpy")
    sklearn_metrics = pytest.importorskip("sklearn.metrics")

    # Discriminating N=4 matrix where lower- vs upper-triangular flattened order diverges.
    keys = [f"K{i}" for i in range(4)]
    sim_n4 = [
        [1.0, 0.1, 0.1, 0.9],
        [0.1, 1.0, 0.1, 0.1],
        [0.1, 0.1, 1.0, 0.1],
        [0.9, 0.1, 0.1, 1.0],
    ]
    but_n4 = cluster_butina(keys, sim_n4, dist_cutoff=0.25)
    agg_n4 = cluster_agglomerative_tanimoto(
        keys, sim_n4, dist_cutoff=0.25, linkage_method="average"
    )
    assert but_n4["K0"] == but_n4["K3"]
    assert len({but_n4["K0"], but_n4["K1"], but_n4["K2"]}) == 3
    assert agg_n4["K0"] == agg_n4["K3"]
    assert len({agg_n4["K0"], agg_n4["K1"], agg_n4["K2"]}) == 3

    # Stereochemistry-stripped Murcko scaffolds and unique ACYCLIC_<ik14> tags.
    items = [
        ("CYC_R_KEY_0001-AAAAAAAAAB-N", "CYC_R_KEY_0001", "C[C@H](N)c1ccccc1"),
        ("CYC_S_KEY_0001-BBBBBBBBBB-N", "CYC_R_KEY_0001", "C[C@@H](N)c1ccccc1"),
        ("ACYC_A_KEY0002-UHFFFAOYSA-N", "ACYC_A_KEY0002", "CCO"),
        ("ACYC_B_KEY0003-UHFFFAOYSA-N", "ACYC_B_KEY0003", "CCCCO"),
    ]
    exact_m, gen_m = cluster_murcko_scaffolds(items)
    assert exact_m[items[0][0]] == exact_m[items[1][0]]
    assert gen_m[items[0][0]] == gen_m[items[1][0]]
    assert exact_m[items[2][0]] == "ACYCLIC_ACYC_A_KEY0002"
    assert exact_m[items[3][0]] == "ACYCLIC_ACYC_B_KEY0003"
    assert exact_m[items[2][0]] != exact_m[items[3][0]]

    # Order invariance across Murcko, Butina, and Agglomerative clustering.
    rev_items = list(reversed(items))
    exact_rev, gen_rev = cluster_murcko_scaffolds(rev_items)
    assert exact_m == exact_rev and gen_m == gen_rev

    pairs_a = [(k, s) for k, _, s in items]
    pairs_b = list(reversed(pairs_a))
    ka, sim_a = compute_morgan_tanimoto_matrix(pairs_a)
    kb, sim_b = compute_morgan_tanimoto_matrix(pairs_b)
    assert ka == kb
    assert cluster_butina(ka, sim_a, dist_cutoff=0.40) == cluster_butina(
        kb, sim_b, dist_cutoff=0.40
    )
    assert cluster_agglomerative_tanimoto(
        ka, sim_a, dist_cutoff=0.60, linkage_method="complete"
    ) == cluster_agglomerative_tanimoto(
        kb, sim_b, dist_cutoff=0.60, linkage_method="complete"
    )

    cross = compute_cross_set_nn_similarity(
        [("Q1", "C[C@H](N)c1ccccc1")],
        [("R1", "C[C@@H](N)c1ccccc1"), ("R2", "CCO")],
    )
    assert cross["Q1"] == pytest.approx(1.0)

    # Cross-check exact Silhouette parity with scikit-learn on real Morgan Tanimoto distances.
    pair_labels = ["aromatic" if k.startswith("CYC_") else "aliphatic" for k in ka]
    sk_sil = float(
        sklearn_metrics.silhouette_score(
            prepare_distance_matrix(sim_a),
            pair_labels,
            metric="precomputed",
        )
    )
    assert compute_mean_silhouette(pair_labels, sim_a) == pytest.approx(sk_sil, abs=1e-9)
