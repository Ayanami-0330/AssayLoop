"""Stage 1 Part 2 CLI: isolated pools, label-free clustering, and zero-leakage verification."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from assayloop import __version__, load_data_paths, load_pilot_tasks
from assayloop.data import (
    DEFAULT_T5_REGIME_CUTOFF_ID,
    StandardizedMol,
    StandardizedRecord,
    audit_cross_split_overlap,
    audit_split_records,
    compute_ari,
    compute_cross_set_nn_similarity,
    compute_morgan_tanimoto_matrix,
    compute_nmi_and_v_measure,
    curate_records,
    load_potency_task_rows,
    load_t5_task_rows,
    render_stage1_clustering_markdown,
    run_clustering_method_grid,
    select_primary_clustering,
    standardize_smiles_chembl,
    summarize_cluster_hit_distribution,
    summarize_similarity_quantiles,
    summarize_structural_partition,
    verify_stage1_isolation,
    write_artifact_manifest,
    write_t5_dev_train_table,
    write_task_isolated_artifacts,
)
from assayloop.data.chemistry import ThresholdOperator
from assayloop.utils.common import package_version, parse_numeric_id
from assayloop.utils.hashing import verify_data_manifest

_TRACKED_PACKAGES = (
    ("rdkit", "rdkit"),
    ("chembl_structure_pipeline", "chembl-structure-pipeline"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("pyyaml", "PyYAML"),
)


def _assert_clean_split(audit_report: dict[str, Any], split_name: str, expected_n: int) -> None:
    l1 = audit_report["layer1_records"]
    l2 = audit_report["layer2_entities"]
    if l1["total_records"] != expected_n:
        raise ValueError(f"{split_name} expected {expected_n} rows, got {l1['total_records']}.")
    if l1["invalid_smiles"] or l1["chembl_excluded"] or l1["exact_duplicate_27"]:
        raise ValueError(f"{split_name} contains invalid, excluded, or duplicate 27-char rows.")
    if not (l1["conserved"] and l2["conserved"]):
        raise ValueError(f"{split_name} failed two-layer ledger conservation.")


def _ordered_clustering_items(
    records: Sequence[StandardizedRecord],
) -> tuple[list[StandardizedRecord], list[tuple[str, str, str]], list[tuple[str, str]]]:
    ordered = sorted(records, key=lambda rec: rec.inchikey_27 or "")
    triples = [
        (rec.inchikey_27 or "", rec.inchikey_14 or "", rec.mol.standardized_smiles or "")
        for rec in ordered
    ]
    pairs = [(rec.inchikey_27 or "", rec.mol.standardized_smiles or "") for rec in ordered]
    return ordered, triples, pairs


def _compact_structural(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: val
        for key, val in summary.items()
        if key not in {"per_item_nn_intra", "per_item_nn_inter"}
    }


def _evaluate_task_clustering(
    ordered_recs: Sequence[StandardizedRecord],
    canon_keys: Sequence[str],
    canon_sim: Sequence[Sequence[float]],
    method_maps: dict[str, dict[str, str]],
    *,
    evaluate_against_official: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    full_struct: dict[str, dict[str, Any]] = {}
    compact_struct: dict[str, dict[str, Any]] = {}
    calibration: dict[str, dict[str, float]] = {}
    official_labels = [rec.series_id or "" for rec in ordered_recs]
    for method, cmap in sorted(method_maps.items()):
        pred_labels = [cmap[ik27] for ik27 in canon_keys]
        st = summarize_structural_partition(pred_labels, canon_sim)
        full_struct[method] = st
        compact_struct[method] = _compact_structural(st)
        if evaluate_against_official:
            ari = compute_ari(official_labels, pred_labels)
            ext = compute_nmi_and_v_measure(official_labels, pred_labels)
            calibration[method] = {"ari": ari, **ext}
    return compact_struct, calibration, full_struct


def _item_nn_dicts(
    canon_keys: Sequence[str],
    structural_summary: dict[str, Any],
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    intra = dict(zip(canon_keys, structural_summary["per_item_nn_intra"]))
    inter = dict(zip(canon_keys, structural_summary["per_item_nn_inter"]))
    return intra, inter


def _build_t5_ood_summary(
    ordered_test: Sequence[StandardizedRecord],
    cross_nn: dict[str, float],
    hit_threshold: float,
    threshold_op: ThresholdOperator,
    cutoff_id: str = DEFAULT_T5_REGIME_CUTOFF_ID,
) -> dict[str, Any]:
    cutoff_num = parse_numeric_id(cutoff_id)
    all_vals = [cross_nn[r.inchikey_27 or ""] for r in ordered_test]
    pre_vals = [
        cross_nn[r.inchikey_27 or ""]
        for r in ordered_test
        if parse_numeric_id(r.record_id) <= cutoff_num
    ]
    post_vals = [
        cross_nn[r.inchikey_27 or ""]
        for r in ordered_test
        if parse_numeric_id(r.record_id) > cutoff_num
    ]
    hit_vals = [
        cross_nn[r.inchikey_27 or ""]
        for r in ordered_test
        if r.measurement.evaluate_hit(hit_threshold, threshold_op) == "hit"
    ]
    non_hit_vals = [
        cross_nn[r.inchikey_27 or ""]
        for r in ordered_test
        if r.measurement.evaluate_hit(hit_threshold, threshold_op) == "non_hit"
    ]
    return {
        "cutoff_id": cutoff_id,
        "overall": summarize_similarity_quantiles(all_vals),
        "pre_cutoff": summarize_similarity_quantiles(pre_vals),
        "post_cutoff": summarize_similarity_quantiles(post_vals),
        "hits": summarize_similarity_quantiles(hit_vals),
        "non_hits": summarize_similarity_quantiles(non_hit_vals),
    }


def _verify_raw_manifest(raw_dir: Path, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return {"status": "SKIPPED", "verified_count": 0, "total_count": 0}
    checks = verify_data_manifest(raw_dir)
    ok = sum(1 for c in checks if c.status == "OK")
    if ok != len(checks):
        raise RuntimeError("Raw dataset manifest verification failed.")
    return {"status": "PASSED", "verified_count": ok, "total_count": len(checks)}


def _curate_and_validate_splits(
    raw_dir: Path,
    tasks: dict[str, Any],
    standardizer_fn: Callable[[str | None], StandardizedMol],
) -> dict[str, Any]:
    t1_cfg, t2_cfg, t5_cfg = tasks["t1_mmp8"], tasks["t2_fxa"], tasks["t5_openadmet_hlm"]
    t1_recs = curate_records(
        load_potency_task_rows(raw_dir, t1_cfg, "t1_mmp8"), standardizer_fn=standardizer_fn
    )
    t2_recs = curate_records(
        load_potency_task_rows(raw_dir, t2_cfg, "t2_fxa"), standardizer_fn=standardizer_fn
    )
    t5_tr_rows, t5_te_rows, _, _, _ = load_t5_task_rows(raw_dir, t5_cfg)
    t5_tr_recs = curate_records(t5_tr_rows, standardizer_fn=standardizer_fn)
    t5_te_recs = curate_records(t5_te_rows, standardizer_fn=standardizer_fn)

    t1_rep, _ = audit_split_records(
        t1_recs,
        split_name="t1_mmp8",
        hit_threshold=float(t1_cfg["optimization"]["hit_threshold"]),
        threshold_operator=t1_cfg["optimization"]["threshold_operator"],
    )
    t2_rep, _ = audit_split_records(
        t2_recs,
        split_name="t2_fxa",
        hit_threshold=float(t2_cfg["optimization"]["hit_threshold"]),
        threshold_operator=t2_cfg["optimization"]["threshold_operator"],
    )
    t5_tr_rep, t5_tr_ent = audit_split_records(t5_tr_recs, split_name="t5_train")
    t5_te_rep, t5_te_ent = audit_split_records(t5_te_recs, split_name="t5_test_full")

    _assert_clean_split(t1_rep, "t1_mmp8", int(t1_cfg["expected_pool_size"]))
    _assert_clean_split(t2_rep, "t2_fxa", int(t2_cfg["expected_pool_size"]))
    _assert_clean_split(t5_tr_rep, "t5_train", int(t5_cfg["expected_non_null_rows"]["train"]))
    _assert_clean_split(t5_te_rep, "t5_test_full", int(t5_cfg["expected_pool_size"]))

    overlap = audit_cross_split_overlap(t5_tr_ent, t5_te_ent)
    if overlap["exact_27_overlap_count"] or overlap["shared_14_skeleton_count"]:
        raise RuntimeError(f"Unexpected T5 cross-split overlap: {overlap}")
    return {
        "t1": (t1_recs, t1_rep),
        "t2": (t2_recs, t2_rep),
        "t5_train": (t5_tr_recs, t5_tr_rep),
        "t5_test": (t5_te_recs, t5_te_rep),
    }


def _extract_clustering_config(tasks_cfg: dict[str, Any]) -> dict[str, Any]:
    cl_cfg = tasks_cfg["clustering"]
    return {
        "primary_family": str(cl_cfg["primary_family"]),
        "butina_cutoffs": [float(v) for v in cl_cfg["butina_cutoffs"]],
        "agglom_cutoffs": [float(v) for v in cl_cfg["agglom_cutoffs"]],
        "guardrails": dict(cl_cfg["guardrails"]),
    }


def _invoke_clustering_grid(
    clustering_grid_fn: Callable[..., Any],
    triples: list[tuple[str, str, str]],
    sim_matrix: list[list[float]],
    clustering_cfg: dict[str, Any],
) -> tuple[list[str], list[list[float]], dict[str, dict[str, str]]]:
    return clustering_grid_fn(
        triples,
        sim_matrix,
        butina_cutoffs=tuple(clustering_cfg["butina_cutoffs"]),
        agglom_cutoffs=tuple(clustering_cfg["agglom_cutoffs"]),
    )


def _run_all_task_clustering(
    splits: dict[str, Any],
    tasks_cfg: dict[str, Any],
    sim_matrix_fn: Callable[..., tuple[list[str], list[list[float]]]],
    clustering_grid_fn: Callable[..., Any],
    cross_nn_fn: Callable[..., dict[str, float]],
) -> dict[str, Any]:
    t5_cfg = tasks_cfg["tasks"]["t5_openadmet_hlm"]
    cl_cfg = _extract_clustering_config(tasks_cfg)
    default_family = cl_cfg["primary_family"]
    t5_family = str(t5_cfg["primary_clustering_family"])
    guardrails = cl_cfg["guardrails"]

    t1_ord, t1_tri, t1_pairs = _ordered_clustering_items(splits["t1"][0])
    t2_ord, t2_tri, t2_pairs = _ordered_clustering_items(splits["t2"][0])
    t5_ord, t5_tri, t5_pairs = _ordered_clustering_items(splits["t5_test"][0])
    _, _, t5_tr_pairs = _ordered_clustering_items(splits["t5_train"][0])

    _, t1_sim = sim_matrix_fn(t1_pairs)
    _, t2_sim = sim_matrix_fn(t2_pairs)
    _, t5_sim = sim_matrix_fn(t5_pairs)

    t1_keys, t1_csim, t1_methods = _invoke_clustering_grid(
        clustering_grid_fn, t1_tri, t1_sim, cl_cfg
    )
    t2_keys, t2_csim, t2_methods = _invoke_clustering_grid(
        clustering_grid_fn, t2_tri, t2_sim, cl_cfg
    )
    t5_keys, t5_csim, t5_methods = _invoke_clustering_grid(
        clustering_grid_fn, t5_tri, t5_sim, cl_cfg
    )

    t1_struct, t1_cal, _ = _evaluate_task_clustering(
        t1_ord, t1_keys, t1_csim, t1_methods, evaluate_against_official=True
    )
    t2_struct, t2_cal, _ = _evaluate_task_clustering(
        t2_ord, t2_keys, t2_csim, t2_methods, evaluate_against_official=True
    )
    t5_struct, _, t5_full = _evaluate_task_clustering(
        t5_ord, t5_keys, t5_csim, t5_methods, evaluate_against_official=False
    )

    t1_blind = select_primary_clustering(
        t1_struct, candidate_prefix=default_family, guardrails=guardrails
    )
    t2_blind = select_primary_clustering(
        t2_struct, candidate_prefix=default_family, guardrails=guardrails
    )
    t5_sel = select_primary_clustering(
        t5_struct, candidate_prefix=t5_family, guardrails=guardrails
    )
    t5_primary_method = t5_sel["selected_method"]
    t5_primary_map = t5_methods[t5_primary_method]

    t5_hit_thr = float(t5_cfg["optimization"]["hit_threshold"])
    t5_hit_op = t5_cfg["optimization"]["threshold_operator"]
    t5_hit_flags = [
        rec.measurement.evaluate_hit(t5_hit_thr, t5_hit_op) == "hit"
        for rec in t5_ord
    ]
    t5_hit_dist = summarize_cluster_hit_distribution(
        [t5_primary_map[k] for k in t5_keys], t5_hit_flags
    )
    t5_cross_nn = cross_nn_fn(t5_pairs, t5_tr_pairs)
    t5_ood = _build_t5_ood_summary(t5_ord, t5_cross_nn, t5_hit_thr, t5_hit_op)

    t1_off_map = {rec.inchikey_27 or "": rec.series_id or "" for rec in t1_ord}
    t2_off_map = {rec.inchikey_27 or "": rec.series_id or "" for rec in t2_ord}
    t1_off_sum = summarize_structural_partition([t1_off_map[k] for k in t1_keys], t1_csim)
    t2_off_sum = summarize_structural_partition([t2_off_map[k] for k in t2_keys], t2_csim)
    return {
        "t1": (t1_off_map, t1_methods, *_item_nn_dicts(t1_keys, t1_off_sum)),
        "t2": (t2_off_map, t2_methods, *_item_nn_dicts(t2_keys, t2_off_sum)),
        "t5": (t5_primary_map, t5_methods, *_item_nn_dicts(t5_keys, t5_full[t5_primary_method])),
        "t5_cross_nn": t5_cross_nn,
        "clustering_config": cl_cfg,
        "report_sections": {
            "t1_clustering": {
                "calibration": t1_cal,
                "structural": t1_struct,
                "official_structural": _compact_structural(t1_off_sum),
                "blind_selection": t1_blind,
            },
            "t2_clustering": {
                "calibration": t2_cal,
                "structural": t2_struct,
                "official_structural": _compact_structural(t2_off_sum),
                "blind_selection": t2_blind,
            },
            "t5_clustering": {"structural": t5_struct},
            "t5_selection": t5_sel,
            "t5_hit_spec": {
                "threshold": t5_hit_thr,
                "operator": str(t5_hit_op),
                "unit": str(t5_cfg["optimization"].get("unit", "")),
            },
            "t5_primary_hit_distribution": t5_hit_dist,
            "t5_ood_nn_shift": t5_ood,
        },
    }


def _write_isolated_tables_and_manifests(
    paths: Any,
    tasks_cfg: dict[str, Any],
    splits: dict[str, Any],
    clustered: dict[str, Any],
) -> None:
    tasks = tasks_cfg["tasks"]
    repeat_seeds = tasks_cfg["protocol"]["repeat_seeds"]
    proc_rels: list[str] = []
    priv_rels: list[str] = []
    bundles = (
        ("t1_mmp8", tasks["t1_mmp8"], *splits["t1"], *clustered["t1"], None),
        ("t2_fxa", tasks["t2_fxa"], *splits["t2"], *clustered["t2"], None),
        (
            "t5_openadmet_hlm",
            tasks["t5_openadmet_hlm"],
            *splits["t5_test"],
            *clustered["t5"],
            clustered["t5_cross_nn"],
        ),
    )
    for task_key, cfg, recs, rep, prim_map, cand_maps, intra, inter, cross in bundles:
        p_rels, g_rels = write_task_isolated_artifacts(
            processed_dir=paths.processed,
            private_dir=paths.private_gt,
            task_key=task_key,
            task_cfg=cfg,
            records=recs,
            ambiguous_14_groups=rep["ambiguous_collision_14_groups"],
            repeat_seeds=repeat_seeds,
            primary_cluster_map=prim_map,
            candidate_cluster_maps=cand_maps,
            primary_nn_intra=intra,
            primary_nn_inter=inter,
            cross_set_nn_sim=cross,
        )
        proc_rels.extend(p_rels)
        priv_rels.extend(g_rels)

    t5_tr_recs = splits["t5_train"][0]
    priv_rels.append(write_t5_dev_train_table(paths.private_gt, t5_tr_recs))
    early_censored = int(tasks["t5_openadmet_hlm"]["expected_early_censored_train_rows"])
    dev_total = len(t5_tr_recs) + early_censored
    t5_sel = clustered["report_sections"]["t5_selection"]

    write_artifact_manifest(
        paths.processed,
        proc_rels,
        manifest_filename="stage1_processed_manifest.json",
    )
    write_artifact_manifest(
        paths.private_gt,
        priv_rels,
        manifest_filename="stage1_private_manifest.json",
        metadata={
            "repeat_seeds": repeat_seeds,
            "t5_primary_clustering_family": t5_sel["candidate_prefix"],
            "t5_primary_cluster_method": t5_sel["selected_method"],
            "t5_primary_silhouette": float(t5_sel["selected_silhouette"]),
            "dev_train_3759": {
                "scope": "t5_early_exact_measured_dev_split",
                "row_count": len(t5_tr_recs),
                "early_censored_records_count": early_censored,
                "share_of_early_assayed_total": len(t5_tr_recs) / dev_total,
            },
        },
    )


def run_stage1_build(
    *,
    data_root: Path | None = None,
    verify_manifest: bool = True,
    tasks_config_path: Path | None = None,
    standardizer_fn: Callable[[str | None], StandardizedMol] = standardize_smiles_chembl,
    sim_matrix_fn: Callable[
        ..., tuple[list[str], list[list[float]]]
    ] = compute_morgan_tanimoto_matrix,
    clustering_grid_fn: Callable[..., Any] = run_clustering_method_grid,
    cross_nn_fn: Callable[..., dict[str, float]] = compute_cross_set_nn_similarity,
) -> dict[str, Any]:
    """Build isolated processed/ and private_gt/ tables, run clustering, and verify zero leaks."""
    paths = load_data_paths(data_root=data_root)
    paths.ensure_dirs()
    tasks_cfg = load_pilot_tasks(config_path=tasks_config_path)
    raw_manifest = _verify_raw_manifest(paths.raw, verify_manifest)
    splits = _curate_and_validate_splits(paths.raw, tasks_cfg["tasks"], standardizer_fn)
    clustered = _run_all_task_clustering(
        splits, tasks_cfg, sim_matrix_fn, clustering_grid_fn, cross_nn_fn
    )
    _write_isolated_tables_and_manifests(paths, tasks_cfg, splits, clustered)

    isolation = verify_stage1_isolation(paths.root, tasks_cfg)
    pkgs = {label: package_version(dist) for label, dist in _TRACKED_PACKAGES}
    report = {
        "schema_version": 2,
        "environment": {
            "assayloop_version": __version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "packages": pkgs,
        },
        "clustering_config": clustered["clustering_config"],
        "raw_manifest": raw_manifest,
        "isolation_verification": isolation,
        **clustered["report_sections"],
    }
    out_dir = paths.reports / "stage1_clustering"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage1_clustering_report.json"
    md_path = out_dir / "stage1_clustering_summary.md"
    ver_path = out_dir / "stage1_build_verification.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_stage1_clustering_markdown(report), encoding="utf-8")
    ver_path.write_text(
        json.dumps(isolation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "report": report,
        "json_path": json_path,
        "md_path": md_path,
        "verification_path": ver_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Stage 1 isolated pools and run backend chemical clustering."
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--verify-manifest", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        res = run_stage1_build(data_root=args.data_root, verify_manifest=args.verify_manifest)
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    ver = res["report"]["isolation_verification"]
    t1_blind = res["report"]["t1_clustering"]["blind_selection"]
    t2_blind = res["report"]["t2_clustering"]["blind_selection"]
    sel = res["report"]["t5_selection"]
    hits = res["report"]["t5_primary_hit_distribution"]
    print(
        f"[isolation       ] status={ver['status']} "
        f"processed_files={ver['processed_files_verified']} "
        f"private_files={ver['private_files_verified']}"
    )
    print(
        f"[t1_blind_check  ] method={t1_blind['selected_method']} "
        f"silhouette={t1_blind['selected_silhouette']:.3f} "
        f"mode={t1_blind['selection_mode']}"
    )
    print(
        f"[t2_blind_check  ] method={t2_blind['selected_method']} "
        f"silhouette={t2_blind['selected_silhouette']:.3f} "
        f"mode={t2_blind['selection_mode']}"
    )
    print(
        f"[t5_primary      ] method={sel['selected_method']} "
        f"silhouette={sel['selected_silhouette']:.3f} "
        f"mode={sel['selection_mode']} admissible={sel['admissible_count']} "
        f"within_gate={hits['within_series_gate_cluster_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
