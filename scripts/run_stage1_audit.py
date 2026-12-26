"""Stage 1 Part 1 read-only audit CLI for AssayLoop pilot datasets (T1, T2, T5)."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from assayloop import __version__, load_data_paths, load_pilot_tasks
from assayloop.data import (
    DEFAULT_ZERO_TOL,
    StandardizedMol,
    StandardizedRecord,
    audit_cross_split_overlap,
    audit_split_records,
    audit_t5_censoring_and_thresholds,
    audit_t5_regime_shift,
    audit_target_pileup,
    curate_records,
    load_potency_task_rows,
    load_t5_task_rows,
    render_stage1_audit_markdown,
    resolve_t5_sensitivity_thresholds,
    standardize_smiles_chembl,
    summarize_racemate_triplets,
)
from assayloop.utils.common import package_version
from assayloop.utils.hashing import verify_data_manifest

_TRACKED_PACKAGES = (
    ("rdkit", "rdkit"),
    ("chembl_structure_pipeline", "chembl-structure-pipeline"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("pyyaml", "PyYAML"),
)


def _resolve_t5_thresholds(
    t5_cfg: dict[str, Any],
    t5_te_full_recs: Sequence[StandardizedRecord],
) -> tuple[tuple[float, ...], dict[str, Any]]:
    opt = t5_cfg["optimization"]
    primary_thr = float(opt["hit_threshold"])
    fixed_specs = opt["fixed_sensitivity_thresholds"]
    quantile_specs = opt["quantile_sensitivity_levels"]
    fixed_vals = [float(item["value"]) for item in fixed_specs]
    if not any(math.isclose(val, primary_thr, abs_tol=1e-9) for val in fixed_vals):
        raise ValueError(
            f"T5 primary hit_threshold {primary_thr} must appear in fixed_sensitivity_thresholds."
        )
    quantile_levels = [float(item["quantile"]) for item in quantile_specs]
    thresholds, computed_quantiles = resolve_t5_sensitivity_thresholds(
        t5_te_full_recs,
        fixed_thresholds=fixed_vals,
        quantile_levels=quantile_levels,
    )
    labelled_quantiles = [
        {
            "quantile": row["quantile"],
            "value": row["value"],
            "label": str(spec["label"]),
        }
        for spec, row in zip(quantile_specs, computed_quantiles)
    ]
    meta = {
        "primary_hit_threshold": primary_thr,
        "primary_threshold_operator": str(opt["threshold_operator"]),
        "target_unit": str(opt.get("unit", "mL/min/kg")),
        "fixed": [
            {"value": float(item["value"]), "label": str(item["label"])}
            for item in fixed_specs
        ],
        "runtime_quantiles": labelled_quantiles,
        "resolved_thresholds": list(thresholds),
    }
    return thresholds, meta


def _load_and_audit_potency_task(
    raw_dir: Path,
    cfg: dict[str, Any],
    split_name: str,
    std_fn: Callable[[str | None], StandardizedMol],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    extracted = load_potency_task_rows(raw_dir, cfg, split_name)
    opt = cfg["optimization"]
    recs = curate_records(extracted, standardizer_fn=std_fn)
    report, _ = audit_split_records(
        recs,
        split_name=split_name,
        hit_threshold=opt["hit_threshold"],
        threshold_operator=opt["threshold_operator"],
    )
    pileup = audit_target_pileup(recs, target_value=4.0)
    triplets = summarize_racemate_triplets(report["ambiguous_collision_14_groups"])
    return report, pileup, triplets


def _verify_manifest_if_enabled(raw_dir: Path, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return {"status": "SKIPPED", "verified_count": 0, "total_count": 0, "files": []}
    checks = verify_data_manifest(raw_dir)
    ok = sum(1 for c in checks if c.status == "OK")
    if ok != len(checks):
        raise RuntimeError("Raw dataset manifest verification failed.")
    return {
        "status": "PASSED",
        "verified_count": ok,
        "total_count": len(checks),
        "files": [vars(c) for c in checks],
    }


def run_stage1_audit(
    *,
    data_root: Path | None = None,
    output_dir: Path | None = None,
    verify_manifest: bool = True,
    standardizer_fn: Callable[[str | None], StandardizedMol] = standardize_smiles_chembl,
    tasks_config_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 Part 1 read-only audit and write JSON + Markdown reports."""
    paths = load_data_paths(data_root=data_root)
    tasks = load_pilot_tasks(config_path=tasks_config_path)["tasks"]
    out_dir = Path(output_dir).resolve() if output_dir else paths.reports / "stage1_audit"
    manifest = _verify_manifest_if_enabled(paths.raw, verify_manifest)

    t1_rep, t1_pile, t1_trip = _load_and_audit_potency_task(
        paths.raw, tasks["t1_mmp8"], "t1_mmp8", standardizer_fn
    )
    t2_rep, t2_pile, t2_trip = _load_and_audit_potency_task(
        paths.raw, tasks["t2_fxa"], "t2_fxa", standardizer_fn
    )

    t5_cfg = tasks["t5_openadmet_hlm"]
    c_id = t5_cfg["columns"]["id"]
    c_tgt = t5_cfg["columns"]["target"]
    t5_tr_rows, t5_te_full_rows, t5_tr_csv, t5_te_csv, t5_rw_csv = load_t5_task_rows(
        paths.raw, t5_cfg
    )
    t5_tr_recs = curate_records(t5_tr_rows, standardizer_fn=standardizer_fn)
    t5_te_full_recs = curate_records(t5_te_full_rows, standardizer_fn=standardizer_fn)
    t5_te_782_recs = [r for r in t5_te_full_recs if r.measurement.is_exact]

    t5_tr_rep, t5_tr_ent = audit_split_records(t5_tr_recs, split_name="t5_train")
    t5_782_rep, t5_782_ent = audit_split_records(t5_te_782_recs, split_name="t5_test_ml_ready")
    t5_1010_rep, t5_1010_ent = audit_split_records(t5_te_full_recs, split_name="t5_test_full")

    pkgs = {label: package_version(dist) for label, dist in _TRACKED_PACKAGES}
    t5_thresholds, t5_thr_meta = _resolve_t5_thresholds(t5_cfg, t5_te_full_recs)
    report = {
        "schema_version": 2,
        "manifest_verification": manifest,
        "environment": {
            "assayloop_version": __version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "packages": pkgs,
        },
        "t5_sensitivity_thresholds": t5_thr_meta,
        "splits": {
            "t1_mmp8": t1_rep,
            "t2_fxa": t2_rep,
            "t5_train": t5_tr_rep,
            "t5_test_ml_ready": t5_782_rep,
            "t5_test_full": t5_1010_rep,
        },
        "t5_cross_split_overlap": {
            "train_vs_test_full": audit_cross_split_overlap(t5_tr_ent, t5_1010_ent),
            "train_vs_test_ml_ready": audit_cross_split_overlap(t5_tr_ent, t5_782_ent),
        },
        "t5_zeros_and_censoring": audit_t5_censoring_and_thresholds(
            t5_tr_csv,
            t5_te_csv,
            t5_rw_csv,
            train_records=t5_tr_recs,
            test_full_records=t5_te_full_recs,
            test_ml_ready_records=t5_te_782_recs,
            id_col=c_id,
            target_col=c_tgt,
            zero_tol=DEFAULT_ZERO_TOL,
            candidate_thresholds=t5_thresholds,
        ),
        "t5_regime_shift": audit_t5_regime_shift(
            t5_te_782_recs,
            t5_te_full_recs,
            thresholds=t5_thresholds,
        ),
        "racemate_triplets": {"t1_mmp8": t1_trip, "t2_fxa": t2_trip},
        "floor_pileups": {"t1_mmp8": t1_pile, "t2_fxa": t2_pile},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage1_audit_report.json"
    md_path = out_dir / "stage1_audit_summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_stage1_audit_markdown(report), encoding="utf-8")
    return {"report": report, "json_path": json_path, "md_path": md_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 Part 1 read-only ChEMBL curation audit."
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verify-manifest", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        res = run_stage1_audit(
            data_root=args.data_root,
            output_dir=args.output_dir,
            verify_manifest=args.verify_manifest,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    for key, sp in res["report"]["splits"].items():
        l1 = sp["layer1_records"]
        l2 = sp["layer2_entities"]
        print(
            f"[{key:16s}] rows={l1['total_records']:4d} cens={l1['censored_records']:3d} "
            f"inv={l1['invalid_smiles']} excl={l1['chembl_excluded']} "
            f"dup27={l1['exact_duplicate_27']} clean={l2['clean_unique_entities']:4d} "
            f"amb14={l2['ambiguous_collision_14_entities']} "
            f"conserved=({l1['conserved']},{l2['conserved']})"
        )
    xf = res["report"]["t5_cross_split_overlap"]["train_vs_test_full"]
    print(
        f"[t5_xover_full   ] shared14={xf['shared_14_skeleton_count']} "
        f"exact27={xf['exact_27_overlap_count']} "
        f"amb14={xf['ambiguous_14_overlap_pair_count']} "
        f"stereo14={xf['distinct_stereoisomer_14_overlap_pair_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
