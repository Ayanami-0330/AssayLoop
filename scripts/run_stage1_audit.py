"""Stage 1 Part 1 read-only audit CLI for AssayLoop pilot datasets (T1, T2, T5)."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from assayloop import __version__, load_data_paths, load_pilot_tasks
from assayloop.data import (
    DEFAULT_T5_CANDIDATE_THRESHOLDS,
    DEFAULT_ZERO_TOL,
    StandardizedMol,
    audit_cross_split_overlap,
    audit_split_records,
    audit_t5_censoring_and_thresholds,
    audit_t5_regime_shift,
    audit_target_pileup,
    curate_records,
    parse_assay_measurement,
    render_stage1_audit_markdown,
    standardize_smiles_chembl,
    summarize_racemate_triplets,
)
from assayloop.utils.hashing import verify_data_manifest

_TRACKED_PACKAGES = (
    ("rdkit", "rdkit"),
    ("chembl_structure_pipeline", "chembl-structure-pipeline"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("pyyaml", "PyYAML"),
)


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {k: ("" if v is None else v) for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]


def _extract_measured_rows(
    csv_rows: list[dict[str, str]],
    id_col: str,
    smiles_col: str,
    target_col: str,
    series_col: str | None = None,
    date_col: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(csv_rows):
        raw_t = row.get(target_col, "").strip()
        if not raw_t:
            continue
        series_id = (row.get(series_col) or "").strip() or None if series_col else None
        date_val = (row.get(date_col) or "").strip() or None if date_col else None
        rows.append(
            {
                "row_index": idx,
                "record_id": row.get(id_col, f"ROW_{idx}").strip(),
                "raw_smiles": row.get(smiles_col, ""),
                "measurement": parse_assay_measurement(raw_t),
                "series_id": series_id,
                "date": date_val,
            }
        )
    return rows


def _load_and_audit_potency_task(
    raw_dir: Path,
    cfg: dict[str, Any],
    split_name: str,
    std_fn: Callable[[str | None], StandardizedMol],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    csv_rows = _read_csv(raw_dir / cfg["raw_files"]["main"])
    expected_rows = int(cfg["expected_raw_rows"])
    if len(csv_rows) != expected_rows:
        raise ValueError(f"{split_name} expected {expected_rows} rows, got {len(csv_rows)}.")
    cols = cfg["columns"]
    opt = cfg["optimization"]
    extracted = _extract_measured_rows(
        csv_rows,
        cols["id"],
        cols["smiles"],
        cols["target"],
        cols["official_series"],
        cols["date"],
    )
    recs = curate_records(extracted, standardizer_fn=std_fn)
    report, _ = audit_split_records(
        recs,
        split_name=split_name,
        hit_threshold=opt["provisional_hit_threshold"],
        threshold_operator=opt["threshold_operator"],
    )
    pileup = audit_target_pileup(recs, target_value=4.0)
    triplets = summarize_racemate_triplets(report["ambiguous_collision_14_groups"])
    return report, pileup, triplets


def _extract_t5_full_test_rows(
    test_csv: list[dict[str, str]],
    raw_csv: list[dict[str, str]],
    id_col: str,
    smiles_col: str,
    target_col: str,
    expected_exact: int,
) -> list[dict[str, Any]]:
    raw_by_id: dict[str, str] = {}
    for row in raw_csv:
        rid = row.get(id_col, "").strip()
        if not rid or rid in raw_by_id:
            raise ValueError(f"Invalid or duplicate Molecule Name '{rid}' in t5_raw.")
        raw_by_id[rid] = row.get(target_col, "").strip()
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    exact_count = 0
    censored_count = 0
    for idx, row in enumerate(test_csv):
        rid = row.get(id_col, "").strip()
        if not rid or rid in seen:
            raise ValueError(f"Invalid or duplicate Molecule Name '{rid}' in t5_test.")
        seen.add(rid)
        split_val = row.get(target_col, "").strip()
        raw_val = raw_by_id.get(rid, "")
        if split_val:
            meas = parse_assay_measurement(split_val)
            exact_count += 1
        elif raw_val.startswith(("<", ">")):
            meas = parse_assay_measurement(raw_val)
            censored_count += 1
        else:
            continue
        rows.append(
            {
                "row_index": idx,
                "record_id": rid,
                "raw_smiles": row.get(smiles_col, ""),
                "measurement": meas,
            }
        )
    if exact_count != expected_exact or len(rows) != exact_count + censored_count:
        raise ValueError(
            f"T5 full test pool mismatch: expected {expected_exact} exact, "
            f"got {exact_count} exact + {censored_count} censored."
        )
    return rows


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
    c_smi = t5_cfg["columns"]["smiles"]
    c_tgt = t5_cfg["columns"]["target"]
    t5_tr_csv = _read_csv(paths.raw / t5_cfg["raw_files"]["train"])
    t5_te_csv = _read_csv(paths.raw / t5_cfg["raw_files"]["test"])
    t5_rw_csv = _read_csv(paths.raw / t5_cfg["raw_files"]["raw_with_modifiers"])

    t5_tr_rows = _extract_measured_rows(t5_tr_csv, c_id, c_smi, c_tgt)
    expected_train = int(t5_cfg["expected_non_null_rows"]["train"])
    if len(t5_tr_rows) != expected_train:
        raise ValueError(
            f"T5 train row count mismatch: expected {expected_train}, got {len(t5_tr_rows)}."
        )
    t5_te_full_rows = _extract_t5_full_test_rows(
        t5_te_csv,
        t5_rw_csv,
        c_id,
        c_smi,
        c_tgt,
        int(t5_cfg["expected_non_null_rows"]["test"]),
    )
    t5_tr_recs = curate_records(t5_tr_rows, standardizer_fn=standardizer_fn)
    t5_te_full_recs = curate_records(t5_te_full_rows, standardizer_fn=standardizer_fn)
    t5_te_782_recs = [r for r in t5_te_full_recs if not r.measurement.is_censored]

    t5_tr_rep, t5_tr_ent = audit_split_records(t5_tr_recs, split_name="t5_train")
    t5_782_rep, t5_782_ent = audit_split_records(t5_te_782_recs, split_name="t5_test_ml_ready")
    t5_1010_rep, t5_1010_ent = audit_split_records(t5_te_full_recs, split_name="t5_test_full")

    pkgs = {label: _pkg_ver(dist) for label, dist in _TRACKED_PACKAGES}
    report = {
        "schema_version": 2,
        "manifest_verification": manifest,
        "environment": {
            "assayloop_version": __version__,
            "utc_timestamp": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "packages": pkgs,
        },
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
            candidate_thresholds=DEFAULT_T5_CANDIDATE_THRESHOLDS,
        ),
        "t5_regime_shift": audit_t5_regime_shift(t5_te_782_recs, t5_te_full_recs),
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
