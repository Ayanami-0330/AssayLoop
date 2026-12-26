"""Shared raw CSV loading and row extraction helpers for Stage 1 pipelines."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from assayloop.data.chemistry import parse_assay_measurement


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of string-valued row dictionaries."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {key: ("" if val is None else val) for key, val in row.items()}
            for row in csv.DictReader(handle)
        ]


def extract_measured_rows(
    csv_rows: list[dict[str, str]],
    id_col: str,
    smiles_col: str,
    target_col: str,
    series_col: str | None = None,
    date_col: str | None = None,
) -> list[dict[str, Any]]:
    """Extract rows with populated assay targets into standardized loader records."""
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


def extract_t5_full_test_rows(
    test_csv: list[dict[str, str]],
    raw_csv: list[dict[str, str]],
    id_col: str,
    smiles_col: str,
    target_col: str,
    expected_exact: int,
    expected_censored: int | None = None,
) -> list[dict[str, Any]]:
    """Recover exact and censored HLM test rows from raw data with cross-file consistency."""
    raw_by_id: dict[str, tuple[str, str]] = {}
    for row in raw_csv:
        rid = row.get(id_col, "").strip()
        if not rid or rid in raw_by_id:
            raise ValueError(f"Invalid or duplicate Molecule Name '{rid}' in t5_raw.")
        raw_by_id[rid] = (
            row.get(smiles_col, "").strip(),
            row.get(target_col, "").strip(),
        )
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    exact_count = 0
    censored_count = 0
    for idx, row in enumerate(test_csv):
        rid = row.get(id_col, "").strip()
        if not rid or rid in seen:
            raise ValueError(f"Invalid or duplicate Molecule Name '{rid}' in t5_test.")
        seen.add(rid)
        if rid not in raw_by_id:
            raise ValueError(f"Molecule Name '{rid}' in t5_test is absent from t5_raw.")
        raw_smi, raw_val = raw_by_id[rid]
        split_smi = row.get(smiles_col, "").strip()
        if split_smi != raw_smi:
            raise ValueError(
                f"SMILES mismatch for '{rid}' between t5_test ('{split_smi}') "
                f"and t5_raw ('{raw_smi}')."
            )
        split_val = row.get(target_col, "").strip()
        if split_val:
            meas = parse_assay_measurement(split_val)
            if not raw_val:
                raise ValueError(
                    f"Missing target in t5_raw for measured t5_test record '{rid}' "
                    f"(test='{split_val}')."
                )
            raw_meas = parse_assay_measurement(raw_val)
            if meas.modifier != raw_meas.modifier or not math.isclose(
                meas.numeric_value, raw_meas.numeric_value, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Target mismatch for '{rid}' between t5_test ('{split_val}') "
                    f"and t5_raw ('{raw_val}')."
                )
            exact_count += 1
        elif raw_val:
            raw_meas = parse_assay_measurement(raw_val)
            if raw_meas.is_censored:
                meas = raw_meas
                censored_count += 1
            else:
                raise ValueError(
                    f"Missing exact target in t5_test for '{rid}' (raw='{raw_val}')."
                )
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
    if expected_censored is not None and censored_count != expected_censored:
        raise ValueError(
            f"T5 censored test count mismatch: expected {expected_censored}, "
            f"got {censored_count}."
        )
    return rows


def load_potency_task_rows(
    raw_dir: Path,
    cfg: dict[str, Any],
    task_key: str,
) -> list[dict[str, Any]]:
    """Load and row-count validate a potency dataset (T1 or T2)."""
    csv_rows = read_csv_rows(raw_dir / cfg["raw_files"]["main"])
    expected_rows = int(cfg["expected_raw_rows"])
    if len(csv_rows) != expected_rows:
        raise ValueError(f"{task_key} expected {expected_rows} rows, got {len(csv_rows)}.")
    cols = cfg["columns"]
    return extract_measured_rows(
        csv_rows,
        cols["id"],
        cols["smiles"],
        cols["target"],
        cols["official_series"],
        cols["date"],
    )


def load_t5_task_rows(
    raw_dir: Path,
    cfg: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    """Load T5 train exact rows, full test rows, and original CSV row lists."""
    cols = cfg["columns"]
    c_id = cols["id"]
    c_smi = cols["smiles"]
    c_tgt = cols["target"]
    train_csv = read_csv_rows(raw_dir / cfg["raw_files"]["train"])
    test_csv = read_csv_rows(raw_dir / cfg["raw_files"]["test"])
    raw_csv = read_csv_rows(raw_dir / cfg["raw_files"]["raw_with_modifiers"])

    train_rows = extract_measured_rows(train_csv, c_id, c_smi, c_tgt)
    expected_train = int(cfg["expected_non_null_rows"]["train"])
    if len(train_rows) != expected_train:
        raise ValueError(
            f"T5 train row count mismatch: expected {expected_train}, got {len(train_rows)}."
        )
    expected_censored_raw = cfg.get("expected_censored_test_rows")
    expected_censored = int(expected_censored_raw) if expected_censored_raw is not None else None
    test_full_rows = extract_t5_full_test_rows(
        test_csv,
        raw_csv,
        c_id,
        c_smi,
        c_tgt,
        int(cfg["expected_non_null_rows"]["test"]),
        expected_censored=expected_censored,
    )
    return train_rows, test_full_rows, train_csv, test_csv, raw_csv
