"""Label-free pool loading, sanitizer token loading, and tool-output bundle contracts.

Uses strictly Python standard library plus assayloop hashing helpers at module top level
so lightweight local Windows tests and Stage 4 services import cleanly.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop.utils.hashing import sha256_file

LABEL_FREE_GT_COLUMNS: tuple[str, ...] = (
    "inchikey_27",
    "inchikey_14",
    "standardized_smiles",
    "stereo_spec_status",
    "needs_3d_stereo_enumeration",
    "is_ambiguous_14_group",
    "ambiguous_14_group_id",
    "ambiguous_14_reason",
)

OPTIONAL_LABEL_FREE_CLUSTER_COLUMNS: tuple[str, ...] = ("agg_avg_d60",)

FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset(
    {
        "raw_target_text",
        "target_numeric",
        "target_modifier",
        "is_exact",
        "is_hit",
        "is_floor_pileup_4_0",
        "is_zero_numeric_sensitivity",
    }
)

SANITIZER_BLACKLIST_COLUMNS: tuple[str, ...] = ("raw_id", "official_series", "date")

CORE_SCORE_COLUMNS: tuple[str, ...] = (
    "inchikey_27",
    "status",
    "primary_score",
    "mean_score",
    "n_isomers_enumerated",
    "n_isomers_succeeded",
    "is_truncated",
    "runtime_sec",
    "error_code",
)

VALID_STATUSES: frozenset[str] = frozenset({"ok", "failed"})
VALID_ERROR_CODES: frozenset[str] = frozenset(
    {
        "",
        "timeout",
        "prep_failed",
        "docking_failed",
        "cofolding_failed",
        "cuda_oom",
        "embedding_failed",
        "upstream_failed",
        "prediction_failed",
        "invalid_output",
        "missing_weights",
        "missing_dependency",
    }
)
VALID_POSE_FORMATS: frozenset[str] = frozenset({"none", "sdf", "boltz2_cif_and_sdf"})
_TASK_ID_TO_CODE: dict[str, str] = {
    "t1_mmp8": "T1",
    "t2_fxa": "T2",
    "t5_openadmet_hlm": "T5",
}
_CODE_TO_TASK_ID: dict[str, str] = {v: k for k, v in _TASK_ID_TO_CODE.items()}


def _parse_bool(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in {"true", "1", "yes"}:
        return True
    if norm in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"Expected boolean string, got '{raw}'.")


def _parse_optional_float(raw: str | float | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Expected finite floating-point value, got '{raw}'.")
    return val


@dataclass(frozen=True)
class LabelFreeMolecule:
    """Molecule record loaded strictly without experimental labels or provenance IDs."""

    inchikey_27: str
    inchikey_14: str
    standardized_smiles: str
    stereo_spec_status: str
    needs_3d_stereo_enumeration: bool
    is_ambiguous_14_group: bool
    ambiguous_14_group_id: str
    ambiguous_14_reason: str
    cluster_key: str = ""


def _validate_extra_metrics(extra_metrics: Mapping[str, Any]) -> None:
    for key in extra_metrics:
        if key in FORBIDDEN_LABEL_COLUMNS or key in SANITIZER_BLACKLIST_COLUMNS:
            raise ValueError(f"Forbidden column '{key}' detected in extra_metrics.")


def _validate_status_fields(row: ToolScoreRow, require_primary_score: bool) -> None:
    if row.status == "ok":
        if row.error_code != "":
            raise ValueError(
                f"Successful row {row.inchikey_27} requires empty error_code, "
                f"got '{row.error_code}'."
            )
        if require_primary_score and row.primary_score is None:
            raise ValueError(f"Ranking row {row.inchikey_27} requires primary_score.")
        return
    if row.error_code == "":
        raise ValueError(f"Failed row {row.inchikey_27} requires a controlled error_code.")
    if row.primary_score is not None:
        raise ValueError(f"Failed row {row.inchikey_27} requires primary_score=None.")


@dataclass(frozen=True)
class ToolScoreRow:
    """Canonical per-molecule row stored in tool_outputs/<task>/<tool>/scores.csv."""

    inchikey_27: str
    status: str
    primary_score: float | None
    mean_score: float | None
    n_isomers_enumerated: int
    n_isomers_succeeded: int
    is_truncated: bool
    runtime_sec: float
    error_code: str = ""
    extra_metrics: dict[str, str | float | int | bool | None] = field(default_factory=dict)

    def validate(self, *, require_primary_score: bool = True) -> None:
        """Validate identifier, status, error code, isomer counts, runtime, and extra keys."""
        if not self.inchikey_27.strip():
            raise ValueError("ToolScoreRow requires a non-empty inchikey_27.")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{self.status}' for {self.inchikey_27}.")
        if self.error_code not in VALID_ERROR_CODES:
            raise ValueError(
                f"Uncontrolled error_code '{self.error_code}' for {self.inchikey_27}."
            )
        self._validate_numeric_bounds()
        _validate_status_fields(self, require_primary_score)
        _validate_extra_metrics(self.extra_metrics)

    def _validate_numeric_bounds(self) -> None:
        if self.n_isomers_enumerated < 0 or self.n_isomers_succeeded < 0:
            raise ValueError(f"Isomer counts must be non-negative for {self.inchikey_27}.")
        if self.n_isomers_succeeded > self.n_isomers_enumerated:
            raise ValueError(
                f"n_isomers_succeeded ({self.n_isomers_succeeded}) exceeds "
                f"n_isomers_enumerated ({self.n_isomers_enumerated}) for {self.inchikey_27}."
            )
        if self.runtime_sec < 0 or not math.isfinite(self.runtime_sec):
            raise ValueError(f"Invalid runtime_sec '{self.runtime_sec}' for {self.inchikey_27}.")
        if self.primary_score is not None and not math.isfinite(self.primary_score):
            raise ValueError(
                f"Expected finite primary_score for {self.inchikey_27}, "
                f"got '{self.primary_score}'."
            )
        if self.mean_score is not None and not math.isfinite(self.mean_score):
            raise ValueError(
                f"Expected finite mean_score for {self.inchikey_27}, "
                f"got '{self.mean_score}'."
            )


@dataclass(frozen=True)
class ToolOutputBundle:
    """Loaded tool-output directory containing scores, manifest metadata, and pose paths."""

    bundle_dir: Path
    task_id: str
    tool_id: str
    pose_format: str
    rows: list[ToolScoreRow]
    extra_columns: tuple[str, ...]
    manifest: dict[str, Any]
    pose_files: dict[str, list[Path]]


def _validate_requested_columns(
    *,
    include_cluster_key: bool,
    extra_columns: Sequence[str],
) -> tuple[str, ...]:
    allowed = set(LABEL_FREE_GT_COLUMNS)
    requested = list(LABEL_FREE_GT_COLUMNS)
    if include_cluster_key:
        allowed.update(OPTIONAL_LABEL_FREE_CLUSTER_COLUMNS)
        requested.extend(OPTIONAL_LABEL_FREE_CLUSTER_COLUMNS)
    for col in extra_columns:
        if col in FORBIDDEN_LABEL_COLUMNS:
            raise ValueError(f"Label-free loader refused experimental column '{col}'.")
        if col in SANITIZER_BLACKLIST_COLUMNS:
            raise ValueError(
                f"Label-free loader refused provenance column '{col}'. "
                "Call load_sanitizer_blacklist_tokens() inside sanitizer.py."
            )
        if col not in allowed:
            raise ValueError(f"Column '{col}' is outside the strict label-free whitelist.")
        if col not in requested:
            requested.append(col)
    return tuple(requested)


def _row_to_label_free_molecule(
    raw_row: Mapping[str, str],
    available: set[str],
    requested: Sequence[str],
    cluster_col: str | None,
) -> LabelFreeMolecule:
    clean = {col: (raw_row[col] if col in available else "") for col in requested}
    return LabelFreeMolecule(
        inchikey_27=clean["inchikey_27"].strip(),
        inchikey_14=clean["inchikey_14"].strip(),
        standardized_smiles=clean["standardized_smiles"].strip(),
        stereo_spec_status=clean["stereo_spec_status"].strip(),
        needs_3d_stereo_enumeration=_parse_bool(clean["needs_3d_stereo_enumeration"]),
        is_ambiguous_14_group=_parse_bool(clean["is_ambiguous_14_group"]),
        ambiguous_14_group_id=clean["ambiguous_14_group_id"].strip(),
        ambiguous_14_reason=clean["ambiguous_14_reason"].strip(),
        cluster_key=clean[cluster_col].strip() if cluster_col else "",
    )


def load_label_free_pool(
    private_gt_dir: Path | str,
    task_id: str,
    *,
    include_cluster_key: bool = False,
    extra_columns: Sequence[str] = (),
) -> list[LabelFreeMolecule]:
    """Read ground_truth.csv strictly through the single label-free column whitelist."""
    requested = _validate_requested_columns(
        include_cluster_key=include_cluster_key,
        extra_columns=extra_columns,
    )
    gt_path = Path(private_gt_dir) / task_id / "ground_truth.csv"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground-truth table not found: {gt_path}")

    with gt_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {gt_path}")
        available = set(reader.fieldnames)
        missing = [c for c in LABEL_FREE_GT_COLUMNS if c not in available]
        if missing:
            raise ValueError(f"Missing label-free columns in {gt_path}: {missing}")
        cluster_col = (
            "agg_avg_d60" if (include_cluster_key and "agg_avg_d60" in available) else None
        )
        return [
            _row_to_label_free_molecule(raw_row, available, requested, cluster_col)
            for raw_row in reader
        ]


def load_sanitizer_blacklist_tokens(
    private_gt_dir: Path | str,
    task_id: str,
) -> dict[str, list[str]]:
    """Read strictly provenance columns (raw_id, official_series, date) for leak scanning."""
    gt_path = Path(private_gt_dir) / task_id / "ground_truth.csv"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground-truth table not found: {gt_path}")

    collected: dict[str, set[str]] = {col: set() for col in SANITIZER_BLACKLIST_COLUMNS}
    with gt_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {gt_path}")
        present = [col for col in SANITIZER_BLACKLIST_COLUMNS if col in reader.fieldnames]
        for row in reader:
            for col in present:
                val = (row[col] or "").strip()
                if val:
                    collected[col].add(val)
    return {col: sorted(vals) for col, vals in collected.items()}


def load_dev_train_inchikeys(private_gt_dir: Path | str) -> frozenset[str]:
    """Read strictly inchikey_27 values from T5 dev_train_3759.csv for isolation checks."""
    dev_path = Path(private_gt_dir) / "t5_openadmet_hlm" / "dev_train_3759.csv"
    if not dev_path.is_file():
        raise FileNotFoundError(f"Missing isolated T5 dev_train_3759.csv at {dev_path}")
    with dev_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "inchikey_27" not in reader.fieldnames:
            raise ValueError(f"Missing 'inchikey_27' column in {dev_path}")
        return frozenset(
            val for row in reader if (val := (row["inchikey_27"] or "").strip())
        )


def expected_pose_filenames(inchikey_27: str, pose_format: str) -> list[str]:
    """Return expected pose filenames under poses/ for a given molecule and pose format."""
    if pose_format == "none":
        return []
    if pose_format == "sdf":
        return [f"{inchikey_27}.sdf"]
    if pose_format == "boltz2_cif_and_sdf":
        return [f"{inchikey_27}.cif", f"{inchikey_27}_ligand.sdf"]
    raise ValueError(f"Unsupported pose_format '{pose_format}'.")


def _serialize_extra_value(val: str | float | int | bool | None) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Expected finite extra metric value, got '{val}'.")
        return repr(val)
    return str(val)


def _prepare_and_validate_rows(
    rows: Sequence[ToolScoreRow],
    *,
    require_primary_score: bool,
    extra_columns: Sequence[str],
) -> tuple[list[ToolScoreRow], tuple[str, ...]]:
    sorted_rows = sorted(rows, key=lambda r: r.inchikey_27)
    seen: set[str] = set()
    derived_extra = list(extra_columns)
    for row in sorted_rows:
        row.validate(require_primary_score=require_primary_score)
        if row.inchikey_27 in seen:
            raise ValueError(f"Duplicate inchikey_27 '{row.inchikey_27}' in tool output bundle.")
        seen.add(row.inchikey_27)
        for key in row.extra_metrics:
            if key not in derived_extra:
                derived_extra.append(key)
    return sorted_rows, tuple(derived_extra)


def _write_scores_csv(
    scores_path: Path,
    sorted_rows: Sequence[ToolScoreRow],
    ordered_extra: Sequence[str],
) -> None:
    header = [*CORE_SCORE_COLUMNS, *ordered_extra]
    with scores_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in sorted_rows:
            rec: dict[str, str] = {
                "inchikey_27": row.inchikey_27,
                "status": row.status,
                "primary_score": (
                    "" if row.primary_score is None else repr(float(row.primary_score))
                ),
                "mean_score": "" if row.mean_score is None else repr(float(row.mean_score)),
                "n_isomers_enumerated": str(row.n_isomers_enumerated),
                "n_isomers_succeeded": str(row.n_isomers_succeeded),
                "is_truncated": "true" if row.is_truncated else "false",
                "runtime_sec": repr(float(row.runtime_sec)),
                "error_code": row.error_code,
            }
            for col in ordered_extra:
                rec[col] = _serialize_extra_value(row.extra_metrics.get(col))
            writer.writerow(rec)


def _hash_pose_files(poses_dir: Path) -> dict[str, str]:
    if not poses_dir.is_dir():
        return {}
    return {
        pose.name: sha256_file(pose)
        for pose in sorted(poses_dir.iterdir())
        if pose.is_file()
    }


def write_tool_output_bundle(
    bundle_dir: Path | str,
    *,
    task_id: str,
    tool_id: str,
    rows: Sequence[ToolScoreRow],
    pose_format: str = "none",
    require_primary_score: bool = True,
    tool_version: str = "unknown",
    extra_columns: Sequence[str] = (),
    manifest_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write canonical sorted scores.csv and SHA-256 manifest.json into bundle_dir."""
    if pose_format not in VALID_POSE_FORMATS:
        raise ValueError(f"Invalid pose_format '{pose_format}'.")
    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    poses_dir = out_dir / "poses"
    if pose_format != "none":
        poses_dir.mkdir(parents=True, exist_ok=True)

    sorted_rows, ordered_extra = _prepare_and_validate_rows(
        rows,
        require_primary_score=require_primary_score,
        extra_columns=extra_columns,
    )
    scores_path = out_dir / "scores.csv"
    _write_scores_csv(scores_path, sorted_rows, ordered_extra)

    # Store only the anonymous task code in manifest.json so target names stay out of outputs.
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "task_code": _TASK_ID_TO_CODE.get(task_id, "TASK"),
        "tool_id": tool_id,
        "tool_version": tool_version,
        "pose_format": pose_format,
        "require_primary_score": require_primary_score,
        "row_count": len(sorted_rows),
        "n_ok": sum(1 for r in sorted_rows if r.status == "ok"),
        "n_failed": sum(1 for r in sorted_rows if r.status == "failed"),
        "extra_columns": list(ordered_extra),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scores_sha256": sha256_file(scores_path),
        "pose_sha256_map": _hash_pose_files(poses_dir),
    }
    details_path = out_dir / "details.json"
    if details_path.is_file():
        manifest["details_sha256"] = sha256_file(details_path)
    if manifest_extra:
        manifest.update(dict(manifest_extra))

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _verify_details_checksum(root: Path, manifest: Mapping[str, Any]) -> None:
    details_path = root / "details.json"
    expected_details = manifest.get("details_sha256")
    if expected_details:
        if not details_path.is_file():
            raise ValueError(f"Missing details.json listed in manifest: {details_path}")
        actual_details = sha256_file(details_path)
        if actual_details != str(expected_details).lower():
            raise ValueError(
                f"details.json SHA-256 mismatch in {root}: "
                f"expected={expected_details}, actual={actual_details}"
            )
    elif details_path.is_file():
        raise ValueError(f"Unverified details.json present without details_sha256 in {root}")


def _verify_bundle_checksums(root: Path, scores_path: Path, manifest: Mapping[str, Any]) -> None:
    expected_scores = str(manifest.get("scores_sha256", "")).lower()
    actual_scores = sha256_file(scores_path)
    if actual_scores != expected_scores:
        raise ValueError(
            f"scores.csv SHA-256 mismatch in {root}: "
            f"expected={expected_scores}, actual={actual_scores}"
        )
    _verify_details_checksum(root, manifest)
    poses_dir = root / "poses"
    for filename, expected_sha in dict(manifest.get("pose_sha256_map", {})).items():
        target = poses_dir / filename
        if not target.is_file():
            raise ValueError(f"Missing pose file listed in manifest: {target}")
        actual_sha = sha256_file(target)
        if actual_sha != str(expected_sha).lower():
            raise ValueError(
                f"Pose SHA-256 mismatch for {target}: "
                f"expected={expected_sha}, actual={actual_sha}"
            )


def _parse_score_row(
    raw: Mapping[str, str],
    extra_cols: tuple[str, ...],
    require_primary_score: bool,
) -> ToolScoreRow:
    row = ToolScoreRow(
        inchikey_27=raw["inchikey_27"].strip(),
        status=raw["status"].strip(),
        primary_score=_parse_optional_float(raw["primary_score"]),
        mean_score=_parse_optional_float(raw["mean_score"]),
        n_isomers_enumerated=int(raw["n_isomers_enumerated"]),
        n_isomers_succeeded=int(raw["n_isomers_succeeded"]),
        is_truncated=_parse_bool(raw["is_truncated"]),
        runtime_sec=float(raw["runtime_sec"]),
        error_code=raw["error_code"].strip(),
        extra_metrics={col: raw[col] for col in extra_cols},
    )
    row.validate(require_primary_score=require_primary_score)
    return row


def _validate_score_header(
    fieldnames: Sequence[str] | None,
    scores_path: Path,
) -> tuple[str, ...]:
    if fieldnames is None:
        raise ValueError(f"Empty header in {scores_path}")
    missing = [c for c in CORE_SCORE_COLUMNS if c not in fieldnames]
    if missing:
        raise ValueError(f"Missing core columns in {scores_path}: {missing}")
    extra_cols = tuple(c for c in fieldnames if c not in CORE_SCORE_COLUMNS)
    bad = [
        c for c in extra_cols
        if c in FORBIDDEN_LABEL_COLUMNS or c in SANITIZER_BLACKLIST_COLUMNS
    ]
    if bad:
        raise ValueError(f"Forbidden column(s) {bad} found in {scores_path}")
    return extra_cols


def _read_scores_csv(
    scores_path: Path,
    *,
    require_primary_score: bool,
) -> tuple[list[ToolScoreRow], tuple[str, ...]]:
    with scores_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        extra_cols = _validate_score_header(reader.fieldnames, scores_path)
        rows = [_parse_score_row(raw, extra_cols, require_primary_score) for raw in reader]
        return rows, extra_cols


def _index_pose_files(
    poses_dir: Path,
    rows: Sequence[ToolScoreRow],
    pose_format: str,
) -> dict[str, list[Path]]:
    if not poses_dir.is_dir():
        return {}
    indexed: dict[str, list[Path]] = {}
    for row in rows:
        matched = [
            poses_dir / fname
            for fname in expected_pose_filenames(row.inchikey_27, pose_format)
            if (poses_dir / fname).is_file()
        ]
        if matched:
            indexed[row.inchikey_27] = matched
    return indexed


def read_tool_output_bundle(
    bundle_dir: Path | str,
    *,
    verify_sha256: bool = True,
) -> ToolOutputBundle:
    """Read and validate a tool-output bundle for reuse across Stages 2, 3, and 4."""
    root = Path(bundle_dir)
    scores_path = root / "scores.csv"
    manifest_path = root / "manifest.json"
    if not scores_path.is_file():
        raise FileNotFoundError(f"Missing scores.csv in {root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_sha256:
        _verify_bundle_checksums(root, scores_path, manifest)

    pose_format = str(manifest.get("pose_format", "none"))
    if pose_format not in VALID_POSE_FORMATS:
        raise ValueError(f"Invalid pose_format '{pose_format}' in {manifest_path}")
    require_primary = bool(manifest.get("require_primary_score", True))
    rows, extra_cols = _read_scores_csv(scores_path, require_primary_score=require_primary)
    task_code = str(manifest.get("task_code", ""))
    resolved_task_id = _CODE_TO_TASK_ID.get(task_code, root.parent.name)
    return ToolOutputBundle(
        bundle_dir=root,
        task_id=resolved_task_id,
        tool_id=str(manifest.get("tool_id", "")),
        pose_format=pose_format,
        rows=rows,
        extra_columns=extra_cols,
        manifest=manifest,
        pose_files=_index_pose_files(root / "poses", rows, pose_format),
    )
