"""Shuffle-first anonymization, isolated pool/GT writing, and zero-leakage verification."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from assayloop.config import load_data_paths
from assayloop.data.audit import StandardizedRecord
from assayloop.utils.hashing import sha256_file

PUBLIC_POOL_COLUMNS = ["cand_id", "smiles"]
MAPPING_COLUMNS = ["cand_id", "inchikey_27", "raw_id", "raw_row_index", "shuffled_pos"]
GROUND_TRUTH_BASE_COLUMNS = [
    "inchikey_27",
    "inchikey_14",
    "raw_id",
    "raw_row_index",
    "standardized_smiles",
    "raw_target_text",
    "target_numeric",
    "target_modifier",
    "is_exact",
    "is_hit",
    "official_series",
    "date",
    "stereo_spec_status",
    "needs_3d_stereo_enumeration",
    "is_ambiguous_14_group",
    "ambiguous_14_group_id",
    "ambiguous_14_reason",
    "is_floor_pileup_4_0",
    "is_zero_numeric_sensitivity",
    "primary_cluster_id",
]
DEV_TRAIN_COLUMNS = [
    "inchikey_27",
    "inchikey_14",
    "raw_id",
    "raw_row_index",
    "standardized_smiles",
    "raw_target_text",
    "target_numeric",
    "is_exact",
    "stereo_spec_status",
    "needs_3d_stereo_enumeration",
]
_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_CENSOR_TOKENS = ("< 4.5", "<4.5", "> 252.5", ">252.5")


def derive_repeat_seed(task_key: str, repeat_id: int, base_seed: int) -> int:
    """Derive a deterministic 64-bit RNG seed from task key, repeat ID, and base seed."""
    payload = f"{task_key}|repeat={repeat_id}|seed={base_seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def assert_unique_inchikey_27(records: Sequence[StandardizedRecord]) -> None:
    """Assert every record in the candidate pool has a distinct non-empty inchikey_27."""
    keys = [rec.inchikey_27 for rec in records]
    if any(key is None or not key.strip() for key in keys):
        raise ValueError("All pool records must carry a non-empty inchikey_27.")
    if len(set(keys)) != len(records):
        raise ValueError("Pool records must have unique inchikey_27 identifiers.")


def build_anonymized_repeats(
    records: Sequence[StandardizedRecord],
    *,
    task_key: str,
    id_prefix: str,
    repeat_seeds: Sequence[dict[str, Any]],
) -> dict[int, tuple[list[dict[str, str]], list[dict[str, Any]]]]:
    """Sort canonically, shuffle per seed, and assign sequential anonymous IDs post-shuffle."""
    assert_unique_inchikey_27(records)
    canonical = sorted(records, key=lambda rec: rec.inchikey_27 or "")
    outputs: dict[int, tuple[list[dict[str, str]], list[dict[str, Any]]]] = {}
    for spec in repeat_seeds:
        repeat_id = int(spec["repeat_id"])
        rng = random.Random(derive_repeat_seed(task_key, repeat_id, int(spec["seed"])))
        shuffled = list(canonical)
        rng.shuffle(shuffled)
        public_rows: list[dict[str, str]] = []
        mapping_rows: list[dict[str, Any]] = []
        for pos, rec in enumerate(shuffled, start=1):
            cand_id = f"{id_prefix}_R{repeat_id}_{pos:04d}"
            public_rows.append(
                {"cand_id": cand_id, "smiles": rec.mol.standardized_smiles or ""}
            )
            mapping_rows.append(
                {
                    "cand_id": cand_id,
                    "inchikey_27": rec.inchikey_27 or "",
                    "raw_id": rec.record_id,
                    "raw_row_index": rec.row_index,
                    "shuffled_pos": pos,
                }
            )
        outputs[repeat_id] = (public_rows, mapping_rows)
    return outputs


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        avg_rank = 0.5 * (start + end) + 1.0
        for pos in range(start, end + 1):
            ranks[order[pos]] = avg_rank
        start = end + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient in pure Python."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    denom = (var_x * var_y) ** 0.5
    return cov / denom if denom > 0.0 else 0.0


def series_adjacency_stats(series_seq: Sequence[str]) -> dict[str, float]:
    """Compare adjacent same-series frequency against exact uniform-random expectation."""
    n_items = len(series_seq)
    if n_items < 2:
        return {"observed": 0.0, "expected_random": 0.0, "abs_diff": 0.0}
    same_adj = sum(
        1 for i in range(n_items - 1) if series_seq[i] and series_seq[i] == series_seq[i + 1]
    )
    observed = same_adj / (n_items - 1)
    counts = Counter(s for s in series_seq if s)
    expected = sum(cnt * (cnt - 1) for cnt in counts.values()) / (n_items * (n_items - 1))
    return {
        "observed": observed,
        "expected_random": expected,
        "abs_diff": abs(observed - expected),
    }


def _write_csv_rows(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {key: ("" if val is None else val) for key, val in row.items()}
            for row in csv.DictReader(handle)
        ]


def _csv_header_and_count(path: Path) -> tuple[list[str], int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        row_count = sum(1 for _ in reader)
    return header, row_count


def _build_ambiguity_lookup(amb_groups: Sequence[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    lookup: dict[str, tuple[str, str]] = {}
    for idx, grp in enumerate(amb_groups, start=1):
        gid = f"AMB14_{idx:03d}_{grp['inchikey_14']}"
        reason = str(grp["reason"])
        for ent in grp["entities"]:
            lookup[str(ent["inchikey_27"])] = (gid, reason)
    return lookup


def write_task_isolated_artifacts(
    *,
    processed_dir: Path,
    private_dir: Path,
    task_key: str,
    task_cfg: dict[str, Any],
    records: Sequence[StandardizedRecord],
    ambiguous_14_groups: Sequence[dict[str, Any]],
    repeat_seeds: Sequence[dict[str, Any]],
    primary_cluster_map: dict[str, str],
    candidate_cluster_maps: dict[str, dict[str, str]],
    primary_nn_intra: dict[str, float | None],
    primary_nn_inter: dict[str, float | None],
    cross_set_nn_sim: dict[str, float] | None = None,
    floor_tol: float = 1e-9,
    zero_tol: float = 1e-12,
) -> tuple[list[str], list[str]]:
    """Write agent-visible pool CSVs and evaluator-only GT/mapping/cluster tables."""
    assert_unique_inchikey_27(records)
    opt = task_cfg["optimization"]
    hit_threshold = float(opt["hit_threshold"])
    threshold_op = opt["threshold_operator"]
    is_potency = task_cfg["domain"] == "potency"
    is_t5 = task_key == "t5_openadmet_hlm"

    repeats = build_anonymized_repeats(
        records,
        task_key=task_key,
        id_prefix=str(task_cfg["cand_id_prefix"]),
        repeat_seeds=repeat_seeds,
    )
    proc_rels: list[str] = []
    priv_rels: list[str] = []
    for repeat_id, (public_rows, mapping_rows) in sorted(repeats.items()):
        pub_rel = f"{task_key}/pool_repeat{repeat_id}.csv"
        map_rel = f"{task_key}/repeat{repeat_id}_mapping.csv"
        _write_csv_rows(processed_dir / pub_rel, PUBLIC_POOL_COLUMNS, public_rows)
        _write_csv_rows(private_dir / map_rel, MAPPING_COLUMNS, mapping_rows)
        proc_rels.append(pub_rel)
        priv_rels.append(map_rel)

    amb_lookup = _build_ambiguity_lookup(ambiguous_14_groups)
    method_cols = sorted(candidate_cluster_maps.keys())
    gt_rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda item: item.inchikey_27 or ""):
        ik27 = rec.inchikey_27 or ""
        decision = rec.measurement.evaluate_hit(hit_threshold, threshold_op)
        if decision == "undecidable":
            raise ValueError(f"Undecidable hit label for '{rec.record_id}' in {task_key}.")
        amb_gid, amb_reason = amb_lookup.get(ik27, ("", ""))
        stereo_prof = rec.mol.stereo_profile
        is_floor = is_potency and abs(rec.target_value - 4.0) <= floor_tol
        is_zero_sens = is_t5 and rec.measurement.is_exact and abs(rec.target_value) <= zero_tol
        intra = primary_nn_intra.get(ik27)
        inter = primary_nn_inter.get(ik27)
        extra_clusters = {col: candidate_cluster_maps[col][ik27] for col in method_cols}
        gt_rows.append(
            {
                "inchikey_27": ik27,
                "inchikey_14": rec.inchikey_14 or "",
                "raw_id": rec.record_id,
                "raw_row_index": rec.row_index,
                "standardized_smiles": rec.mol.standardized_smiles or "",
                "raw_target_text": rec.measurement.raw_text,
                "target_numeric": rec.measurement.numeric_value,
                "target_modifier": rec.measurement.modifier,
                "is_exact": rec.measurement.is_exact,
                "is_hit": decision == "hit",
                "official_series": rec.series_id or "",
                "date": rec.date or "",
                "stereo_spec_status": stereo_prof.spec_status if stereo_prof else "",
                "needs_3d_stereo_enumeration": (
                    stereo_prof.needs_3d_stereo_enumeration if stereo_prof else False
                ),
                "is_ambiguous_14_group": bool(amb_gid),
                "ambiguous_14_group_id": amb_gid,
                "ambiguous_14_reason": amb_reason,
                "is_floor_pileup_4_0": is_floor,
                "is_zero_numeric_sensitivity": is_zero_sens,
                "primary_cluster_id": primary_cluster_map[ik27],
                **extra_clusters,
            }
        )
        c_row: dict[str, Any] = {
            "inchikey_27": ik27,
            "inchikey_14": rec.inchikey_14 or "",
            "raw_id": rec.record_id,
            "official_series": rec.series_id or "",
            "primary_cluster_id": primary_cluster_map[ik27],
            "primary_nn_intra_sim": "" if intra is None else f"{intra:.6f}",
            "primary_nn_inter_max_sim": "" if inter is None else f"{inter:.6f}",
            **extra_clusters,
        }
        if cross_set_nn_sim is not None:
            c_row["nn_sim_to_t5_train"] = f"{cross_set_nn_sim[ik27]:.6f}"
        cluster_rows.append(c_row)

    gt_rel = f"{task_key}/ground_truth.csv"
    cl_rel = f"{task_key}/clustering_assignments.csv"
    amb_rel = f"{task_key}/ambiguous_14_groups.json"
    _write_csv_rows(private_dir / gt_rel, [*GROUND_TRUTH_BASE_COLUMNS, *method_cols], gt_rows)
    cl_cols = [
        "inchikey_27",
        "inchikey_14",
        "raw_id",
        "official_series",
        "primary_cluster_id",
        "primary_nn_intra_sim",
        "primary_nn_inter_max_sim",
    ]
    if cross_set_nn_sim is not None:
        cl_cols.append("nn_sim_to_t5_train")
    _write_csv_rows(private_dir / cl_rel, [*cl_cols, *method_cols], cluster_rows)
    amb_path = private_dir / amb_rel
    amb_path.parent.mkdir(parents=True, exist_ok=True)
    amb_path.write_text(
        json.dumps(list(ambiguous_14_groups), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    priv_rels.extend([gt_rel, cl_rel, amb_rel])
    return proc_rels, priv_rels


def write_t5_dev_train_table(
    private_dir: Path,
    train_records: Sequence[StandardizedRecord],
) -> str:
    """Persist T5 early exact measured dev split exclusively inside private_gt/."""
    assert_unique_inchikey_27(train_records)
    rel_path = "t5_openadmet_hlm/dev_train_3759.csv"
    rows = [
        {
            "inchikey_27": rec.inchikey_27 or "",
            "inchikey_14": rec.inchikey_14 or "",
            "raw_id": rec.record_id,
            "raw_row_index": rec.row_index,
            "standardized_smiles": rec.mol.standardized_smiles or "",
            "raw_target_text": rec.measurement.raw_text,
            "target_numeric": rec.measurement.numeric_value,
            "is_exact": rec.measurement.is_exact,
            "stereo_spec_status": (
                rec.mol.stereo_profile.spec_status if rec.mol.stereo_profile else ""
            ),
            "needs_3d_stereo_enumeration": (
                rec.mol.stereo_profile.needs_3d_stereo_enumeration
                if rec.mol.stereo_profile
                else False
            ),
        }
        for rec in sorted(train_records, key=lambda item: item.inchikey_27 or "")
    ]
    _write_csv_rows(private_dir / rel_path, DEV_TRAIN_COLUMNS, rows)
    return rel_path


def write_artifact_manifest(
    base_dir: Path,
    rel_paths: Sequence[str],
    *,
    manifest_filename: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a deterministic SHA-256 manifest JSON for artifacts under base_dir."""
    entries: list[dict[str, Any]] = []
    for rel in sorted(set(rel_paths)):
        target = base_dir / rel
        entry: dict[str, Any] = {
            "rel_path": rel,
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
        }
        if target.suffix == ".csv":
            header, row_count = _csv_header_and_count(target)
            entry["columns"] = header
            entry["row_count"] = row_count
        entries.append(entry)
    payload: dict[str, Any] = {"manifest_version": 1, "files": entries}
    if metadata is not None:
        payload["metadata"] = metadata
    out_path = base_dir / manifest_filename
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def _verify_manifest_files(base_dir: Path, manifest_path: Path) -> tuple[dict[str, Any], int]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if not files:
        raise ValueError(f"Manifest {manifest_path} contains empty 'files' list.")
    for item in files:
        target = base_dir / item["rel_path"]
        if not target.is_file():
            raise FileNotFoundError(f"Missing artifact listed in manifest: {target}")
        if target.stat().st_size != int(item["bytes"]):
            raise ValueError(f"Size mismatch for {target}.")
        if sha256_file(target) != str(item["sha256"]).lower():
            raise ValueError(f"SHA-256 mismatch for {target}.")
    return manifest, len(files)


def _boundary_pattern(tokens: set[str]) -> re.Pattern[str] | None:
    non_empty = sorted((tok for tok in tokens if tok), key=len, reverse=True)
    if not non_empty:
        return None
    joined = "|".join(re.escape(tok) for tok in non_empty)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{joined})(?![A-Za-z0-9])")


def _scan_text_headers_for_leaks(text: str, source_label: str) -> None:
    if _ISO_DATE_RE.search(text):
        raise ValueError(f"ISO date string leaked in {source_label}.")
    for token in _FORBIDDEN_CENSOR_TOKENS:
        if token in text:
            raise ValueError(f"Censored target token '{token}' leaked in {source_label}.")


def _scan_value_against_forbidden(
    value: str,
    raw_ids: set[str],
    official_series: set[str],
    raw_re: re.Pattern[str] | None,
    series_re: re.Pattern[str] | None,
    source_label: str,
) -> None:
    stripped = value.strip()
    if stripped in raw_ids:
        raise ValueError(f"Raw identifier '{stripped}' leaked in {source_label}.")
    if stripped in official_series:
        raise ValueError(f"Official series label '{stripped}' leaked in {source_label}.")
    if raw_re is not None:
        raw_match = raw_re.search(value)
        if raw_match is not None:
            raise ValueError(f"Raw identifier '{raw_match.group(0)}' leaked in {source_label}.")
    if series_re is not None:
        series_match = series_re.search(value)
        if series_match is not None:
            raise ValueError(
                f"Official series label '{series_match.group(0)}' leaked in {source_label}."
            )


def _scan_public_csv_for_leaks(
    text: str,
    raw_ids: set[str],
    official_series: set[str],
    allowed_smiles: set[str],
    source_label: str,
) -> None:
    _scan_text_headers_for_leaks(text, source_label)
    raw_re = _boundary_pattern(raw_ids)
    series_re = _boundary_pattern(official_series)
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return
    header = rows[0]
    smiles_idx = header.index("smiles") if "smiles" in header else None
    for cell in header:
        _scan_value_against_forbidden(
            cell, raw_ids, official_series, raw_re, series_re, source_label
        )
    for row in rows[1:]:
        for col_idx, cell in enumerate(row):
            if col_idx == smiles_idx and cell in allowed_smiles:
                continue
            _scan_value_against_forbidden(
                cell, raw_ids, official_series, raw_re, series_re, source_label
            )


def _iter_manifest_strings(node: Any, parent_key: str = "") -> list[str]:
    if isinstance(node, str):
        if parent_key == "columns" and node in PUBLIC_POOL_COLUMNS:
            return []
        if _HEX64_RE.match(node):
            return []
        return [node]
    if isinstance(node, list):
        items: list[str] = []
        for elem in node:
            items.extend(_iter_manifest_strings(elem, parent_key=parent_key))
        return items
    if isinstance(node, dict):
        items = []
        for key, val in node.items():
            items.append(str(key))
            items.extend(_iter_manifest_strings(val, parent_key=str(key)))
        return items
    return []


def _scan_public_manifest_for_leaks(
    text: str,
    raw_ids: set[str],
    official_series: set[str],
    source_label: str,
) -> None:
    _scan_text_headers_for_leaks(text, source_label)
    payload = json.loads(text)
    raw_re = _boundary_pattern(raw_ids)
    series_re = _boundary_pattern(official_series)
    for value in _iter_manifest_strings(payload):
        _scan_value_against_forbidden(
            value, raw_ids, official_series, raw_re, series_re, source_label
        )


def _verify_single_repeat(
    *,
    paths: Any,
    task_key: str,
    rid: int,
    prefix: str,
    expected_size: int,
    gt_by_ik27: dict[str, dict[str, str]],
    raw_ids: set[str],
    official_series: set[str],
    max_abs_spearman: float,
    max_series_adj_diff: float,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    pub_path = paths.processed / task_key / f"pool_repeat{rid}.csv"
    map_path = paths.private_gt / task_key / f"repeat{rid}_mapping.csv"
    pub_header, pub_n = _csv_header_and_count(pub_path)
    if pub_header != PUBLIC_POOL_COLUMNS:
        raise ValueError(f"{pub_path} columns must be {PUBLIC_POOL_COLUMNS}.")
    if pub_n != expected_size:
        raise ValueError(f"{pub_path} expected {expected_size} rows, got {pub_n}.")
    allowed_smiles = {r["standardized_smiles"] for r in gt_by_ik27.values()}
    _scan_public_csv_for_leaks(
        pub_path.read_text(encoding="utf-8"),
        raw_ids,
        official_series,
        allowed_smiles,
        str(pub_path),
    )
    pub_rows = _read_csv_dicts(pub_path)
    map_rows = _read_csv_dicts(map_path)
    if len(map_rows) != expected_size:
        raise ValueError(f"{map_path} row count mismatch.")
    expected_cids = [f"{prefix}_R{rid}_{pos:04d}" for pos in range(1, expected_size + 1)]
    if [r["cand_id"] for r in pub_rows] != expected_cids:
        raise ValueError(f"{pub_path} cand_id sequence mismatch.")
    if [r["cand_id"] for r in map_rows] != expected_cids:
        raise ValueError(f"{map_path} cand_id sequence mismatch.")
    if any(cid in raw_ids for cid in expected_cids):
        raise ValueError(f"{pub_path} cand_id collided with raw_id.")
    perm = tuple(r["inchikey_27"] for r in map_rows)
    if set(perm) != set(gt_by_ik27):
        raise ValueError(f"{map_path} failed 1-to-1 bijection with ground_truth.")
    for pub_r, map_r in zip(pub_rows, map_rows):
        gt_r = gt_by_ik27[map_r["inchikey_27"]]
        if pub_r["smiles"] != gt_r["standardized_smiles"]:
            raise ValueError(f"SMILES mismatch in {pub_path} for {pub_r['cand_id']}.")
    raw_idxs = [float(r["raw_row_index"]) for r in map_rows]
    shuf_pos = [float(r["shuffled_pos"]) for r in map_rows]
    rho = spearman_rank_corr(shuf_pos, raw_idxs)
    if expected_size >= 50 and abs(rho) >= max_abs_spearman:
        raise ValueError(f"{task_key} repeat {rid} Spearman |rho|={abs(rho):.3f} too high.")
    if expected_size < 50 and raw_idxs == sorted(raw_idxs):
        raise ValueError(f"{task_key} repeat {rid} matches sorted raw row order.")
    stat: dict[str, Any] = {"spearman_rho": rho, "abs_spearman_rho": abs(rho)}
    if official_series:
        seq = [gt_by_ik27[r["inchikey_27"]]["official_series"] for r in map_rows]
        adj = series_adjacency_stats(seq)
        if expected_size >= 50 and adj["abs_diff"] >= max_series_adj_diff:
            raise ValueError(
                f"{task_key} repeat {rid} adjacent series clustering detected: {adj}"
            )
        stat["series_adjacency"] = adj
    return perm, stat


def _verify_task_isolation(
    *,
    paths: Any,
    task_key: str,
    cfg: dict[str, Any],
    repeat_ids: Sequence[int],
    proc_mf_text: str,
    max_abs_spearman: float,
    max_series_adj_diff: float,
) -> dict[str, Any]:
    gt_rows = _read_csv_dicts(paths.private_gt / task_key / "ground_truth.csv")
    gt_by_ik27 = {r["inchikey_27"]: r for r in gt_rows}
    expected_size = int(cfg["expected_pool_size"])
    if len(gt_rows) != expected_size or len(gt_by_ik27) != expected_size:
        raise ValueError(f"{task_key} ground_truth count/uniqueness mismatch.")
    raw_ids = {r["raw_id"] for r in gt_rows if r["raw_id"]}
    official_series = {r["official_series"] for r in gt_rows if r["official_series"]}
    _scan_public_manifest_for_leaks(
        proc_mf_text, raw_ids, official_series, "stage1_processed_manifest.json"
    )
    prefix = str(cfg["cand_id_prefix"])
    seen_perms: set[tuple[str, ...]] = set()
    repeat_stats: dict[str, Any] = {}
    for rid in repeat_ids:
        perm, stat = _verify_single_repeat(
            paths=paths,
            task_key=task_key,
            rid=rid,
            prefix=prefix,
            expected_size=expected_size,
            gt_by_ik27=gt_by_ik27,
            raw_ids=raw_ids,
            official_series=official_series,
            max_abs_spearman=max_abs_spearman,
            max_series_adj_diff=max_series_adj_diff,
        )
        seen_perms.add(perm)
        repeat_stats[f"repeat{rid}"] = stat
    if len(seen_perms) != len(repeat_ids):
        raise ValueError(f"{task_key} repeats must produce pairwise distinct permutations.")
    hit_count = sum(1 for r in gt_rows if r["is_hit"] == "True")
    expected_hits = cfg.get("expected_hits")
    if expected_hits is not None and hit_count != int(expected_hits):
        raise ValueError(f"{task_key} expected {int(expected_hits)} hits, got {hit_count}.")
    return {
        "pool_size": expected_size,
        "repeat_count": len(repeat_ids),
        "hit_count": hit_count,
        "repeats": repeat_stats,
    }


def _verify_t5_dev_split(paths: Any, priv_mf: dict[str, Any]) -> dict[str, Any]:
    dev_path = paths.private_gt / "t5_openadmet_hlm" / "dev_train_3759.csv"
    if not dev_path.is_file():
        raise FileNotFoundError(f"Missing T5 dev train split: {dev_path}")
    dev_rows = _read_csv_dicts(dev_path)
    t5_gt_rows = _read_csv_dicts(paths.private_gt / "t5_openadmet_hlm" / "ground_truth.csv")
    dev_27 = {r["inchikey_27"] for r in dev_rows}
    dev_14 = {r["inchikey_14"] for r in dev_rows}
    gt_27 = {r["inchikey_27"] for r in t5_gt_rows}
    gt_14 = {r["inchikey_14"] for r in t5_gt_rows}
    if dev_27 & gt_27 or dev_14 & gt_14:
        raise ValueError("Overlap detected between private dev_train_3759 and T5 test pool.")
    dev_meta = priv_mf.get("metadata", {}).get("dev_train_3759", {})
    if not dev_meta or int(dev_meta.get("row_count", 0)) != len(dev_rows):
        raise ValueError("Manifest metadata for dev_train_3759 missing or row count mismatch.")
    return dev_meta


def verify_stage1_isolation(
    data_root: Path | str,
    tasks_cfg: dict[str, Any],
    *,
    max_abs_spearman: float = 0.15,
    max_series_adj_diff: float = 0.12,
) -> dict[str, Any]:
    """Verify physical isolation, SHA-256 manifests, zero leakage, and shuffle independence."""
    paths = load_data_paths(data_root=data_root)
    proc_mf, proc_count = _verify_manifest_files(
        paths.processed, paths.processed / "stage1_processed_manifest.json"
    )
    priv_mf, priv_count = _verify_manifest_files(
        paths.private_gt, paths.private_gt / "stage1_private_manifest.json"
    )
    expected_proc_set = {item["rel_path"] for item in proc_mf["files"]}
    actual_proc_set = {
        p.relative_to(paths.processed).as_posix()
        for p in paths.processed.rglob("*")
        if p.is_file() and p.name != "stage1_processed_manifest.json"
    }
    if actual_proc_set != expected_proc_set:
        extra = sorted(actual_proc_set - expected_proc_set)
        raise ValueError(f"Unexpected unlisted files found in processed/: {extra}")

    repeat_ids = [int(spec["repeat_id"]) for spec in tasks_cfg["protocol"]["repeat_seeds"]]
    proc_mf_text = (paths.processed / "stage1_processed_manifest.json").read_text(encoding="utf-8")
    task_results = {
        task_key: _verify_task_isolation(
            paths=paths,
            task_key=task_key,
            cfg=cfg,
            repeat_ids=repeat_ids,
            proc_mf_text=proc_mf_text,
            max_abs_spearman=max_abs_spearman,
            max_series_adj_diff=max_series_adj_diff,
        )
        for task_key, cfg in tasks_cfg["tasks"].items()
    }
    dev_meta = _verify_t5_dev_split(paths, priv_mf)
    return {
        "status": "PASSED",
        "processed_files_verified": proc_count,
        "private_files_verified": priv_count,
        "t5_dev_train_overlap_27": 0,
        "t5_dev_train_overlap_14": 0,
        "t5_dev_train_metadata": dev_meta,
        "tasks": task_results,
    }
