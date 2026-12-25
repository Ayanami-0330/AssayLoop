"""Dataset-specific Stage 1 diagnostics for T5 censoring/regime shift and T1/T2 chemistry."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

from assayloop.data.audit import StandardizedRecord
from assayloop.data.chemistry import AssayMeasurement, parse_assay_measurement
from assayloop.utils.common import parse_numeric_id

DEFAULT_ZERO_TOL = 1e-12
DEFAULT_FLOOR_TOL = 1e-9
DEFAULT_T5_REGIME_CUTOFF_ID = "E-0021088"
_QUANTILES = (
    ("min", 0.0),
    ("p05", 0.05),
    ("p10", 0.10),
    ("p15", 0.15),
    ("p20", 0.20),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("p95", 0.95),
    ("max", 1.0),
)


def _index_unique_rows(
    rows: Sequence[dict[str, str]],
    id_col: str,
    target_col: str,
    *,
    source_name: str,
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for idx, row in enumerate(rows):
        rid = (row.get(id_col) or "").strip()
        if not rid:
            raise ValueError(f"Empty identifier in {source_name} at row index {idx}.")
        if rid in mapping:
            raise ValueError(f"Duplicate identifier '{rid}' detected in {source_name}.")
        mapping[rid] = (row.get(target_col) or "").strip()
    return mapping


def _raw_hlm_category(raw_text: str, zero_tol: float) -> str:
    cleaned = " ".join(raw_text.strip().split())
    if not cleaned:
        return "raw_missing"
    meas = parse_assay_measurement(cleaned)
    if meas.is_censored:
        return meas.raw_text
    if abs(meas.numeric_value) <= zero_tol:
        return "zero_numeric"
    if meas.numeric_value > 0.0:
        return "positive_numeric"
    return f"negative_numeric:{meas.raw_text}"


def _linear_percentile(sorted_vals: Sequence[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def compute_censored_pool_quantiles(
    measurements: Sequence[AssayMeasurement],
    quantile_levels: Sequence[float],
) -> list[dict[str, Any]]:
    """Compute exact full-precision quantiles strictly inside the uncensored interior."""
    n_total = len(measurements)
    if n_total == 0:
        raise ValueError("measurements must be non-empty.")
    left_censored = [m for m in measurements if m.modifier == "<"]
    right_censored = [m for m in measurements if m.modifier == ">"]
    exact_sorted = sorted(m.numeric_value for m in measurements if m.is_exact)
    n_left = len(left_censored)
    n_right = len(right_censored)
    max_left_bound = max((m.numeric_value for m in left_censored), default=None)
    min_right_bound = min((m.numeric_value for m in right_censored), default=None)

    ordered: list[tuple[float, bool]] = [
        (float("-inf"), False) for _ in range(n_left)
    ]
    ordered.extend((val, True) for val in exact_sorted)
    ordered.extend((float("inf"), False) for _ in range(n_right))

    results: list[dict[str, Any]] = []
    for q in quantile_levels:
        qf = float(q)
        if not 0.0 < qf < 1.0:
            raise ValueError(f"Quantile level {qf} must lie strictly in (0, 1).")
        pos = qf * (n_total - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        lo_val, lo_exact = ordered[lo]
        hi_val, hi_exact = ordered[hi]
        if not (lo_exact and hi_exact):
            raise ValueError(
                f"Quantile {qf:.2f} falls in the censored boundary zone "
                f"(left_censored={n_left}/{n_total}, right_censored={n_right}/{n_total})."
            )
        threshold = float(lo_val + (pos - lo) * (hi_val - lo_val))
        if max_left_bound is not None and (
            lo_val < max_left_bound or hi_val < max_left_bound
        ):
            raise ValueError(
                f"Quantile {qf:.2f} brackets ({lo_val:.4f}, {hi_val:.4f}) below "
                f"left-censoring bound {max_left_bound} and is undecidable."
            )
        if min_right_bound is not None and (
            lo_val > min_right_bound or hi_val > min_right_bound
        ):
            raise ValueError(
                f"Quantile {qf:.2f} brackets ({lo_val:.4f}, {hi_val:.4f}) above "
                f"right-censoring bound {min_right_bound} and is undecidable."
            )
        results.append({"quantile": qf, "value": threshold})
    return results


def resolve_t5_sensitivity_thresholds(
    test_full_records: Sequence[StandardizedRecord],
    *,
    fixed_thresholds: Sequence[float],
    quantile_levels: Sequence[float],
) -> tuple[tuple[float, ...], list[dict[str, Any]]]:
    """Combine config fixed thresholds with runtime full-precision pool quantiles."""
    if not fixed_thresholds:
        raise ValueError("fixed_thresholds must be non-empty.")
    measurements = [rec.measurement for rec in test_full_records]
    computed = (
        compute_censored_pool_quantiles(measurements, quantile_levels)
        if quantile_levels
        else []
    )
    combined = sorted({float(v) for v in fixed_thresholds} | {r["value"] for r in computed})
    return tuple(combined), computed


def _evaluate_thresholds(
    measurements: Sequence[AssayMeasurement],
    thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    total = len(measurements)
    rows: list[dict[str, Any]] = []
    for cutoff in thresholds:
        counts = Counter(m.evaluate_hit(cutoff, "<=") for m in measurements)
        hits, non_hits, undec = counts["hit"], counts["non_hit"], counts["undecidable"]
        rate = hits / total if total else 0.0
        rows.append(
            {
                "threshold": cutoff,
                "operator": "<=",
                "hit_count": hits,
                "non_hit_count": non_hits,
                "undecidable_count": undec,
                "total_count": total,
                "hit_rate": rate,
                "random_expected_hits_at_40": 40.0 * rate,
                "theoretical_ceiling_at_40": min(hits, 40),
            }
        )
    return rows


def _summarize_pool(
    measurements: Sequence[AssayMeasurement],
    thresholds: Sequence[float],
    *,
    include_quantiles: bool,
) -> dict[str, Any]:
    exact_sorted = (
        sorted(m.numeric_value for m in measurements if m.is_exact)
        if include_quantiles
        else []
    )
    quantiles = (
        {name: _linear_percentile(exact_sorted, q) for name, q in _QUANTILES}
        if exact_sorted
        else {}
    )
    return {
        "count": len(measurements),
        "censored_count": sum(1 for m in measurements if m.is_censored),
        "quantiles": quantiles,
        "candidate_thresholds": _evaluate_thresholds(measurements, thresholds),
    }


def _build_censoring_matrix(
    train_map: dict[str, str],
    test_map: dict[str, str],
    raw_map: dict[str, str],
    zero_tol: float,
) -> tuple[dict[str, dict[str, int]], Counter[str], dict[str, int], dict[str, int], list[str]]:
    matrix: dict[str, dict[str, int]] = {}
    mod_totals: Counter[str] = Counter()
    cens_by_split = {"train_csv": 0, "test_csv": 0, "raw_only": 0}
    meas_by_split = {"train_csv": 0, "test_csv": 0, "raw_only": 0}
    all_cats: set[str] = set()
    for mid, raw_val in raw_map.items():
        if mid in train_map:
            membership, state = "train_csv", ("measured" if train_map[mid] else "missing")
        elif mid in test_map:
            membership, state = "test_csv", ("measured" if test_map[mid] else "missing")
        else:
            membership, state = "raw_only", "missing"
        cat = _raw_hlm_category(raw_val, zero_tol)
        all_cats.add(cat)
        bucket = matrix.setdefault(f"{membership}|{state}", {})
        bucket[cat] = bucket.get(cat, 0) + 1
        if state == "measured":
            meas_by_split[membership] += 1
        if cat.startswith(("<", ">")):
            mod_totals[cat] += 1
            cens_by_split[membership] += 1
    return matrix, mod_totals, cens_by_split, meas_by_split, sorted(all_cats)


def _trace_zero_records(
    recs: Sequence[StandardizedRecord],
    raw_map: dict[str, str],
    zero_tol: float,
    curated_by_27: dict[str, list[dict[str, Any]]],
    curated_by_14: dict[str, list[str]],
) -> list[dict[str, Any]]:
    traced: list[dict[str, Any]] = []
    for rec in recs:
        if rec.measurement.is_exact and abs(rec.target_value) <= zero_tol:
            raw_cat = (
                _raw_hlm_category(raw_map[rec.record_id], zero_tol)
                if rec.record_id in raw_map
                else "absent_from_raw"
            )
            traced.append(
                {
                    "record_id": rec.record_id,
                    "split_target_value": rec.target_value,
                    "raw_id_match_value": raw_map.get(rec.record_id),
                    "raw_value_category": raw_cat,
                    "inchikey_27": rec.inchikey_27,
                    "inchikey_14": rec.inchikey_14,
                    "inchikey_27_curated_matches": curated_by_27.get(rec.inchikey_27 or "", []),
                    "inchikey_14_curated_match_count": len(
                        curated_by_14.get(rec.inchikey_14 or "", [])
                    ),
                }
            )
    return traced


def audit_t5_censoring_and_thresholds(
    train_rows: Sequence[dict[str, str]],
    test_rows: Sequence[dict[str, str]],
    raw_rows: Sequence[dict[str, str]],
    *,
    train_records: Sequence[StandardizedRecord],
    test_full_records: Sequence[StandardizedRecord],
    test_ml_ready_records: Sequence[StandardizedRecord],
    candidate_thresholds: Sequence[float],
    id_col: str = "Molecule Name",
    target_col: str = "HLM CLint",
    zero_tol: float = DEFAULT_ZERO_TOL,
) -> dict[str, Any]:
    """Build 2D censoring cross-tab, trace zero values via curated records, and compare pools."""
    if not candidate_thresholds:
        raise ValueError("candidate_thresholds must be non-empty.")
    train_map = _index_unique_rows(train_rows, id_col, target_col, source_name="t5_train")
    test_map = _index_unique_rows(test_rows, id_col, target_col, source_name="t5_test")
    raw_map = _index_unique_rows(raw_rows, id_col, target_col, source_name="t5_raw")
    matrix, mod_totals, cens_by_split, meas_by_split, cols = _build_censoring_matrix(
        train_map, test_map, raw_map, zero_tol
    )
    curated_by_27: dict[str, list[dict[str, Any]]] = {}
    curated_by_14: dict[str, list[str]] = {}
    for rec in (*train_records, *test_full_records):
        if rec.inchikey_27 and rec.inchikey_14:
            curated_by_27.setdefault(rec.inchikey_27, []).append(
                {"record_id": rec.record_id, "raw_hlm_value": raw_map.get(rec.record_id)}
            )
            curated_by_14.setdefault(rec.inchikey_14, []).append(rec.record_id)
    test_zeros = _trace_zero_records(
        test_ml_ready_records, raw_map, zero_tol, curated_by_27, curated_by_14
    )
    train_zeros = _trace_zero_records(
        train_records, raw_map, zero_tol, curated_by_27, curated_by_14
    )
    rates: dict[str, dict[str, Any]] = {}
    for membership in ("train_csv", "test_csv"):
        total_mem = meas_by_split[membership] + cens_by_split[membership]
        rates[membership] = {
            "measured_count": meas_by_split[membership],
            "censored_missing_count": cens_by_split[membership],
            "total_measured_plus_censored": total_mem,
            "censored_share": cens_by_split[membership] / total_mem if total_mem else 0.0,
        }
    tr_all = [r.measurement for r in train_records]
    te_782 = [r.measurement for r in test_ml_ready_records]
    te_1010 = [r.measurement for r in test_full_records]
    tr_pos = [m for m in tr_all if m.numeric_value > zero_tol]
    te_pos = [m for m in te_782 if m.numeric_value > zero_tol]
    return {
        "raw_total_rows": len(raw_map),
        "train_csv_total_rows": len(train_map),
        "test_csv_total_rows": len(test_map),
        "train_test_id_overlap_count": len(set(train_map) & set(test_map)),
        "censored_total_in_raw": sum(mod_totals.values()),
        "censored_by_modifier": dict(sorted(mod_totals.items())),
        "censored_by_membership": cens_by_split,
        "split_censoring_rates": rates,
        "censoring_matrix_columns": cols,
        "censoring_matrix": {k: matrix[k] for k in sorted(matrix)},
        "test_zero_count": len(test_zeros),
        "test_zero_raw_category_counts": dict(
            Counter(z["raw_value_category"] for z in test_zeros)
        ),
        "test_zero_records": test_zeros,
        "train_zero_count": len(train_zeros),
        "train_zero_raw_category_counts": dict(
            Counter(z["raw_value_category"] for z in train_zeros)
        ),
        "distributions": {
            "train_all_measured": _summarize_pool(
                tr_all, candidate_thresholds, include_quantiles=True
            ),
            "train_positive_only": _summarize_pool(
                tr_pos, candidate_thresholds, include_quantiles=True
            ),
            "test_ml_ready_782": _summarize_pool(
                te_782, candidate_thresholds, include_quantiles=True
            ),
            "test_positive_767": _summarize_pool(
                te_pos, candidate_thresholds, include_quantiles=True
            ),
            "test_full_1010": _summarize_pool(
                te_1010, candidate_thresholds, include_quantiles=False
            ),
        },
    }


def audit_t5_regime_shift(
    test_ml_ready_records: Sequence[StandardizedRecord],
    test_full_records: Sequence[StandardizedRecord],
    *,
    thresholds: Sequence[float],
    cutoff_id: str = DEFAULT_T5_REGIME_CUTOFF_ID,
) -> dict[str, Any]:
    """Compare pre- vs post-cutoff hit rates across the 782 subset and full 1,010 test pool."""
    if not thresholds:
        raise ValueError("thresholds must be non-empty.")
    cutoff_num = parse_numeric_id(cutoff_id)

    def _compare(records: Sequence[StandardizedRecord]) -> dict[str, Any]:
        pre = [r.measurement for r in records if parse_numeric_id(r.record_id) <= cutoff_num]
        post = [r.measurement for r in records if parse_numeric_id(r.record_id) > cutoff_num]
        pre_evals = _evaluate_thresholds(pre, thresholds)
        post_evals = _evaluate_thresholds(post, thresholds)
        rows = []
        for pre_r, post_r in zip(pre_evals, post_evals):
            ratio = pre_r["hit_rate"] / post_r["hit_rate"] if post_r["hit_rate"] > 0.0 else None
            rows.append(
                {
                    "threshold": pre_r["threshold"],
                    "pre_hits": pre_r["hit_count"],
                    "pre_total": pre_r["total_count"],
                    "pre_rate": pre_r["hit_rate"],
                    "post_hits": post_r["hit_count"],
                    "post_total": post_r["total_count"],
                    "post_rate": post_r["hit_rate"],
                    "undecidable_count": pre_r["undecidable_count"] + post_r["undecidable_count"],
                    "pre_to_post_ratio": ratio,
                }
            )
        return {
            "pre_total": len(pre),
            "post_total": len(post),
            "pre_censored": sum(1 for m in pre if m.is_censored),
            "post_censored": sum(1 for m in post if m.is_censored),
            "thresholds": rows,
        }

    return {
        "cutoff_id": cutoff_id,
        "test_ml_ready_782": _compare(test_ml_ready_records),
        "test_full_1010": _compare(test_full_records),
    }


def summarize_racemate_triplets(
    ambiguous_groups: Sequence[dict[str, Any]],
    *,
    margin: float = 0.15,
) -> dict[str, Any]:
    """Verify whether unspecified entries in 3-entity chiral triplets sit between enantiomers."""
    triplets: list[dict[str, Any]] = []
    in_interval = 0
    strictly_between = 0
    for grp in ambiguous_groups:
        if grp["reason"] != "chiral_vs_unspecified_stereo" or grp["entity_count"] != 3:
            continue
        spec = [
            e
            for e in grp["entities"]
            if e["stereo_profile"]["spec_status"] == "fully_specified"
        ]
        unspec = [
            e
            for e in grp["entities"]
            if e["stereo_profile"]["spec_status"] == "unspecified"
        ]
        if len(spec) != 2 or len(unspec) != 1:
            continue
        vals = (spec[0]["target_mean"], spec[1]["target_mean"], unspec[0]["target_mean"])
        if any(v is None for v in vals):
            continue
        lo, hi, mid = min(vals[0], vals[1]), max(vals[0], vals[1]), vals[2]
        within = (lo - margin) <= mid <= (hi + margin)
        strict = lo <= mid <= hi
        in_interval += int(within)
        strictly_between += int(strict)
        triplets.append(
            {
                "inchikey_14": grp["inchikey_14"],
                "specified_ids": [spec[0]["record_ids"][0], spec[1]["record_ids"][0]],
                "unspecified_id": unspec[0]["record_ids"][0],
                "specified_low": lo,
                "specified_high": hi,
                "unspecified_value": mid,
                "within_margin": within,
                "strictly_between": strict,
            }
        )
    count = len(triplets)
    return {
        "margin": margin,
        "triplet_count": count,
        "in_interval_count": in_interval,
        "in_interval_fraction": in_interval / count if count else 0.0,
        "strictly_between_count": strictly_between,
        "triplets": triplets,
    }


def audit_target_pileup(
    records: Sequence[StandardizedRecord],
    *,
    target_value: float = 4.0,
    tol: float = DEFAULT_FLOOR_TOL,
) -> dict[str, Any]:
    """Summarize target value pileup near a numeric floor including IEEE-754 offsets."""
    values = [r.target_value for r in records]
    near = [r for r in records if abs(r.target_value - target_value) <= tol]
    offsets = [
        {"record_id": r.record_id, "target_value": r.target_value, "series_id": r.series_id}
        for r in near
        if r.target_value != target_value
    ]
    s_tot = Counter(r.series_id or "UNASSIGNED" for r in records)
    s_near = Counter(r.series_id or "UNASSIGNED" for r in near)
    by_series = sorted(
        (
            {
                "series_id": key,
                "total": s_tot[key],
                "near_target_count": s_near[key],
                "near_target_fraction": s_near[key] / s_tot[key] if s_tot[key] else 0.0,
            }
            for key in s_tot
        ),
        key=lambda item: (-item["near_target_count"], item["series_id"]),
    )
    return {
        "target_value": target_value,
        "tolerance": tol,
        "total_records": len(values),
        "near_target_count": len(near),
        "near_target_fraction": len(near) / len(values) if values else 0.0,
        "exact_target_count": sum(1 for v in values if v == target_value),
        "float_offset_count": len(offsets),
        "float_offset_records": offsets,
        "below_target_count": sum(1 for v in values if v < target_value - tol),
        "min_value": min(values) if values else None,
        "smallest_values_above_target": sorted({v for v in values if v > target_value + tol})[:3],
        "by_series": by_series,
    }
