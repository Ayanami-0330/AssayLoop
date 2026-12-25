"""Backend chemical clustering, calibration metrics, label-free selection, and OOD analysis."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Any, Sequence

BUTINA_CUTOFFS = (0.30, 0.40, 0.50, 0.60, 0.65)
# In achiral ECFP4 (Morgan2, 2048-bit) space, distance 0.55-0.75 (mean intra-cluster
# pairwise Tanimoto 0.25-0.45) captures macro chemotype/series granularity aligned with
# pharmaceutical SERIES_ID (T1/T2) and Step 1 coarse chemotype clustering.
AGGLOM_CUTOFFS = (0.55, 0.60, 0.65, 0.70, 0.75)
PRIMARY_CLUSTERING_PREFIX = "agg_avg_"
LEAKAGE_THRESHOLDS = (0.50, 0.60, 0.70)
GUARDRAIL_MAX_SINGLETON_FRACTION = 0.25
GUARDRAIL_MIN_SIZE15_COVERAGE = 0.50
GUARDRAIL_MIN_SIZE15_CLUSTERS = 5
GUARDRAIL_MAX_LARGEST_FRACTION = 0.50
_QUANTILES = (("p10", 0.10), ("p25", 0.25), ("p50", 0.50), ("p75", 0.75), ("p90", 0.90))


def _linear_quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {name: None for name, _ in _QUANTILES}
    ordered = sorted(values)
    out: dict[str, float | None] = {}
    for name, q in _QUANTILES:
        if len(ordered) == 1:
            out[name] = float(ordered[0])
            continue
        pos = q * (len(ordered) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        out[name] = float(ordered[lo] * (1.0 - (pos - lo)) + ordered[hi] * (pos - lo))
    return out


def compute_ari(labels_true: Sequence[str], labels_pred: Sequence[str]) -> float:
    """Compute exact Hubert-Arabie Adjusted Rand Index in pure Python."""
    if len(labels_true) != len(labels_pred):
        raise ValueError("Label sequences must have equal length.")
    n_items = len(labels_true)
    if n_items < 2:
        return 1.0
    total_pairs = math.comb(n_items, 2)
    joint = Counter(zip(labels_true, labels_pred))
    true_cnt = Counter(labels_true)
    pred_cnt = Counter(labels_pred)
    sum_joint = sum(math.comb(c, 2) for c in joint.values())
    sum_true = sum(math.comb(c, 2) for c in true_cnt.values())
    sum_pred = sum(math.comb(c, 2) for c in pred_cnt.values())
    expected = (sum_true * sum_pred) / total_pairs
    max_index = 0.5 * (sum_true + sum_pred)
    denom = max_index - expected
    if denom == 0.0:
        return 1.0 if sum_joint == expected else 0.0
    return (sum_joint - expected) / denom


def _entropy(counts: Sequence[int], total: int) -> float:
    return -sum((c / total) * math.log(c / total) for c in counts if c > 0)


def compute_nmi_and_v_measure(
    labels_true: Sequence[str],
    labels_pred: Sequence[str],
) -> dict[str, float]:
    """Compute exact NMI, homogeneity, completeness, and V-measure in pure Python."""
    if len(labels_true) != len(labels_pred):
        raise ValueError("Label sequences must have equal length.")
    total = len(labels_true)
    if total == 0:
        return {"nmi": 0.0, "homogeneity": 0.0, "completeness": 0.0, "v_measure": 0.0}
    true_cnt = Counter(labels_true)
    pred_cnt = Counter(labels_pred)
    joint = Counter(zip(labels_true, labels_pred))
    h_true = _entropy(list(true_cnt.values()), total)
    h_pred = _entropy(list(pred_cnt.values()), total)
    mi = sum(
        (c / total) * math.log((c * total) / (true_cnt[t] * pred_cnt[p]))
        for (t, p), c in joint.items()
        if c > 0
    )
    mi = max(mi, 0.0)
    h_true_given_pred = max(h_true - mi, 0.0)
    h_pred_given_true = max(h_pred - mi, 0.0)
    homogeneity = 1.0 if h_true == 0.0 else max(0.0, 1.0 - (h_true_given_pred / h_true))
    completeness = 1.0 if h_pred == 0.0 else max(0.0, 1.0 - (h_pred_given_true / h_pred))
    if homogeneity + completeness == 0.0:
        v_measure = 0.0
    else:
        v_measure = 2.0 * homogeneity * completeness / (homogeneity + completeness)
    nmi = 1.0 if (h_true + h_pred) == 0.0 else (2.0 * mi) / (h_true + h_pred)
    return {
        "nmi": nmi,
        "homogeneity": homogeneity,
        "completeness": completeness,
        "v_measure": v_measure,
    }


def compute_mean_silhouette(
    labels: Sequence[str],
    sim_matrix: Sequence[Sequence[float]],
) -> float:
    """Compute exact mean Silhouette score on symmetric clipped Tanimoto distances."""
    n_items = len(labels)
    if n_items != len(sim_matrix):
        raise ValueError("labels length must match sim_matrix row count.")
    for row in sim_matrix:
        if len(row) != n_items:
            raise ValueError("sim_matrix must be a square 2D matrix.")
    if n_items < 2:
        return -1.0

    label_to_cid: dict[str, int] = {}
    cids: list[int] = []
    cluster_sizes: list[int] = []
    for lbl in labels:
        cid = label_to_cid.get(lbl)
        if cid is None:
            cid = len(cluster_sizes)
            label_to_cid[lbl] = cid
            cluster_sizes.append(0)
        cids.append(cid)
        cluster_sizes[cid] += 1

    n_clusters = len(cluster_sizes)
    if n_clusters < 2 or n_clusters >= n_items:
        return -1.0

    total_s = 0.0
    for i in range(n_items):
        ci = cids[i]
        own_size = cluster_sizes[ci]
        if own_size == 1:
            continue
        row_i = sim_matrix[i]
        sums = [0.0] * n_clusters
        for j in range(n_items):
            if j == i:
                continue
            sym_sim = 0.5 * (float(row_i[j]) + float(sim_matrix[j][i]))
            dist = min(1.0, max(0.0, 1.0 - sym_sim))
            sums[cids[j]] += dist
        a_i = sums[ci] / (own_size - 1)
        b_i = min(sums[c] / cluster_sizes[c] for c in range(n_clusters) if c != ci)
        denom = max(a_i, b_i)
        if denom > 0.0:
            total_s += (b_i - a_i) / denom
    return total_s / n_items


def summarize_structural_partition(
    labels: Sequence[str],
    sim_matrix: Sequence[Sequence[float]],
    *,
    leakage_thresholds: Sequence[float] = LEAKAGE_THRESHOLDS,
    min_series_size: int = 15,
) -> dict[str, Any]:
    """Compute pure label-free structural quality, Silhouette, leakage, and NN diagnostics."""
    n_items = len(labels)
    if n_items != len(sim_matrix):
        raise ValueError("labels length must match sim_matrix row count.")
    counts = Counter(labels)
    sizes = sorted(counts.values(), reverse=True)
    largest_size = sizes[0] if sizes else 0
    singleton_count = sum(1 for sz in sizes if sz == 1)
    small_lt5_items = sum(sz for sz in sizes if sz < 5)
    size15_clusters = [sz for sz in sizes if sz >= min_series_size]
    size15_items = sum(size15_clusters)

    per_intra: list[float | None] = []
    per_inter: list[float | None] = []
    intra_vals: list[float] = []
    inter_vals: list[float] = []
    inversion_count = 0
    compared_count = 0
    for i in range(n_items):
        row = sim_matrix[i]
        lbl_i = labels[i]
        best_intra: float | None = None
        best_inter: float | None = None
        for j in range(n_items):
            if j == i:
                continue
            sim = float(row[j])
            if labels[j] == lbl_i:
                best_intra = sim if best_intra is None or sim > best_intra else best_intra
            else:
                best_inter = sim if best_inter is None or sim > best_inter else best_inter
        per_intra.append(best_intra)
        per_inter.append(best_inter)
        if best_intra is not None:
            intra_vals.append(best_intra)
        if best_inter is not None:
            inter_vals.append(best_inter)
        if best_intra is not None and best_inter is not None:
            compared_count += 1
            if best_inter > best_intra:
                inversion_count += 1

    leakage_rates = {
        f"{thr:.2f}": (
            sum(1 for val in per_inter if val is not None and val >= thr) / n_items
            if n_items
            else 0.0
        )
        for thr in leakage_thresholds
    }
    return {
        "n_items": n_items,
        "n_clusters": len(sizes),
        "silhouette_score": compute_mean_silhouette(labels, sim_matrix),
        "largest_cluster_size": largest_size,
        "largest_cluster_fraction": largest_size / n_items if n_items else 0.0,
        "median_cluster_size": float(statistics.median(sizes)) if sizes else 0.0,
        "singleton_count": singleton_count,
        "singleton_fraction": singleton_count / n_items if n_items else 0.0,
        "small_cluster_lt5_item_count": small_lt5_items,
        "small_cluster_lt5_fraction": small_lt5_items / n_items if n_items else 0.0,
        "size_ge_15_cluster_count": len(size15_clusters),
        "size_ge_15_coverage": size15_items / n_items if n_items else 0.0,
        "nn_intra_quantiles": _linear_quantiles(intra_vals),
        "nn_inter_quantiles": _linear_quantiles(inter_vals),
        "inter_leakage_rates": leakage_rates,
        "nn_inversion_count": inversion_count,
        "nn_inversion_rate": inversion_count / compared_count if compared_count else 0.0,
        "per_item_nn_intra": per_intra,
        "per_item_nn_inter": per_inter,
    }


def select_primary_clustering(
    structural_summaries: dict[str, dict[str, Any]],
    *,
    candidate_prefix: str = PRIMARY_CLUSTERING_PREFIX,
    guardrails: dict[str, float | int] | None = None,
) -> dict[str, Any]:
    """Select macro series cutoff in one clustering family by max mean Silhouette."""
    g = guardrails or {}
    max_singleton = float(g.get("max_singleton_fraction", GUARDRAIL_MAX_SINGLETON_FRACTION))
    min_size15_cov = float(g.get("min_size_ge_15_coverage", GUARDRAIL_MIN_SIZE15_COVERAGE))
    min_size15_cnt = int(g.get("min_size_ge_15_cluster_count", GUARDRAIL_MIN_SIZE15_CLUSTERS))
    max_largest = float(g.get("max_largest_cluster_fraction", GUARDRAIL_MAX_LARGEST_FRACTION))
    candidates = {
        method: summary
        for method, summary in sorted(structural_summaries.items())
        if method.startswith(candidate_prefix)
    }
    if not candidates:
        raise ValueError(f"No structural summaries match candidate_prefix='{candidate_prefix}'.")
    ranked: list[dict[str, Any]] = []
    for method, summary in candidates.items():
        silhouette = float(summary["silhouette_score"])
        size15_cov = float(summary["size_ge_15_coverage"])
        leak_060 = float(summary["inter_leakage_rates"]["0.60"])
        inversion = float(summary["nn_inversion_rate"])
        singleton_frac = float(summary["singleton_fraction"])
        size15_cnt = int(summary["size_ge_15_cluster_count"])
        largest_frac = float(summary["largest_cluster_fraction"])
        checks = {
            "singleton_fraction_le_limit": singleton_frac <= max_singleton,
            "size_ge_15_coverage_ge_limit": size15_cov >= min_size15_cov,
            "size_ge_15_cluster_count_ge_limit": size15_cnt >= min_size15_cnt,
            "largest_cluster_fraction_le_limit": largest_frac <= max_largest,
        }
        passed_cnt = sum(1 for ok in checks.values() if ok)
        admissible = passed_cnt == len(checks)
        ranked.append(
            {
                "method": method,
                "admissible": admissible,
                "guardrails_passed": passed_cnt,
                "guardrails": checks,
                "silhouette_score": silhouette,
                "size_ge_15_cluster_count": size15_cnt,
                "size_ge_15_coverage": size15_cov,
                "largest_cluster_fraction": largest_frac,
                "singleton_fraction": singleton_frac,
                "inter_leakage_rate_060": leak_060,
                "nn_inversion_rate": inversion,
            }
        )
    ranked.sort(
        key=lambda row: (
            -int(row["admissible"]),
            -int(row["guardrails_passed"]),
            -float(row["silhouette_score"]),
            str(row["method"]),
        )
    )
    admissible_count = sum(1 for row in ranked if row["admissible"])
    return {
        "candidate_prefix": candidate_prefix,
        "candidate_count": len(ranked),
        "selected_method": str(ranked[0]["method"]),
        "selected_silhouette": float(ranked[0]["silhouette_score"]),
        "admissible_count": admissible_count,
        "selection_mode": "admissible_best" if admissible_count > 0 else "guardrail_fallback",
        "selection_criterion": "max_mean_silhouette_under_guardrails",
        "guardrail_thresholds": {
            "max_singleton_fraction": max_singleton,
            "min_size_ge_15_coverage": min_size15_cov,
            "min_size_ge_15_cluster_count": min_size15_cnt,
            "max_largest_cluster_fraction": max_largest,
        },
        "ranking": ranked,
    }


def summarize_cluster_hit_distribution(
    labels: Sequence[str],
    hit_flags: Sequence[bool],
    *,
    min_series_size: int = 15,
    min_series_hits: int = 5,
) -> dict[str, Any]:
    """Post-selection hit-label summary for Stage 3 statistical power readiness."""
    if len(labels) != len(hit_flags):
        raise ValueError("labels and hit_flags must have equal length.")
    total_n = len(labels)
    total_hits = sum(1 for flag in hit_flags if flag)
    totals: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for lbl, is_hit in zip(labels, hit_flags):
        totals[lbl] += 1
        if is_hit:
            hits[lbl] += 1
    clusters = sorted(
        (
            {
                "cluster_id": cid,
                "size": totals[cid],
                "hits": hits[cid],
                "hit_rate": hits[cid] / totals[cid] if totals[cid] else 0.0,
                "meets_within_series_gate": (
                    totals[cid] >= min_series_size and hits[cid] >= min_series_hits
                ),
            }
            for cid in totals
        ),
        key=lambda row: (-int(row["size"]), str(row["cluster_id"])),
    )
    large = [c for c in clusters if int(c["size"]) >= min_series_size]
    within_ok = [c for c in clusters if bool(c["meets_within_series_gate"])]
    zero_hit_large = [c for c in large if int(c["hits"]) == 0]
    return {
        "n_items": total_n,
        "total_hits": total_hits,
        "n_clusters": len(clusters),
        "large_cluster_count": len(large),
        "large_cluster_coverage": sum(int(c["size"]) for c in large) / total_n if total_n else 0.0,
        "within_series_gate_cluster_count": len(within_ok),
        "within_series_gate_coverage": (
            sum(int(c["size"]) for c in within_ok) / total_n if total_n else 0.0
        ),
        "zero_hit_large_cluster_count": len(zero_hit_large),
        "clusters": clusters,
    }


def _canonical_relabel(
    ordered_keys: Sequence[str],
    raw_labels: Sequence[str],
    prefix: str,
) -> dict[str, str]:
    groups: dict[str, list[str]] = {}
    for key, lbl in zip(ordered_keys, raw_labels):
        groups.setdefault(lbl, []).append(key)
    ranked_groups = sorted(groups.values(), key=lambda members: (-len(members), min(members)))
    mapping: dict[str, str] = {}
    for idx, members in enumerate(ranked_groups, start=1):
        cid = f"{prefix}_{idx:03d}"
        for key in members:
            mapping[key] = cid
    return mapping


def _reorder_by_inchikey(
    keys: Sequence[str],
    sim_matrix: Sequence[Sequence[float]],
) -> tuple[list[str], list[list[float]]]:
    order = sorted(range(len(keys)), key=lambda idx: keys[idx])
    ordered_keys = [keys[i] for i in order]
    ordered_sim = [[float(sim_matrix[i][j]) for j in order] for i in order]
    return ordered_keys, ordered_sim


def prepare_distance_matrix(sim_matrix: Sequence[Sequence[float]]) -> Any:
    """Build a symmetric [0, 1] distance matrix with exact zero diagonal."""
    import numpy as np

    sim = np.asarray(sim_matrix, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError("sim_matrix must be a square 2D matrix.")
    sym_sim = 0.5 * (sim + sim.T)
    dist = np.clip(1.0 - sym_sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    return dist


def to_lower_triangular_dists(dist_matrix: Any) -> list[float]:
    """Flatten distance matrix in RDKit Butina lower-triangular row-major order."""
    n_items = int(dist_matrix.shape[0])
    return [float(dist_matrix[i, j]) for i in range(1, n_items) for j in range(i)]


def to_upper_triangular_dists(dist_matrix: Any) -> Any:
    """Flatten distance matrix in SciPy upper-triangular row-major condensed vector order."""
    from scipy.spatial.distance import squareform

    return squareform(dist_matrix, checks=True)


def compute_morgan_tanimoto_matrix(
    items: Sequence[tuple[str, str]],
    *,
    radius: int = 2,
    fp_size: int = 2048,
) -> tuple[list[str], list[list[float]]]:
    """Compute exact symmetric achiral Morgan Tanimoto similarity ordered by inchikey_27."""
    from rdkit import Chem
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    ordered = sorted(items, key=lambda pair: pair[0])
    keys = [pair[0] for pair in ordered]
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fp_size,
        includeChirality=False,
    )
    fps = []
    for ik27, smi in ordered:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse standardized SMILES for '{ik27}'.")
        fps.append(generator.GetFingerprint(mol))
    n_items = len(fps)
    matrix: list[list[float]] = []
    for i in range(n_items):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        matrix.append([float(val) for val in sims])
    return keys, matrix


def cluster_murcko_scaffolds(
    items: Sequence[tuple[str, str, str]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Compute stereochemistry-stripped exact and generic Bemis-Murcko scaffold clusters."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    ordered = sorted(items, key=lambda triple: triple[0])
    exact_map: dict[str, str] = {}
    generic_map: dict[str, str] = {}
    for ik27, ik14, smi in ordered:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse standardized SMILES for '{ik27}'.")
        work_mol = Chem.Mol(mol)
        Chem.RemoveStereochemistry(work_mol)
        scaf = MurckoScaffold.GetScaffoldForMol(work_mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            acyclic_id = f"ACYCLIC_{ik14}"
            exact_map[ik27] = acyclic_id
            generic_map[ik27] = acyclic_id
            continue
        Chem.RemoveStereochemistry(scaf)
        exact_smi = Chem.MolToSmiles(scaf, isomericSmiles=False, canonical=True)
        if not exact_smi:
            acyclic_id = f"ACYCLIC_{ik14}"
            exact_map[ik27] = acyclic_id
            generic_map[ik27] = acyclic_id
            continue
        gen_scaf = MurckoScaffold.MakeScaffoldGeneric(scaf)
        Chem.RemoveStereochemistry(gen_scaf)
        gen_smi = Chem.MolToSmiles(gen_scaf, isomericSmiles=False, canonical=True)
        exact_map[ik27] = exact_smi
        generic_map[ik27] = gen_smi or exact_smi
    return exact_map, generic_map


def cluster_butina(
    keys: Sequence[str],
    sim_matrix: Sequence[Sequence[float]],
    *,
    dist_cutoff: float,
) -> dict[str, str]:
    """Run deterministic RDKit Butina clustering using lower-triangular distance order."""
    from rdkit.ML.Cluster import Butina

    ordered_keys, ordered_sim = _reorder_by_inchikey(keys, sim_matrix)
    n_items = len(ordered_keys)
    if n_items == 0:
        return {}
    dist_matrix = prepare_distance_matrix(ordered_sim)
    lower_dists = to_lower_triangular_dists(dist_matrix)
    clusters = Butina.ClusterData(lower_dists, n_items, dist_cutoff, isDistData=True)
    raw_labels = [""] * n_items
    for cid, member_idxs in enumerate(clusters):
        for idx in member_idxs:
            raw_labels[idx] = f"RAW_{cid}"
    prefix = f"BUT{int(round(dist_cutoff * 100)):02d}"
    return _canonical_relabel(ordered_keys, raw_labels, prefix)


def cluster_agglomerative_tanimoto(
    keys: Sequence[str],
    sim_matrix: Sequence[Sequence[float]],
    *,
    dist_cutoff: float,
    linkage_method: str = "average",
) -> dict[str, str]:
    """Run SciPy hierarchical clustering using upper-triangular squareform distances."""
    from scipy.cluster.hierarchy import fcluster
    from scipy.cluster.hierarchy import linkage

    ordered_keys, ordered_sim = _reorder_by_inchikey(keys, sim_matrix)
    n_items = len(ordered_keys)
    if n_items == 0:
        return {}
    if n_items == 1:
        tag = "AVG" if linkage_method == "average" else "CMP"
        return {ordered_keys[0]: f"{tag}{int(round(dist_cutoff * 100)):02d}_001"}
    dist_matrix = prepare_distance_matrix(ordered_sim)
    condensed = to_upper_triangular_dists(dist_matrix)
    tree = linkage(condensed, method=linkage_method)
    raw_ids = [f"RAW_{int(lbl)}" for lbl in fcluster(tree, t=dist_cutoff, criterion="distance")]
    tag = "AVG" if linkage_method == "average" else "CMP"
    prefix = f"{tag}{int(round(dist_cutoff * 100)):02d}"
    return _canonical_relabel(ordered_keys, raw_ids, prefix)


def run_clustering_method_grid(
    items: Sequence[tuple[str, str, str]],
    sim_matrix: Sequence[Sequence[float]],
    *,
    butina_cutoffs: Sequence[float] = BUTINA_CUTOFFS,
    agglom_cutoffs: Sequence[float] = AGGLOM_CUTOFFS,
) -> tuple[list[str], list[list[float]], dict[str, dict[str, str]]]:
    """Execute the full Murcko, Butina, and agglomerative clustering grid in canonical order."""
    ordered_items = sorted(items, key=lambda triple: triple[0])
    keys = [triple[0] for triple in ordered_items]
    input_keys = [triple[0] for triple in items]
    canon_keys, canon_sim = _reorder_by_inchikey(input_keys, sim_matrix)
    if canon_keys != keys:
        raise ValueError("items and sim_matrix must represent the same unique inchikey_27 set.")
    murcko_exact, murcko_generic = cluster_murcko_scaffolds(ordered_items)
    methods: dict[str, dict[str, str]] = {
        "murcko_exact": murcko_exact,
        "murcko_generic": murcko_generic,
    }
    for cutoff in butina_cutoffs:
        name = f"butina_d{int(round(cutoff * 100)):02d}"
        methods[name] = cluster_butina(canon_keys, canon_sim, dist_cutoff=cutoff)
    for cutoff in agglom_cutoffs:
        tag = f"{int(round(cutoff * 100)):02d}"
        methods[f"agg_avg_d{tag}"] = cluster_agglomerative_tanimoto(
            canon_keys, canon_sim, dist_cutoff=cutoff, linkage_method="average"
        )
        methods[f"agg_comp_d{tag}"] = cluster_agglomerative_tanimoto(
            canon_keys, canon_sim, dist_cutoff=cutoff, linkage_method="complete"
        )
    return canon_keys, canon_sim, methods


def compute_cross_set_nn_similarity(
    query_items: Sequence[tuple[str, str]],
    ref_items: Sequence[tuple[str, str]],
    *,
    radius: int = 2,
    fp_size: int = 2048,
) -> dict[str, float]:
    """Compute max achiral Morgan Tanimoto similarity from each query item to a reference set."""
    from rdkit import Chem
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fp_size,
        includeChirality=False,
    )
    ref_fps = []
    for ik27, smi in sorted(ref_items, key=lambda pair: pair[0]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse reference SMILES for '{ik27}'.")
        ref_fps.append(generator.GetFingerprint(mol))
    result: dict[str, float] = {}
    for ik27, smi in sorted(query_items, key=lambda pair: pair[0]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse query SMILES for '{ik27}'.")
        q_fp = generator.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(q_fp, ref_fps)
        result[ik27] = max((float(val) for val in sims), default=0.0)
    return result


def summarize_similarity_quantiles(values: Sequence[float]) -> dict[str, Any]:
    """Summarize a similarity vector with count, mean, and linear quantiles."""
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)) if values else 0.0,
        "quantiles": _linear_quantiles(values),
    }
