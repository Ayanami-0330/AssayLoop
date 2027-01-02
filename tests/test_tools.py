"""Pure-Python unit and regression tests for Stage 2 tools modules and audit CLI."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from assayloop import get_repo_root, load_pilot_tools
from assayloop.tools.adapters import build_tool_adapter, select_stratified_smoke_subset
from assayloop.tools.adapters.admet import (
    _infer_ph74_ionization,
    _parse_smartcyp_csv,
    classify_varma_eccs_proxy,
)
from assayloop.tools.adapters.boltz2 import (
    format_ligand_pdb_block,
    inspect_boltz_confidence_metrics,
    resolve_chain_msa_paths,
    resolve_cif_chain_indices,
)
from assayloop.tools.adapters.historical_hlm import T5HistHlmLgbmAdapter
from assayloop.tools.gates import (
    align_scores_higher_is_better,
    build_cpu_pruning_manifest,
    compute_pairwise_positive_spearman,
    estimate_prerun_cu_budget,
    evaluate_checkpoint1,
    evaluate_direct_overlap_gate,
    evaluate_failure_rate_gate,
    evaluate_reproducibility_gate,
    evaluate_runtime_gate,
    select_redundant_pruning,
)
from assayloop.tools.leakage import (
    classify_danazol_overlap,
    classify_three_tier_leakage,
    load_target_filtered_snapshot_smiles,
    run_task_leakage_audits,
    standardize_external_smiles_batch,
)
from assayloop.tools.receptors import (
    _count_pdbqt_polar_hydrogens,
    _prepare_cocrystal_ligand_pdbqt,
    _strip_non_coordinate_records,
    check_retained_ion_counts,
    check_zn_his_coordination_geometry,
    compute_shared_docking_box,
    evaluate_receptor_gates,
    extract_chain_sequences_from_pdb,
    extract_cocrystal_ligand_lines,
    measure_ion_distance_to_box,
    measure_removed_buffers_to_ligand,
    parse_pdb_missing_pocket_atoms,
    prepare_and_audit_candidate_receptors,
)
from assayloop.tools.reporting import render_stage2_audit_markdown, write_stage2_audit_reports
from assayloop.tools.sanitizer import (
    _extract_cif_scannable_text,
    audit_tool_output_bundle,
    build_forbidden_token_set,
    sanitize_pdb_whitelist,
    scan_text_for_leaks,
    strip_cif_headers,
    strip_sdf_header,
)
from assayloop.tools.schema import (
    LabelFreeMolecule,
    ToolScoreRow,
    load_label_free_pool,
    load_sanitizer_blacklist_tokens,
    read_tool_output_bundle,
    write_tool_output_bundle,
)
from assayloop.tools.stereo import (
    aggregate_isomer_outcomes,
    run_stereo_census,
    summarize_ambiguous_14_groups,
    summarize_stereo_census,
)


def _load_script_module(script_name: str) -> ModuleType:
    script_path = get_repo_root() / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(
        f"assayloop_stage2_script_{script_path.stem}", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_gt(private_gt_dir: Path, task_id: str, rows: list[dict[str, Any]]) -> Path:
    gt_dir = private_gt_dir / task_id
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_path = gt_dir / "ground_truth.csv"
    fieldnames = [
        "inchikey_27", "inchikey_14", "raw_id", "standardized_smiles", "raw_target_text",
        "target_numeric", "target_modifier", "is_exact", "is_hit", "official_series", "date",
        "stereo_spec_status", "needs_3d_stereo_enumeration", "is_ambiguous_14_group",
        "ambiguous_14_group_id", "ambiguous_14_reason", "agg_avg_d60",
    ]
    with gt_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return gt_path


def _sample_mol(
    ik27: str = "AAAAAAAAAAAAAA-UHFFFAOYSA-N",
    *,
    needs_enum: bool = False,
    amb_group: bool = False,
    amb_group_id: str = "",
    cluster_key: str = "C0",
) -> LabelFreeMolecule:
    return LabelFreeMolecule(
        inchikey_27=ik27, inchikey_14=ik27[:14], standardized_smiles="CCO",
        stereo_spec_status="unspecified" if needs_enum else "achiral_none",
        needs_3d_stereo_enumeration=needs_enum, is_ambiguous_14_group=amb_group,
        ambiguous_14_group_id=amb_group_id,
        ambiguous_14_reason="mixed_spec" if amb_group else "", cluster_key=cluster_key,
    )


def _ok_row(
    ik27: str,
    score: float | None = -8.5,
    *,
    runtime: float = 2.0,
    n_enum: int = 1,
) -> ToolScoreRow:
    return ToolScoreRow(
        inchikey_27=ik27, status="ok", primary_score=score, mean_score=score,
        n_isomers_enumerated=n_enum, n_isomers_succeeded=n_enum,
        is_truncated=False, runtime_sec=runtime, error_code="",
    )


def test_top_level_imports_require_zero_heavy_packages() -> None:
    check_code = (
        "import sys; "
        "import assayloop.tools.adapters.base, assayloop.tools.gates, "
        "assayloop.tools.reporting, assayloop.tools.sanitizer, assayloop.tools.schema; "
        "heavy = ('rdkit', 'torch', 'lightgbm', 'Bio'); "
        "loaded = [name for name in heavy if name in sys.modules]; "
        "assert not loaded, f'Heavy packages loaded at import time: {loaded}'"
    )
    subprocess.run([sys.executable, "-c", check_code], check=True)


def test_schema_whitelist_bundle_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    gt_root = tmp_path / "private_gt"
    _write_fake_gt(
        gt_root, "t1_mmp8",
        [{
            "inchikey_27": "AAAAAAAAAAAAAA-UHFFFAOYSA-N", "inchikey_14": "AAAAAAAAAAAAAA",
            "raw_id": "SANOFI_9991", "standardized_smiles": "CCO", "raw_target_text": "9.1",
            "target_numeric": "9.1", "target_modifier": "=", "is_exact": "true", "is_hit": "true",
            "official_series": "Aminoacid_SECRET", "date": "2004-06-15",
            "stereo_spec_status": "achiral_none", "needs_3d_stereo_enumeration": "false",
            "is_ambiguous_14_group": "false", "ambiguous_14_group_id": "",
            "ambiguous_14_reason": "", "agg_avg_d60": "0",
        }],
    )
    pool = load_label_free_pool(gt_root, "t1_mmp8", include_cluster_key=True)
    assert len(pool) == 1
    assert not hasattr(pool[0], "target_numeric")
    for forbidden in ("target_numeric", "is_hit", "raw_target_text", "raw_id", "official_series"):
        with pytest.raises(ValueError):
            load_label_free_pool(gt_root, "t1_mmp8", extra_columns=[forbidden])
    tokens = load_sanitizer_blacklist_tokens(gt_root, "t1_mmp8")
    assert tokens["raw_id"] == ["SANOFI_9991"]

    diag_bundle = tmp_path / "diag_bundle"
    diag_row = _ok_row("AAAAAAAAAAAAAA-UHFFFAOYSA-N", None, runtime=0.2)
    write_tool_output_bundle(
        diag_bundle, task_id="t5_openadmet_hlm", tool_id="smartcyp",
        rows=[diag_row], pose_format="none", require_primary_score=False,
    )
    loaded = read_tool_output_bundle(diag_bundle, verify_sha256=True)
    assert loaded.rows[0].primary_score is None
    assert loaded.manifest["require_primary_score"] is False
    scores_path = diag_bundle / "scores.csv"
    scores_path.write_text(scores_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_tool_output_bundle(diag_bundle, verify_sha256=True)


def test_sanitizer_t5_inchikey_safety_cif_no_hash_sdf_props_and_pdb_altloc(tmp_path: Path) -> None:
    tools_cfg = load_pilot_tools()
    san_cfg = tools_cfg["sanitizer"]
    forbidden = build_forbidden_token_set(
        private_gt_dir=None, task_id="t5_openadmet_hlm",
        static_terms=san_cfg["static_forbidden_terms"],
        pdb_ids=["1BZS", "4QKZ"], censor_tokens=san_cfg["censor_tokens"],
    )
    # Real T5 InChIKeys containing 'FXA' / 'MMP' inside block2 pass cleanly.
    for safe_key in ("ZIUHCVPNGQILSW-FXAWDEMLSA-N", "XLWAZSRWMFGNIH-XMMPIXPASA-N"):
        assert scan_text_for_leaks(safe_key, forbidden, source_label="scores.csv") == []
    # Explicit target leaks remain blocked.
    bad_hits = scan_text_for_leaks("data_fxa t2_fxa FXa MMP8 P22894", forbidden, source_label="s")
    assert len(bad_hits) >= 4

    # mmCIF without '#' divider keeps _atom_site coordinates while stripping metadata loop body.
    cif_no_hash = (
        "data_1BZS\n"
        "loop_\n"
        "_citation.id\n"
        "_citation.title\n"
        "primary 'Sanofi MMP8 crystal'\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_asym_id\n"
        "ATOM A\n"
        "HETATM LIG\n"
    )
    stripped_cif = strip_cif_headers(cif_no_hash, "TESTKEY")
    assert "Sanofi" not in stripped_cif and "1BZS" not in stripped_cif
    assert "_atom_site.group_PDB" in stripped_cif and "HETATM LIG" in stripped_cif

    # SDF stripping removes third-party property blocks after M  END and scanner catches leaks.
    sdf_props = (
        "RAW_CPD\n  RDKit\ncomment\n  0  0  0\nM  END\n"
        "> <SOURCE_ID>\nSANOFI_1BZS_MMP8\n\n$$$$\n"
    )
    cleaned_sdf = strip_sdf_header(sdf_props, "TESTKEY")
    assert "SANOFI_1BZS_MMP8" not in cleaned_sdf and "SOURCE_ID" not in cleaned_sdf
    poses_dir = tmp_path / "b" / "poses"
    poses_dir.mkdir(parents=True)
    (poses_dir / "TESTKEY.sdf").write_text(sdf_props, encoding="utf-8")
    (poses_dir / "TESTKEY.cif").write_text(cif_no_hash, encoding="utf-8")
    write_tool_output_bundle(
        tmp_path / "b", task_id="t1_mmp8", tool_id="boltz2_conf",
        rows=[_ok_row("TESTKEY", 0.7)], pose_format="boltz2_cif_and_sdf",
    )
    res_prop = audit_tool_output_bundle(
        tmp_path / "b", expected_inchikeys={"TESTKEY"}, forbidden_tokens=forbidden,
        manifest_exempt_keys=san_cfg["manifest_exempt_keys"],
    )
    assert res_prop["passed"] is False
    joined = "\n".join(res_prop["issues"])
    assert "1BZS" in joined and "sanofi" in joined.lower()

    # PDB whitelist filters HETATM ions by chain and selects highest-occupancy altloc.
    pdb_raw = (
        "HEADER    1BZS\n"
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000  0.30 10.00           C\n"
        "ATOM      2  CA BALA A   1       4.000   5.000   6.000  0.70 10.00           C\n"
        "HETATM    3 ZN    ZN A 201       0.000   0.000   0.000  1.00 10.00          ZN\n"
        "HETATM    4 ZN    ZN B 201       9.000   9.000   9.000  1.00 10.00          ZN\n"
        "END\n"
    )
    clean_pdb = sanitize_pdb_whitelist(pdb_raw, allowed_het_resnames={"ZN"}, allowed_chains={"A"})
    assert "4.000" in clean_pdb and "1.000" not in clean_pdb
    assert "ZN A" in clean_pdb and "ZN B" not in clean_pdb
    assert "B" not in clean_pdb.split("END")[0][16:17]


def test_sanitizer_detects_missing_row_and_t5_dev_train_contamination(tmp_path: Path) -> None:
    gt_root = tmp_path / "private_gt"
    t5_dir = gt_root / "t5_openadmet_hlm"
    t5_dir.mkdir(parents=True)
    ik_ok, ik_missing, ik_dev = (
        "CCCCCCCCCCCCCC-UHFFFAOYSA-N",
        "EEEEEEEEEEEEEE-UHFFFAOYSA-N",
        "DDDDDDDDDDDDDD-UHFFFAOYSA-N",
    )
    with (t5_dir / "dev_train_3759.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["inchikey_27"])
        writer.writeheader()
        writer.writerow({"inchikey_27": ik_dev})
    bundle_dir = tmp_path / "t5_openadmet_hlm" / "admet_ai"
    write_tool_output_bundle(
        bundle_dir, task_id="t5_openadmet_hlm", tool_id="admet_ai",
        rows=[_ok_row(ik_ok, 10.0), _ok_row(ik_dev, 5.0)], pose_format="none",
    )
    res = audit_tool_output_bundle(
        bundle_dir, expected_inchikeys={ik_ok, ik_missing},
        forbidden_tokens={}, private_gt_dir=gt_root,
    )
    assert res["passed"] is False
    assert res["dev_train_overlap_count"] == 1
    assert any("Missing 1 expected" in msg for msg in res["issues"])


def test_gates_config_driven_thresholds_and_contingency_isolation() -> None:
    cfg = load_pilot_tools()
    gates_cfg, budget_cfg = cfg["gates"], cfg["budget_and_checkpoint1"]
    keys = [f"K{i:02d}" for i in range(12)]
    base = {k: float(i) for i, k in enumerate(keys)}
    assert align_scores_higher_is_better({"a": -9.0}, "lower")["a"] == 9.0
    matrix = compute_pairwise_positive_spearman(
        {"t_a": base, "t_pos": {k: v * 2 for k, v in base.items()},
         "t_neg": {k: -v for k, v in base.items()}, "t_hist": base},
        {"t_a": "higher", "t_pos": "higher", "t_neg": "higher", "t_hist": "higher"},
        min_shared=int(gates_cfg["redundancy"]["min_shared_samples"]),
    )
    prune = select_redundant_pruning(
        matrix,
        {
            "t_a": {"training_regime": "zero_shot_public", "failure_rate": 0.01},
            "t_pos": {"training_regime": "zero_shot_public", "failure_rate": 0.08},
            "t_neg": {"training_regime": "zero_shot_public", "failure_rate": 0.02},
            "t_hist": {"training_regime": "in_domain_historical", "failure_rate": 0.0},
        },
        redundancy_cfg=gates_cfg["redundancy"],
    )
    assert "t_pos" in prune["pruned_tools"] and "t_neg" not in prune["pruned_tools"]

    ov_hi = evaluate_direct_overlap_gate(
        6, 100, ["IK1"], overlap_cfg=gates_cfg["direct_label_overlap"]
    )
    assert ov_hi["passed"] is False and ov_hi["decision"] == "exclude_gt_5pct"
    pm = build_cpu_pruning_manifest({"t1_mmp8": {"boltz2_aff": {"gate4_direct_overlap": ov_hi}}})
    assert pm["by_task"]["t1_mmp8"]["boltz2_aff"]["eligible_for_gpu_smoke"] is False

    f_cfg = gates_cfg["failure_rate"]
    r_cfg = gates_cfg["runtime"]
    assert evaluate_failure_rate_gate(3, 20, is_cofolding=True, failure_cfg=f_cfg)["passed"]
    assert not evaluate_failure_rate_gate(4, 20, is_cofolding=True, failure_cfg=f_cfg)["passed"]
    assert evaluate_runtime_gate(89.0, is_cofolding=True, runtime_cfg=r_cfg)["passed"]
    assert evaluate_runtime_gate(
        71.2, is_cofolding=False, runtime_cfg=r_cfg, compute_tier="cpu_high_mem"
    )["passed"]
    assert not evaluate_runtime_gate(
        91.0, is_cofolding=False, runtime_cfg=r_cfg, compute_tier="cpu_high_mem"
    )["passed"]
    assert not evaluate_runtime_gate(
        31.0, is_cofolding=False, runtime_cfg=r_cfg, compute_tier="gpu"
    )["passed"]

    # Override reproducibility thresholds directly via config dict across all 5 modes.
    run_a = [_ok_row(f"M{i}", 0.50 + i * 0.04) for i in range(10)]
    run_b = [_ok_row(f"M{i}", 0.50 + i * 0.04 + (0.04 if i == 9 else 0.001)) for i in range(10)]
    repro_cfg = gates_cfg["reproducibility"]
    assert evaluate_reproducibility_gate(
        run_a, run_b, mode="cofolding_conf", repro_cfg=repro_cfg
    )["passed"]
    strict_conf = {**repro_cfg, "cofolding_conf_max_abs_diff_iptm": 0.02}
    assert not evaluate_reproducibility_gate(
        run_a, run_b, mode="cofolding_conf", repro_cfg=strict_conf
    )["passed"]
    run_aff_b = [
        _ok_row(f"M{i}", 0.50 + i * 0.04 + (0.30 if i == 9 else 0.01)) for i in range(10)
    ]
    assert evaluate_reproducibility_gate(
        run_a, run_aff_b, mode="cofolding_aff", repro_cfg=repro_cfg
    )["passed"]
    assert not evaluate_reproducibility_gate(
        run_a,
        [_ok_row(f"M{i}", 0.50 + i * 0.04 + (0.50 if i == 9 else 0.01)) for i in range(10)],
        mode="cofolding_aff",
        repro_cfg=repro_cfg,
    )["passed"]
    assert evaluate_reproducibility_gate(
        run_a,
        [_ok_row(f"M{i}", 0.50 + i * 0.04 + (0.25 if i == 9 else 0.01)) for i in range(10)],
        mode="gpu_mc_docking",
        repro_cfg=repro_cfg,
        max_pose_rmsd_angstrom=1.2,
    )["passed"]
    assert not evaluate_reproducibility_gate(
        run_a,
        [_ok_row(f"M{i}", 0.50 + i * 0.04 + (0.25 if i == 9 else 0.01)) for i in range(10)],
        mode="gpu_mc_docking",
        repro_cfg=repro_cfg,
        max_pose_rmsd_angstrom=2.5,
    )["passed"]
    assert not evaluate_reproducibility_gate(
        run_a, run_b, mode="gpu_mc_docking", repro_cfg=repro_cfg, max_pose_rmsd_angstrom=None
    )["passed"]
    assert evaluate_reproducibility_gate(
        run_a,
        [_ok_row(f"M{i}", 0.50 + i * 0.04 + 0.02) for i in range(10)],
        mode="gpu_deterministic_docking",
        repro_cfg=repro_cfg,
    )["passed"]
    assert not evaluate_reproducibility_gate(
        run_a,
        [_ok_row(f"M{i}", 0.50 + i * 0.04 + 0.08) for i in range(10)],
        mode="gpu_deterministic_docking",
        repro_cfg=repro_cfg,
    )["passed"]

    # Budget excludes pruned tools.
    budget = estimate_prerun_cu_budget(
        isomer_counts_by_task={"t1_mmp8": 700},
        measured_sec_per_isomer={"t1_mmp8": {"boltz2_conf": 40.0, "boltz2_aff": 80.0}},
        tool_compute_tiers={"boltz2_conf": "L4", "boltz2_aff": "L4"},
        budget_cfg=budget_cfg,
        admitted_tool_ids_by_task={"t1_mmp8": ["boltz2_conf"]},
    )
    assert len(budget["breakdown"]) == 1 and len(budget["excluded_from_budget"]) == 1

    # Optional historical contingency tool must not satisfy zero-shot primary ranking quota.
    cp1_hold = evaluate_checkpoint1(
        locked_receptors={"t1_mmp8": "4QKZ", "t2_fxa": "3KL6"},
        admitted_tools_by_task={
            "t5_openadmet_hlm": [
                {
                    "tool_id": "maplight_gnn",
                    "is_ranking_tool": True,
                    "arena_role": "primary_candidate",
                },
                {
                    "tool_id": "t5_hist_hlm_lgbm",
                    "is_ranking_tool": True,
                    "arena_role": "optional_r2_contingency",
                },
                {"tool_id": "smartcyp", "is_ranking_tool": False, "arena_role": "diagnostic_only"},
            ]
        },
        smoke_sanitization_passed=True, smoke_reproducibility_passed=True,
        budget_summary=budget, budget_cfg=budget_cfg,
    )
    assert cp1_hold["status"] == "HOLD"


def test_stereo_affirmative_fields_and_receptor_gates() -> None:
    cfg = load_pilot_tools()
    mols = [
        _sample_mol(
            "IK100000000001-UHFFFAOYSA-N", needs_enum=True, amb_group=True, amb_group_id="G1"
        ),
        _sample_mol(
            "IK100000000002-UHFFFAOYSA-N", needs_enum=True, amb_group=True, amb_group_id="G1"
        ),
        _sample_mol("IK100000000003-UHFFFAOYSA-N", needs_enum=True),
    ]
    fake_map = {0: (8, False, 8, False), 1: (8, True, 16, False), 2: (7, False, 12, True)}
    idx_box = {"i": 0}

    def fake_enum(_smi: str, **_kw: Any) -> dict[str, Any]:
        k, tr, th, ov = fake_map[idx_box["i"]]
        idx_box["i"] += 1
        return {
            "status": "ok", "error_code": "", "isomer_smiles": [f"C{j}" for j in range(k)],
            "n_probe_enumerated": 9 if tr else k, "n_isomers_kept": k, "is_truncated": tr,
            "theoretical_count": th, "unflagged_theoretical_overflow": ov,
        }

    census = run_stereo_census(mols, stereo_cfg=cfg["stereo_enumeration"], enumerator_fn=fake_enum)
    summary = summarize_stereo_census(census["entries"])
    assert summary["unflagged_theoretical_overflow_count"] == 1
    assert summary["bucket_conserved"] is True
    assert aggregate_isomer_outcomes(
        [{"status": "ok", "score": -8.0, "runtime_sec": 2.0}],
        score_direction="lower", n_isomers_enumerated=1, is_truncated=False,
    )["primary_score"] == -8.0
    assert summarize_ambiguous_14_groups(
        mols, {"IK100000000001-UHFFFAOYSA-N": -9.0, "IK100000000002-UHFFFAOYSA-N": -7.5}
    )[0]["score_spread"] == 1.5

    qg = cfg["receptors"]["quality_gates"]
    unprot_pdb = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 10.00           C\n"
        "ATOM      2  NE2 HIS A 101       2.050   0.000   0.000  1.00 10.00           N\n"
        "ATOM      3  NE2 HIS A 105       0.000   2.100   0.000  1.00 10.00           N\n"
        "ATOM      4  NE2 HIS A 111       0.000   0.000   2.080  1.00 10.00           N\n"
        "HETATM    5 ZN    ZN A 201       0.000   0.000   0.000  1.00 10.00          ZN\n"
    )
    assert check_zn_his_coordination_geometry(unprot_pdb, quality_gates=qg)["passed"] is False
    prot_ok = unprot_pdb + (
        "ATOM      6  HA  ALA A   1       0.500   0.500   0.500  1.00 10.00           H\n"
    )
    assert check_zn_his_coordination_geometry(prot_ok, quality_gates=qg)["passed"] is True
    assert extract_chain_sequences_from_pdb(unprot_pdb) == {"A": "A"}
    box = compute_shared_docking_box(
        [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)], max_pool_rg=8.0, quality_gates=qg
    )
    assert box["size_x"] == pytest.approx(23.2)
    na_pdb = unprot_pdb + (
        "HETATM    7 NA    NA A 300       3.000   4.000   0.000  1.00 10.00          NA\n"
    )
    assert measure_ion_distance_to_box(na_pdb, "NA", box)["count"] == 1
    rem_pdb = (
        "REMARK 465     GLY A   1\n"
        "REMARK 470     LYS A   1    CE  NZ\n" + unprot_pdb
    )
    miss = parse_pdb_missing_pocket_atoms(rem_pdb, [(0.0, 0.0, 0.0)], pocket_cutoff_angstrom=8.0)
    assert miss["missing_pocket_heavy_atoms"] == 3

    # Missing ligand_smiles causes Gate 2 to fail explicitly.
    g2_missing = evaluate_receptor_gates(
        {
            "r_work": 0.17, "r_free": 0.19, "missing_pocket_heavy_atoms": 0,
            "exact_27_overlap_count": 0, "ambiguous_14_overlap_count": 0,
            "ligand_smiles_resolved": False, "zn_his_geometry_passed": True,
            "redock_rmsd_angstrom": 1.0,
        },
        quality_gates=qg, require_zn_check=True,
    )
    assert g2_missing["gate2_exact_zero_overlap"] is False


def test_leakage_target_isolation_and_boltz2_helpers(tmp_path: Path) -> None:
    cfg = load_pilot_tools()
    ov_cfg = cfg["gates"]["direct_label_overlap"]
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    shared = snap_dir / "crossdocked.csv"
    shared.write_text("smiles,uniprot_id\nCCO,P22894\nCCN,P00742\n", encoding="utf-8")
    assert load_target_filtered_snapshot_smiles(
        snap_dir, "crossdocked", task_id="t1_mmp8", uniprot_id="P22894", require_target_filter=True
    ) == ["CCO"]
    no_target = snap_dir / "no_target.csv"
    no_target.write_text("smiles\nCCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="uniprot_id"):
        load_target_filtered_snapshot_smiles(
            snap_dir, "no_target", task_id="t1_mmp8",
            uniprot_id="P22894", require_target_filter=True,
        )

    m_exact = _sample_mol("AAAAAAAAAAAAAA-BBBBBBBBBB-N")
    assert classify_danazol_overlap(
        m_exact.inchikey_27, m_exact.inchikey_14, False,
        pool_27={m_exact.inchikey_27}, pool_by_14={m_exact.inchikey_14: [m_exact]},
    ) == "exact_27"
    leak = classify_three_tier_leakage(
        task_id="t1_mmp8", tool_id="metalprognet", pool_molecules=[m_exact],
        direct_label_records=[], overlap_cfg=ov_cfg, template_2d_max_tanimoto=[0.42],
    )
    assert leak["tier3_template_similarity_2d_part1"]["quantiles"]["p50"] == 0.42
    # Missing snapshots on task audits stay marked uncertified.
    audits = run_task_leakage_audits(
        task_id="t1_mmp8", tool_configs={"metalprognet": cfg["tools"]["metalprognet"]},
        pool_molecules=[m_exact], snapshots_dir=None, overlap_cfg=ov_cfg, uniprot_id="P22894",
    )
    assert audits["metalprognet"]["gate4_direct_overlap"]["decision"] == "missing_snapshot"

    # Boltz-2 per-chain heterodimer MSA files, dynamic CIF indices, authentic keys, and PDB col 22.
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    (msa_dir / "msa_A.csv").write_text("key,sequence\n0,AAA\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing chains"):
        resolve_chain_msa_paths(msa_dir, ["A", "B"])
    (msa_dir / "msa_B.csv").write_text("key,sequence\n0,BBB\n", encoding="utf-8")
    assert set(resolve_chain_msa_paths(msa_dir, ["A", "B"]).keys()) == {"A", "B"}

    cif_txt = (
        "loop_\n_atom_site.group_PDB\n_atom_site.auth_asym_id\n"
        "ATOM B\nATOM A\nHETATM LIG\n"
    )
    p_idx, l_idx = resolve_cif_chain_indices(cif_txt, ["A", "B"], "LIG")
    assert p_idx == [1, 0] and l_idx == 2
    conf = inspect_boltz_confidence_metrics(
        {"pair_chains_iptm": {"2": {"0": 0.6, "1": 0.8}, "0": {"2": 0.3}, "1": {"2": 0.5}},
         "ligand_iptm": 0.75, "complex_plddt": 0.9, "complex_iplddt": 0.88,
         "complex_pde": 0.4, "complex_ipde": 0.9},
        protein_chain_indices=p_idx, ligand_chain_index=l_idx,
    )
    assert conf["pair_chains_iptm_l2p"] == pytest.approx(0.8)
    assert conf["pair_chains_iptm_p2l"] == pytest.approx(0.5)
    assert conf["complex_ipde"] == pytest.approx(0.9)
    assert "pae_interaction" not in conf
    pdb_blk = format_ligand_pdb_block(
        [{"serial": 1, "name": "C1", "x": 1.0, "y": 2.0, "z": 3.0, "element": "C"}]
    )
    assert pdb_blk.splitlines()[0][21] == "L"

    # Reporting, adapters, and CLI smoke using affirmative --no-network flag.
    sample_report = {
        "metadata": {"phase": "cpu", "assayloop_version": "0.1.0", "reference_gpu": "L4"},
        "stereo_summary": {}, "receptors": {}, "leakage": {"t1_mmp8": {"metalprognet": leak}},
        "cpu_pruning_manifest": build_cpu_pruning_manifest({"t1_mmp8": {"metalprognet": leak}}),
        "sanitization": {}, "budget": {}, "checkpoint1": {"status": "HOLD", "checks": {}},
    }
    md = render_stage2_audit_markdown(sample_report)
    assert "Eligible for GPU Smoke" in md
    assert write_stage2_audit_reports(sample_report, tmp_path / "rep")["md_path"].is_file()
    assert len(select_stratified_smoke_subset([m_exact], sample_size=1, seed=7)) == 1
    assert isinstance(
        build_tool_adapter("t5_hist_hlm_lgbm", cfg["tools"]["t5_hist_hlm_lgbm"]),
        T5HistHlmLgbmAdapter,
    )
    cli = _load_script_module("run_stage2_audit.py")
    assert cli.build_parser().parse_args(["--phase", "cpu", "--no-network"]).enable_network is False


def test_sanitizer_multiline_cif_dual_chain_ter_and_details_json(tmp_path: Path) -> None:
    tools_cfg = load_pilot_tools()
    san_cfg = tools_cfg["sanitizer"]
    forbidden = build_forbidden_token_set(
        private_gt_dir=None, task_id="t1_mmp8",
        static_terms=san_cfg["static_forbidden_terms"],
        pdb_ids=["4QKZ"], censor_tokens=san_cfg["censor_tokens"],
    )
    cif_multiline = (
        "data_4QKZ\n"
        "_struct.title\n"
        "'MMP8 complex 4QKZ'\n"
        "_struct_keywords.text\n"
        ";Crystal structure of human MMP-8\n"
        "complexed with QZK\n"
        ";\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_asym_id\n"
        "ATOM A\n"
        "HETATM LIG\n"
    )
    scannable = _extract_cif_scannable_text(cif_multiline)
    assert "MMP8 complex 4QKZ" in scannable and "complexed with QZK" in scannable
    hits = scan_text_for_leaks(scannable, forbidden, source_label="pose.cif")
    assert any("4QKZ" in h for h in hits) and any("mmp-8" in h.lower() for h in hits)
    stripped = strip_cif_headers(cif_multiline, "ANON")
    assert "4QKZ" not in stripped and "QZK" not in stripped and "MMP-8" not in stripped
    assert "_atom_site.group_PDB" in stripped and "HETATM LIG" in stripped

    dual_pdb = (
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000  0.30 10.00           C\n"
        "ATOM      2  CA BALA A   1       4.000   5.000   6.000  0.70 10.00           C\n"
        "TER       3      ALA A   1\n"
        "ATOM      4  CA  GLY B  10       7.000   8.000   9.000  1.00 10.00           C\n"
        "TER       5      GLY B  10\n"
        "ATOM      6  CA  SER C   2       0.000   0.000   0.000  1.00 10.00           C\n"
        "TER\n"
        "HETATM    7 CA    CA A 201       1.000   1.000   1.000  1.00 10.00          CA\n"
        "HETATM    8 ZN    ZN B 202       2.000   2.000   2.000  1.00 10.00          ZN\n"
        "HETATM    9 ZN    ZN C 203       9.000   9.000   9.000  1.00 10.00          ZN\n"
        "END\n"
    )
    clean_lines = sanitize_pdb_whitelist(
        dual_pdb, allowed_het_resnames={"CA", "ZN"}, allowed_chains={"A", "B"}
    ).splitlines()
    assert len(clean_lines) == 7
    assert clean_lines[0].startswith("ATOM") and "4.000" in clean_lines[0]
    assert clean_lines[1].startswith("TER") and " A " in clean_lines[1]
    assert clean_lines[2].startswith("ATOM") and " B " in clean_lines[2]
    assert clean_lines[3].startswith("TER") and " B " in clean_lines[3]
    assert clean_lines[4].startswith("HETATM") and "CA A" in clean_lines[4]
    assert clean_lines[5].startswith("HETATM") and "ZN B" in clean_lines[5]
    assert clean_lines[6] == "END"

    det_bundle = tmp_path / "smartcyp_bundle"
    det_bundle.mkdir()
    details_path = det_bundle / "details.json"
    details_path.write_text('{"note": "leaked 4QKZ"}\n', encoding="utf-8")
    write_tool_output_bundle(
        det_bundle, task_id="t5_openadmet_hlm", tool_id="smartcyp",
        rows=[_ok_row("TESTKEY", None, runtime=0.1)], pose_format="none",
        require_primary_score=False,
    )
    audit_res = audit_tool_output_bundle(
        det_bundle, expected_inchikeys={"TESTKEY"}, forbidden_tokens=forbidden,
        manifest_exempt_keys=san_cfg["manifest_exempt_keys"],
    )
    assert audit_res["passed"] is False
    assert any("details.json" in msg and "4QKZ" in msg for msg in audit_res["issues"])
    details_path.write_text('{"note": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="details.json SHA-256 mismatch"):
        read_tool_output_bundle(det_bundle, verify_sha256=True)

    unverified_bundle = tmp_path / "unverified_details"
    write_tool_output_bundle(
        unverified_bundle, task_id="t5_openadmet_hlm", tool_id="smartcyp",
        rows=[_ok_row("TESTKEY", None, runtime=0.1)], pose_format="none",
        require_primary_score=False,
    )
    (unverified_bundle / "details.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified details.json"):
        read_tool_output_bundle(unverified_bundle, verify_sha256=True)


def test_cocrystal_ligand_filter_offline_rg_and_varma_eccs_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_lig = (
        "HETATM    1  C1 AQZK A 301       1.000   2.000   3.000  0.25 10.00           C\n"
        "HETATM    2  C1 BQZK A 301       4.000   5.000   6.000  0.75 10.00           C\n"
        "HETATM    3  C1  QZK B 301       9.000   9.000   9.000  1.00 10.00           C\n"
    )
    filtered = extract_cocrystal_ligand_lines(raw_lig, "QZK", allowed_chains={"A"})
    assert len(filtered) == 1
    assert "4.000" in filtered[0] and filtered[0][16] == " "

    import assayloop.tools.receptors as receptors_mod

    called = {"rg": False}

    def fake_find_spec(name: str) -> object | None:
        return object() if name == "rdkit" else None

    def fake_max_rg(smiles_list: Any) -> float:
        called["rg"] = True
        assert list(smiles_list) == ["CCO"]
        return 7.5

    monkeypatch.setattr(receptors_mod.importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(receptors_mod, "_estimate_pool_max_rg", fake_max_rg)
    cfg = load_pilot_tools()
    rec_res = prepare_and_audit_candidate_receptors(
        task_id="t1_mmp8", receptor_cfg=cfg["receptors"]["t1_mmp8"],
        quality_gates=cfg["receptors"]["quality_gates"],
        pool_molecules=[_sample_mol("AAAAAAAAAAAAAA-UHFFFAOYSA-N")],
        receptors_root=tmp_path / "receptors", enable_network=False,
    )
    assert called["rg"] is True and len(rec_res) == 5

    assert classify_varma_eccs_proxy(
        mw=350.0, ionization_class="acid", tpsa=60.0, hbd=1
    ) == "ECCS_1A_proxy"
    assert classify_varma_eccs_proxy(
        mw=450.0, ionization_class="zwitterion", tpsa=60.0, hbd=2
    ) == "ECCS_1B_proxy"
    assert classify_varma_eccs_proxy(
        mw=500.0, ionization_class="base", tpsa=70.0, hbd=1
    ) == "ECCS_2_proxy"
    assert classify_varma_eccs_proxy(
        mw=320.0, ionization_class="acid", tpsa=120.0, hbd=3
    ) == "ECCS_3A_proxy"
    assert classify_varma_eccs_proxy(
        mw=480.0, ionization_class="zwitterion", tpsa=110.0, hbd=1
    ) == "ECCS_3B_proxy"
    assert classify_varma_eccs_proxy(
        mw=300.0, ionization_class="neutral", tpsa=95.0, hbd=1
    ) == "ECCS_4_proxy"
    with pytest.raises(ValueError, match="Unsupported ionization_class"):
        classify_varma_eccs_proxy(mw=300.0, ionization_class="unknown", tpsa=50.0, hbd=1)

    class _FakeAtom:
        def __init__(self, charge: int) -> None:
            self._charge = charge

        def GetFormalCharge(self) -> int:
            return self._charge

    class _FakeMol:
        def __init__(self, charges: list[int]) -> None:
            self._charges = charges

        def GetAtoms(self) -> list[_FakeAtom]:
            return [_FakeAtom(c) for c in self._charges]

    class _FakeChem:
        @staticmethod
        def MolFromSmiles(smi: str) -> _FakeMol:
            mapping = {"A": [-1], "B": [1], "Z": [1, -1], "N": [0]}
            return _FakeMol(mapping[smi])

    assert _infer_ph74_ionization("A", _FakeChem, lambda s, **_kw: [s]) == ("acid", -1)
    assert _infer_ph74_ionization("B", _FakeChem, lambda s, **_kw: [s]) == ("base", 1)
    assert _infer_ph74_ionization("Z", _FakeChem, lambda s, **_kw: [s]) == ("zwitterion", 0)
    assert _infer_ph74_ionization("N", _FakeChem, lambda s, **_kw: [s]) == ("neutral", 0)


def _write_fake_pose_bundle(
    bundle_dir: Path,
    task_id: str,
    tool_id: str,
    rows: list[ToolScoreRow],
    pose_format: str,
) -> None:
    poses_dir = bundle_dir / "poses"
    if pose_format != "none":
        poses_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            if pose_format == "sdf":
                (poses_dir / f"{row.inchikey_27}.sdf").write_text(
                    f"{row.inchikey_27}\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8"
                )
            elif pose_format == "boltz2_cif_and_sdf":
                (poses_dir / f"{row.inchikey_27}.cif").write_text(
                    f"data_{row.inchikey_27}\n_atom_site.group_PDB ATOM\n", encoding="utf-8"
                )
                (poses_dir / f"{row.inchikey_27}_ligand.sdf").write_text(
                    f"{row.inchikey_27}\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8"
                )
    write_tool_output_bundle(
        bundle_dir, task_id=task_id, tool_id=tool_id, rows=rows, pose_format=pose_format
    )


def test_cli_aggregate_only_persisted_repro_redundancy_and_lock_receptor(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_dir = data_root / "reports" / "stage2_audit"
    keys = [f"TESTKEY{i:07d}-UHFFFAOYSA-N" for i in range(12)]
    gt_rows = [
        {
            "inchikey_27": k, "inchikey_14": k[:14], "raw_id": f"RAW_{i}",
            "standardized_smiles": "CCO", "raw_target_text": "7.0", "target_numeric": "7.0",
            "target_modifier": "=", "is_exact": "true", "is_hit": "false",
            "official_series": "SER_SECRET", "date": "2004-06-15",
            "stereo_spec_status": "achiral_none", "needs_3d_stereo_enumeration": "false",
            "is_ambiguous_14_group": "false", "ambiguous_14_group_id": "",
            "ambiguous_14_reason": "", "agg_avg_d60": "0",
        }
        for i, k in enumerate(keys)
    ]
    _write_fake_gt(data_root / "private_gt", "t1_mmp8", gt_rows)

    cand_4qkz = data_root / "receptors" / "t1_mmp8" / "candidates_clean" / "4QKZ"
    cand_3tt4 = data_root / "receptors" / "t1_mmp8" / "candidates_clean" / "3TT4"
    cand_4qkz.mkdir(parents=True)
    cand_3tt4.mkdir(parents=True)
    for fname in (
        "receptor_clean.pdb",
        "receptor_protonated.pdb",
        "receptor_clean.pdbqt",
        "docking_box.json",
        "chain_sequences.json",
    ):
        (cand_4qkz / fname).write_text("ok\n", encoding="utf-8")
        (cand_3tt4 / fname).write_text("ok\n", encoding="utf-8")

    out_dir.mkdir(parents=True)
    (out_dir / "stage2_cpu_audit_report.json").write_text(
        json.dumps({"receptors": {"t1_mmp8": [
            {"pdb_id": "4QKZ", "all_passed": True}, {"pdb_id": "3TT4", "all_passed": False},
        ]}}),
        encoding="utf-8",
    )
    eligible_set = {"unidock_vina", "gnina_1_3", "boltz2_conf"}
    all_t1_tools = (
        "unidock_vina", "gnina_1_3", "boltz2_conf", "boltz2_aff", "autodock4zn", "metalprognet"
    )
    eligible = {tid: {"eligible_for_gpu_smoke": tid in eligible_set} for tid in all_t1_tools}
    (out_dir / "cpu_pruning_manifest.json").write_text(
        json.dumps({"by_task": {"t1_mmp8": eligible}}), encoding="utf-8"
    )
    repro_dir = out_dir / "repro"
    repro_dir.mkdir()
    for tool_id, pose_fmt, score_seq in (
        ("unidock_vina", "sdf", [float(-i) for i in range(12)]),
        ("gnina_1_3", "sdf", [float(i if i % 2 == 0 else 11 - i) for i in range(12)]),
        ("boltz2_conf", "boltz2_cif_and_sdf", [0.5 + 0.02 * ((i * 5) % 12) for i in range(12)]),
    ):
        rows = [_ok_row(k, score_seq[i], runtime=1.0) for i, k in enumerate(keys)]
        _write_fake_pose_bundle(
            data_root / "tool_outputs_smoke" / "t1_mmp8" / tool_id,
            "t1_mmp8", tool_id, rows, pose_fmt,
        )
        repro_payload = {
            "passed": True,
            "status_match_fraction": 1.0,
            "spearman": 1.0,
            "median_abs_diff": 0.0,
            "max_abs_diff": 0.0,
        }
        if tool_id == "unidock_vina":
            repro_payload["pose_rmsd_max_angstrom"] = 0.8
        (repro_dir / f"t1_mmp8__{tool_id}.json").write_text(
            json.dumps(repro_payload), encoding="utf-8"
        )
        if tool_id != "boltz2_conf":
            _write_fake_pose_bundle(
                out_dir / "redundancy" / "t1_mmp8" / tool_id,
                "t1_mmp8", tool_id, rows, pose_fmt,
            )

    cli = _load_script_module("run_stage2_audit.py")
    assert cli.main([
        "--lock-receptor", "t1_mmp8=4QKZ",
        "--data-root", str(data_root), "--output-dir", str(out_dir),
    ]) == 0
    for fname in (
        "receptor_clean.pdb",
        "receptor_protonated.pdb",
        "receptor_clean.pdbqt",
        "docking_box.json",
        "chain_sequences.json",
    ):
        assert (data_root / "receptors" / "t1_mmp8" / fname).is_file()
    with pytest.raises(ValueError, match="did not pass Gates 1-3"):
        cli.main([
            "--lock-receptor", "t1_mmp8=3TT4",
            "--data-root", str(data_root), "--output-dir", str(out_dir),
        ])

    # Create t2_fxa receptor placeholder so checkpoint1 passes both receptors.
    t2_rec = data_root / "receptors" / "t2_fxa"
    t2_rec.mkdir(parents=True)
    (t2_rec / "receptor_clean.pdb").write_text("ok\n", encoding="utf-8")
    rc = cli.main([
        "--phase", "gpu_smoke", "--aggregate-only", "--tasks", "t1_mmp8",
        "--data-root", str(data_root), "--output-dir", str(out_dir),
    ])
    assert rc == 0
    audit_json = json.loads((out_dir / "stage2_audit_report.json").read_text(encoding="utf-8"))
    assert audit_json["checkpoint1"]["status"] == "PASS"
    assert all(
        audit_json["reproducibility"]["t1_mmp8"][t]["passed"]
        for t in ("unidock_vina", "gnina_1_3", "boltz2_conf")
    )
    assert all(item["compute_tier"] == "L4" for item in audit_json["budget"]["breakdown"])
    rho_matrix = audit_json["redundancy"]["t1_mmp8"]["matrix"]
    assert rho_matrix["gnina_1_3"]["unidock_vina"]["n_shared"] == 12


def test_persist_cpu_state_merges_across_isolated_cpu_runs(tmp_path: Path) -> None:
    cli = _load_script_module("run_stage2_audit.py")
    out_dir = tmp_path / "stage2_audit"
    cli._persist_cpu_state(
        out_dir,
        {
            "by_task": {
                "t1_mmp8": {
                    "autodock4zn": {"eligible_for_gpu_smoke": True, "reason": "clean"},
                    "boltz2_aff": {
                        "eligible_for_gpu_smoke": False, "reason": "overlap > 5%"
                    },
                }
            },
            "excluded_gpu_pairs": [
                {"task_id": "t1_mmp8", "tool_id": "boltz2_aff", "reason": "overlap > 5%"}
            ],
        },
        {"t1_mmp8": {"IK1-UHFFFAOYSA-N": {"n_isomers_kept": 2, "is_truncated": False}}},
        {"t1_mmp8": {"autodock4zn": {"passed": True}}},
    )
    cli._persist_cpu_state(
        out_dir,
        {
            "by_task": {
                "t5_openadmet_hlm": {
                    "admet_ai": {"eligible_for_gpu_smoke": True, "reason": "clean"},
                },
                "t1_mmp8": {
                    "boltz2_aff": {
                        "eligible_for_gpu_smoke": False, "reason": "overlap > 5%"
                    },
                },
            },
            "excluded_gpu_pairs": [
                {"task_id": "t1_mmp8", "tool_id": "boltz2_aff", "reason": "overlap > 5%"}
            ],
        },
        {},
        {"t5_openadmet_hlm": {"admet_ai": {"passed": True}}},
    )
    pruning = json.loads((out_dir / "cpu_pruning_manifest.json").read_text(encoding="utf-8"))
    stereo = json.loads((out_dir / "stereo_census.json").read_text(encoding="utf-8"))
    repro = json.loads((out_dir / "cpu_reproducibility.json").read_text(encoding="utf-8"))
    assert set(pruning["by_task"]["t1_mmp8"]) == {"autodock4zn", "boltz2_aff"}
    assert "admet_ai" in pruning["by_task"]["t5_openadmet_hlm"]
    assert len(pruning["excluded_gpu_pairs"]) == 1
    assert "IK1-UHFFFAOYSA-N" in stereo["t1_mmp8"]
    assert repro["t1_mmp8"]["autodock4zn"]["passed"] is True
    assert repro["t5_openadmet_hlm"]["admet_ai"]["passed"] is True


def test_fetch_rcsb_chemcomp_smiles_reads_uppercase_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import assayloop.tools.receptors as receptors_mod

    payload = json.dumps(
        {"rcsb_chem_comp_descriptor": {"SMILES_stereo": "c1ccccc1", "SMILES": "c1ccccc1"}}
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    monkeypatch.setattr(
        receptors_mod.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(payload)
    )
    assert receptors_mod.fetch_rcsb_chemcomp_smiles("QZK") == "c1ccccc1"


def test_parse_smartcyp_csv_maps_ordinal_index_and_real_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "smartcyp.csv"
    csv_path.write_text(
        "Molecule,Atom,Ranking,Score,Energy,Relative Span,2D6ranking,2D6score,"
        "Span2End,N+Dist,2Cranking,2Cscore,COODist,2DSASA\n"
        "1,C.1,2,79.15,89.6,1,3,87.15,0,0,4,87.15,0,61.29\n"
        "2,C.2,1,56.71,62.2,0.5,1,67.41,1,0,2,66.61,0,37.23\n",
        encoding="utf-8",
    )
    parsed = _parse_smartcyp_csv(csv_path, index_to_key={"1": "IK_FIRST", "2": "IK_SECOND"})
    assert parsed["IK_FIRST"] == [
        {"atom": "C.1", "cyp3a4_rank": "2", "cyp2d6_rank": "3", "cyp2c9_rank": "4"}
    ]
    assert parsed["IK_SECOND"] == [
        {"atom": "C.2", "cyp3a4_rank": "1", "cyp2d6_rank": "1", "cyp2c9_rank": "2"}
    ]


def test_strip_non_coordinate_records_preserves_duplicate_hydrogens(tmp_path: Path) -> None:
    pdb_path = tmp_path / "receptor_protonated.pdb"
    pdb_path.write_text(
        "REMARK  Name = /content/4QKZ/receptor_protonated.pdb\n"
        "COMPND    /content/4QKZ/receptor_clean.pdb\n"
        "AUTHOR    GENERATED BY OPEN BABEL 3.2.1\n"
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00  0.00           N\n"
        "ATOM      2  H   ALA A   1       1.100   2.000   3.000  1.00  0.00           H\n"
        "ATOM      3  H   ALA A   1       1.200   2.000   3.000  1.00  0.00           H\n"
        "TER       4      ALA A   1\n"
        "HETATM    5 ZN    ZN A 201       4.000   5.000   6.000  1.00  0.00          ZN\n"
        "CONECT    1    2\n"
        "END\n",
        encoding="utf-8",
    )
    _strip_non_coordinate_records(pdb_path)
    kept_lines = pdb_path.read_text(encoding="utf-8").splitlines()
    kept_prefixes = [line[:6].strip() for line in kept_lines]
    assert kept_prefixes == ["ATOM", "ATOM", "ATOM", "TER", "HETATM", "END"]
    assert sum(1 for line in kept_lines if line[12:16].strip() == "H") == 2


def test_catalytic_zn_selection_and_his_ce1_flip_rejection() -> None:
    qg = load_pilot_tools()["receptors"]["quality_gates"]
    two_zn_pdb = (
        "HETATM    1 ZN    ZN A 303       0.000   0.000   0.000  1.00 10.00          ZN\n"
        "ATOM      2  NE2 HIS A 147       2.020   0.000   0.000  1.00 10.00           N\n"
        "ATOM      3  NE2 HIS A 162       0.000   2.020   0.000  1.00 10.00           N\n"
        "ATOM      4  ND1 HIS A 175       0.000   0.000   2.070  1.00 10.00           N\n"
        "HETATM    5 ZN    ZN A 304      20.000   0.000   0.000  1.00 10.00          ZN\n"
        "ATOM      6  NE2 HIS A 197      22.050   0.000   0.000  1.00 10.00           N\n"
        "ATOM      7  NE2 HIS A 201      20.000   2.070   0.000  1.00 10.00           N\n"
        "ATOM      8  CE1 HIS A 207      20.000   0.000   2.070  1.00 10.00           C\n"
        "ATOM      9  NE2 HIS A 207      20.000   0.000   2.978  1.00 10.00           N\n"
        "ATOM     10  HA  ALA A   1       5.000   5.000   5.000  1.00 10.00           H\n"
    )
    with pytest.raises(ValueError, match="Multiple ZN atoms"):
        check_zn_his_coordination_geometry(two_zn_pdb, quality_gates=qg)
    res = check_zn_his_coordination_geometry(
        two_zn_pdb, quality_gates=qg, ligand_coords=[(21.85, 0.0, 0.0)]
    )
    assert res["passed"] is False
    assert res["catalytic_zn"] == "A:304"
    assert res["catalytic_his_count"] == 2
    assert len(res["non_n_his_clashes"]) == 1
    assert res["non_n_his_clashes"][0]["atom"] == "CE1"


def test_buffer_distances_and_retained_ion_count_gate1() -> None:
    qg = load_pilot_tools()["receptors"]["quality_gates"]
    raw_pdb = (
        "HETATM    1  C1  EDO A 905       3.360   0.000   0.000  1.00 10.00           C\n"
        "HETATM    2  O   HOH A 999       1.000   0.000   0.000  1.00 10.00           O\n"
        "HETATM    3 CA    CA A 401       5.000   0.000   0.000  1.00 10.00          CA\n"
        "HETATM    4 CA    CA A 402       8.000   0.000   0.000  1.00 10.00          CA\n"
        "HETATM    5 CA    CA A 403       9.000   0.000   0.000  1.00 10.00          CA\n"
    )
    bufs = measure_removed_buffers_to_ligand(raw_pdb, [(0.0, 0.0, 0.0)], ["EDO", "HOH"])
    assert "HOH" not in bufs
    assert bufs["EDO"]["min_distance_to_ligand_angstrom"] == pytest.approx(3.36)
    ion_chk = check_retained_ion_counts(raw_pdb, {"CA": 1})
    assert ion_chk["passed"] is False
    assert ion_chk["mismatches"]["CA"] == {"expected": 1, "actual": 3}
    gates = evaluate_receptor_gates(
        {
            "r_work": 0.19, "r_free": 0.21, "missing_pocket_heavy_atoms": 0,
            "exact_27_overlap_count": 0, "ambiguous_14_overlap_count": 0,
            "ligand_smiles_resolved": True, "zn_his_geometry_passed": True,
            "retained_ion_count_passed": ion_chk["passed"], "redock_rmsd_angstrom": 0.42,
        },
        quality_gates=qg, require_zn_check=False,
    )
    assert gates["gate1_quality_and_metal"] is False
    assert gates["retained_ion_count_passed"] is False


def test_cocrystal_ligand_pdbqt_fallback_uses_ph74_and_counts_hd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.receptors as receptors_mod

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd: list[str], **_kw: Any) -> _FakeProc:
        seen_cmds.append(cmd)
        out_path = Path(cmd[cmd.index("-O") + 1])
        out_path.write_text(
            "ATOM      1  O1  LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 OA\n"
            "ATOM      2  H1  LIG A   1       0.960   0.000   0.000  1.00  0.00     0.000 HD\n",
            encoding="utf-8",
        )
        return _FakeProc()

    monkeypatch.setattr(receptors_mod.shutil, "which", lambda _name: "/usr/bin/obabel")
    monkeypatch.setattr(receptors_mod.subprocess, "run", _fake_run)
    ref_pdb = tmp_path / "ref.pdb"
    ref_pdb.write_text("END\n", encoding="utf-8")
    ref_pdbqt = tmp_path / "ref.pdbqt"
    prep = _prepare_cocrystal_ligand_pdbqt(ref_pdb, ref_pdbqt, None, prep_timeout_sec=15.0)
    assert prep["ok"] is True and prep["method"] == "obabel_ph74"
    assert prep["polar_h_count"] == 1
    assert _count_pdbqt_polar_hydrogens(ref_pdbqt) == 1
    assert "-p" in seen_cmds[0] and "7.4" in seen_cmds[0]


def test_boltz2_affinity_conversion_and_gnina_protonated_receptor(tmp_path: Path) -> None:
    from assayloop.tools.adapters.boltz2 import _parse_boltz_outputs
    from assayloop.tools.adapters.docking import _resolve_gnina_receptor

    out_sub = tmp_path / "boltz_out"
    out_sub.mkdir()
    (out_sub / "pred.cif").write_text(
        "loop_\n_atom_site.group_PDB\n_atom_site.auth_asym_id\nATOM A\nHETATM LIG\n",
        encoding="utf-8",
    )
    (out_sub / "confidence_pred.json").write_text(
        json.dumps({"pair_chains_iptm": {"1": {"0": 0.8}, "0": {"1": 0.5}}}),
        encoding="utf-8",
    )
    (out_sub / "affinity_pred.json").write_text(
        json.dumps({"affinity_pred_value": -2.0, "affinity_probability_binary": 0.85}),
        encoding="utf-8",
    )
    parsed = _parse_boltz_outputs(out_sub, ["A"], predict_affinity=True, elapsed=1.5)
    assert parsed["status"] == "ok"
    assert parsed["score"] == pytest.approx(8.0)
    assert parsed["extra_metrics"]["affinity_pred_value"] == pytest.approx(-2.0)
    assert parsed["extra_metrics"]["affinity_probability_binary"] == pytest.approx(0.85)

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    (rec_dir / "receptor_clean.pdb").write_text("clean\n", encoding="utf-8")
    assert _resolve_gnina_receptor(rec_dir) is None
    (rec_dir / "receptor_clean.pdbqt").write_text("pdbqt\n", encoding="utf-8")
    assert _resolve_gnina_receptor(rec_dir) == rec_dir / "receptor_clean.pdbqt"
    (rec_dir / "receptor_protonated.pdb").write_text("prot\n", encoding="utf-8")
    assert _resolve_gnina_receptor(rec_dir) == rec_dir / "receptor_protonated.pdb"


def test_subprocess_timeout_maps_to_controlled_timeout_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.admet as admet_mod
    import assayloop.tools.adapters.boltz2 as boltz_mod
    import assayloop.tools.adapters.docking as docking_mod

    cfg = load_pilot_tools()
    mol = _sample_mol("AAAAAAAAAAAAAA-UHFFFAOYSA-N")

    def _raise_timeout(cmd: list[str], **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    monkeypatch.setattr(docking_mod.subprocess, "run", _raise_timeout)
    monkeypatch.setattr(boltz_mod.subprocess, "run", _raise_timeout)
    monkeypatch.setattr(admet_mod.subprocess, "run", _raise_timeout)
    monkeypatch.setattr(docking_mod, "_prepare_ligand_3d_sdf", lambda *_a: True)
    monkeypatch.setattr(docking_mod, "_convert_sdf_to_pdbqt", lambda *_a, **_kw: True)

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    (rec_dir / "docking_box.json").write_text(
        json.dumps({"center_x": 0, "center_y": 0, "center_z": 0,
                    "size_x": 22, "size_y": 22, "size_z": 22}),
        encoding="utf-8",
    )
    (rec_dir / "receptor_clean.pdbqt").write_text("ATOM\n", encoding="utf-8")
    (rec_dir / "receptor_protonated.pdb").write_text("ATOM\n", encoding="utf-8")
    (rec_dir / "chain_sequences.json").write_text(json.dumps({"A": "AAA"}), encoding="utf-8")
    fake_jar = tmp_path / "smartcyp.jar"
    fake_jar.write_text("jar", encoding="utf-8")

    monkeypatch.setattr(docking_mod.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(boltz_mod.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(admet_mod.shutil, "which", lambda name: f"/bin/{name}")

    for tid, extra in (
        ("unidock_vina", {"receptor_dir": rec_dir}),
        ("gnina_1_3", {"receptor_dir": rec_dir}),
        ("boltz2_conf", {"receptor_dir": rec_dir, "ions": {"ZN": 2}}),
        ("maplight_gnn", {"runner_cmd": "fake --input {input} --output {output}"}),
        ("smartcyp", {"smartcyp_jar": str(fake_jar)}),
    ):
        res = build_tool_adapter(tid, cfg["tools"][tid]).run_molecules(
            task_id="t1_mmp8" if tid in {"unidock_vina", "gnina_1_3", "boltz2_conf"}
            else "t5_openadmet_hlm",
            molecules=[mol], isomers_by_key={}, output_bundle_dir=tmp_path / tid,
            runtime_cfg=cfg["gates"]["runtime"], **extra,
        )
        assert res.rows[0].status == "failed"
        assert res.rows[0].error_code == "timeout"


def test_load_dev_train_inchikeys_raises_when_missing(tmp_path: Path) -> None:
    from assayloop.tools.schema import load_dev_train_inchikeys

    with pytest.raises(FileNotFoundError, match="dev_train_3759.csv"):
        load_dev_train_inchikeys(tmp_path / "empty_private_gt")


def test_standardize_external_smiles_batch_deduplicates_exact_smiles() -> None:
    calls: list[str] = []

    class _FakeResult:
        def __init__(self, key27: str) -> None:
            self.inchikey_27 = key27
            self.inchikey_14 = key27[:14]
            self.stereo_profile = None

    def _fake_std(smi: str | None) -> _FakeResult:
        assert smi is not None
        calls.append(smi)
        suffix = "A" if smi == "CCO" else "B"
        return _FakeResult(f"KEY{suffix}0000000000-UHFFFAOYSA-N")

    records = standardize_external_smiles_batch(
        ["CCO", "CCN", "CCO", "CCN", "CCO"],
        standardizer_fn=_fake_std,
    )
    assert calls == ["CCO", "CCN"]
    assert [r["inchikey_27"] for r in records] == [
        "KEYA0000000000-UHFFFAOYSA-N",
        "KEYB0000000000-UHFFFAOYSA-N",
    ]


def test_gpu_configs_and_rigid_macrocycle_source_checks() -> None:
    import yaml

    repo_root = get_repo_root()
    cfg = load_pilot_tools()
    assert cfg["budget_and_checkpoint1"]["gpu_hourly_cu_rates"]["L4"] == pytest.approx(2.73)
    ud_cfg = cfg["tools"]["unidock_vina"]
    assert ud_cfg["exhaustiveness"] == 32
    assert "search_mode" not in ud_cfg
    assert int(ud_cfg["gpu_batch_chunk_size"]) == 150
    assert cfg["tools"]["boltz2_conf"]["batch_size"] == 10
    assert cfg["tools"]["boltz2_aff"]["batch_size"] == 5
    assert cfg["tools"]["autodock4zn"]["compute_tier"] == "cpu_high_mem"
    assert cfg["tools"]["autodock4"]["compute_tier"] == "cpu_high_mem"
    assert cfg["budget_and_checkpoint1"]["gpu_hourly_cu_rates"]["cpu_high_mem"] == pytest.approx(
        0.26
    )

    envs_dir = repo_root / "configs" / "envs" / "tools"
    gnina_env = yaml.safe_load((envs_dir / "gnina_gpu.yaml").read_text(encoding="utf-8"))
    for lib_name in (
        "libcudart.so.12",
        "libcufft.so.11",
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libcusolver.so.11",
        "libnvToolsExt.so.1",
    ):
        assert lib_name in gnina_env["required_cuda12_libraries"]
    assert "environment_variables" not in gnina_env
    ld_paths = gnina_env["ld_library_paths"]
    assert isinstance(ld_paths, list) and len(ld_paths) == 12
    assert all(isinstance(p, str) and p and not any(ch.isspace() for ch in p) for p in ld_paths)
    joined_ld = ":".join(ld_paths)
    for sub in (
        "cuda_runtime",
        "cublas",
        "cuda_nvrtc",
        "cufft",
        "cusolver",
        "cusparse",
        "nvjitlink",
        "nvtx",
    ):
        assert f"nvidia/{sub}/lib" in joined_ld
    for sys_lib in (
        "/opt/envs/gnina_gpu/lib",
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64-nvidia",
    ):
        assert sys_lib in ld_paths

    unidock_env = yaml.safe_load((envs_dir / "unidock_gpu.yaml").read_text(encoding="utf-8"))
    joined_ud = " ".join(unidock_env["install_commands"])
    assert "-p /opt/envs/unidock_gpu -c conda-forge" in joined_ud
    assert "unidock=1.2.0=cuda129_h426df62_1" in joined_ud

    expected_shas = {
        "unidock_gpu.yaml": {
            "unidock_binary": "ec1e0fbf1f20a213489fabebdba3eba3b10a3dca6c7b35ef30454f262b7c4cbe",
        },
        "gnina_gpu.yaml": {
            "gnina_1_3_binary": "c7e40b0258ff55941b0a0716d28ec9661b2917d809a04bcbab20c20a13b4beb9",
        },
        "boltz2_gpu.yaml": {
            "boltz2_conf_ckpt": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
            "boltz2_aff_ckpt": "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
        },
        "docking_cpu.yaml": {
            "autodock_vina_1_2": "522b974a2b8c87b93facbcf8dde752220224ca82a2e4793f4afea1e28faac5c4",
            "autodock4zn_parameter_file": (
                "12b45d377f081c9f3dc25fba2d4585bb01b8367023f309769e441b8457fb1c00"
            ),
        },
    }
    for fname, name_map in expected_shas.items():
        raw_txt = (envs_dir / fname).read_text(encoding="utf-8")
        assert "TBD_PIN_ON_FIRST_COLAB_RUN" not in raw_txt
        parsed = yaml.safe_load(raw_txt)
        actual = {a["name"]: a["sha256"] for a in parsed["artifacts"]}
        assert actual == name_map
        for digest in actual.values():
            assert len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest)

    admet_raw = (envs_dir / "admet_cpu.yaml").read_text(encoding="utf-8")
    assert "TBD_PIN_ON_FIRST_COLAB_RUN" not in admet_raw
    admet_parsed = yaml.safe_load(admet_raw)
    admet_arts = {a["name"]: a for a in admet_parsed["artifacts"]}
    assert admet_arts["smartcyp_jar"]["sha256"] == (
        "057b20cf0fc0ac3d8e2a0403dfbd4a84595e0a48c8d008d7e7008d4e901297c7"
    )
    assert admet_arts["pksmart_weights"]["sha256"] == (
        "174c01e5b2f167d71dff9e37a1136d0567399b4fdc21e9d86ec252534d60842e"
    )
    assert "admet-ai==2.0.1" in admet_arts["admet_ai_weights"]["package_pin"]

    boltz_env = yaml.safe_load((envs_dir / "boltz2_gpu.yaml").read_text(encoding="utf-8"))
    joined_boltz = " ".join(boltz_env["install_commands"])
    for pkg in (
        "torch==2.15.0",
        "boltz==2.2.1",
        "cuequivariance-ops-cu13==0.14.1",
        "cuequivariance-ops-torch-cu13==0.14.1",
        "cuequivariance-torch==0.14.1",
    ):
        assert pkg in joined_boltz
    assert "boltz[cuda]" not in joined_boltz

    docking_src = (
        repo_root / "src" / "assayloop" / "tools" / "adapters" / "docking.py"
    ).read_text(encoding="utf-8")
    receptors_src = (
        repo_root / "src" / "assayloop" / "tools" / "receptors.py"
    ).read_text(encoding="utf-8")
    assert "MoleculePreparation(rigid_macrocycles=True)" in docking_src
    assert "MoleculePreparation()" not in docking_src
    assert "MoleculePreparation(rigid_macrocycles=True)" in receptors_src
    assert "MoleculePreparation()" not in receptors_src


def test_unidock_batched_command_failures_and_positive_energy_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.docking as docking_mod

    cfg = load_pilot_tools()
    mols = [
        _sample_mol("IK000000000001-UHFFFAOYSA-N"),
        _sample_mol("IK000000000002-UHFFFAOYSA-N"),
        _sample_mol("IK000000000003-UHFFFAOYSA-N"),
    ]
    captured_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd: list[str], **_kw: Any) -> _FakeProc:
        captured_cmds.append(cmd)
        out_dir = Path(cmd[cmd.index("--dir") + 1])
        (out_dir / "IK000000000001-UHFFFAOYSA-N_0_out.pdbqt").write_text(
            "REMARK VINA RESULT:   -9.450      0.000      0.000\n", encoding="utf-8"
        )
        (out_dir / "IK000000000002-UHFFFAOYSA-N_0_out.pdbqt").write_text(
            "REMARK VINA RESULT:   12.300      0.000      0.000\n", encoding="utf-8"
        )
        return _FakeProc()

    monkeypatch.setattr(docking_mod.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(docking_mod, "_prepare_ligand_3d_sdf", lambda *_a: True)
    monkeypatch.setattr(docking_mod, "_convert_sdf_to_pdbqt", lambda *_a, **_kw: True)
    monkeypatch.setattr(docking_mod, "_convert_pose_to_sanitized_sdf", lambda *_a, **_kw: True)
    monkeypatch.setattr(docking_mod.subprocess, "run", _fake_run)

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    (rec_dir / "receptor_clean.pdbqt").write_text("ATOM\n", encoding="utf-8")
    (rec_dir / "docking_box.json").write_text(
        json.dumps({"center_x": 0, "center_y": 0, "center_z": 0,
                    "size_x": 22, "size_y": 22, "size_z": 22}),
        encoding="utf-8",
    )
    res = build_tool_adapter("unidock_vina", cfg["tools"]["unidock_vina"]).run_molecules(
        task_id="t1_mmp8", molecules=mols, isomers_by_key={},
        output_bundle_dir=tmp_path / "out", receptor_dir=rec_dir,
        runtime_cfg=cfg["gates"]["runtime"],
    )
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--gpu_batch" in cmd and "--exhaustiveness" in cmd and "32" in cmd
    assert "--search_mode" not in cmd and "--max_step" not in cmd
    mode_cmd = docking_mod._build_unidock_vina_cmd(
        "/bin/unidock", rec_dir / "receptor_clean.pdbqt",
        {"center_x": 0, "center_y": 0, "center_z": 0, "size_x": 22, "size_y": 22, "size_z": 22},
        [rec_dir / "lig.pdbqt"], tmp_path / "mode_out",
        search_mode="balance", exhaustiveness=8, num_modes=1, seed=42,
    )
    assert "--search_mode" in mode_cmd and "balance" in mode_cmd
    assert "--exhaustiveness" not in mode_cmd and "--max_step" not in mode_cmd
    by_key = {row.inchikey_27: row for row in res.rows}
    assert by_key["IK000000000001-UHFFFAOYSA-N"].status == "ok"
    assert by_key["IK000000000001-UHFFFAOYSA-N"].primary_score == pytest.approx(-9.45)
    assert by_key["IK000000000002-UHFFFAOYSA-N"].status == "ok"
    assert by_key["IK000000000002-UHFFFAOYSA-N"].primary_score == pytest.approx(12.3)
    assert by_key["IK000000000002-UHFFFAOYSA-N"].extra_metrics["positive_energy_flag"] is True
    assert by_key["IK000000000003-UHFFFAOYSA-N"].status == "failed"
    assert by_key["IK000000000003-UHFFFAOYSA-N"].error_code == "docking_failed"
    assert res.diagnostics["positive_energy_count"] == 1


def test_boltz2_per_chain_iptm_breakdown(tmp_path: Path) -> None:
    from assayloop.tools.adapters.boltz2 import _parse_boltz_outputs

    out_sub = tmp_path / "boltz_t2"
    out_sub.mkdir()
    (out_sub / "pred.cif").write_text(
        "loop_\n_atom_site.group_PDB\n_atom_site.auth_asym_id\n"
        "ATOM A\nATOM L\nHETATM LIG\n",
        encoding="utf-8",
    )
    (out_sub / "confidence_pred.json").write_text(
        json.dumps({
            "pair_chains_iptm": {
                "2": {"0": 0.82, "1": 0.44},
                "0": {"2": 0.61},
                "1": {"2": 0.31},
            },
            "ligand_iptm": 0.77,
        }),
        encoding="utf-8",
    )
    parsed = _parse_boltz_outputs(out_sub, ["A", "L"], predict_affinity=False, elapsed=2.0)
    assert parsed["status"] == "ok"
    assert parsed["score"] == pytest.approx(0.82)
    assert parsed["extra_metrics"]["pair_chains_iptm_p2l"] == pytest.approx(0.61)
    by_chain = json.loads(parsed["extra_metrics"]["pair_chains_iptm_by_chain"])
    assert by_chain == {"A": {"l2p": 0.82, "p2l": 0.61}, "L": {"l2p": 0.44, "p2l": 0.31}}


def _write_fake_boltz_stem_pred(
    pred_dir: Path,
    stem: str,
    *,
    l2p: float,
    p2l: float = 0.71,
    ligand_iptm: float = 0.91,
    complex_plddt: float = 0.93,
    aff_val: float | None = None,
    aff_prob: float | None = None,
) -> Path:
    pred_dir.mkdir(parents=True, exist_ok=True)
    (pred_dir / f"{stem}_model_0.cif").write_text(
        "loop_\n_atom_site.group_PDB\n_atom_site.auth_asym_id\nATOM A\nHETATM LIG\n",
        encoding="utf-8",
    )
    (pred_dir / f"confidence_{stem}_model_0.json").write_text(
        json.dumps({
            "pair_chains_iptm": {"1": {"0": l2p}, "0": {"1": p2l}},
            "ligand_iptm": ligand_iptm,
            "complex_plddt": complex_plddt,
            "complex_iplddt": complex_plddt,
            "complex_pde": 0.31,
            "complex_ipde": 0.35,
        }),
        encoding="utf-8",
    )
    if aff_val is not None:
        (pred_dir / f"affinity_{stem}.json").write_text(
            json.dumps({
                "affinity_pred_value": aff_val,
                "affinity_probability_binary": aff_prob,
            }),
            encoding="utf-8",
        )
    return pred_dir


def test_boltz2_directory_batching_checkpoint_resume_and_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.boltz2 as boltz_mod

    cfg = load_pilot_tools()
    mol_b = _sample_mol("BBBBBBBBBBBBBB-UHFFFAOYSA-N")
    mol_a = _sample_mol("AAAAAAAAAAAAAA-UHFFFAOYSA-N")
    isomers = {
        mol_a.inchikey_27: {
            "isomer_smiles": ["CCO", "CCN"], "n_isomers_kept": 2, "is_truncated": False
        },
        mol_b.inchikey_27: {"isomer_smiles": ["CCC"], "n_isomers_kept": 1, "is_truncated": False},
    }
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    (rec_dir / "chain_sequences.json").write_text(json.dumps({"A": "AAA"}), encoding="utf-8")
    submitted_batches: list[list[str]] = []
    call_idx = {"n": 0}

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd: list[str], **_kw: Any) -> _FakeProc:
        in_dir = Path(cmd[cmd.index("predict") + 1])
        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
        stems = sorted(p.stem for p in in_dir.glob("*.yaml"))
        submitted_batches.append(stems)
        call_idx["n"] += 1
        scores = {
            f"{mol_a.inchikey_27}__00": 0.81,
            f"{mol_a.inchikey_27}__01": 0.94,
            f"{mol_b.inchikey_27}__00": 0.88,
        }
        for stem in stems:
            # Omit mol_b on pass 1 to verify explicit partial-failure reporting and resume.
            if call_idx["n"] == 1 and stem == f"{mol_b.inchikey_27}__00":
                continue
            _write_fake_boltz_stem_pred(
                out_dir / f"boltz_results_{in_dir.name}" / "predictions" / stem,
                stem, l2p=scores[stem],
            )
        return _FakeProc()

    monkeypatch.setattr(boltz_mod.shutil, "which", lambda _name: "/bin/boltz")
    monkeypatch.setattr(boltz_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _cif, _smi, dst, _ik: (dst.write_text("M  END\n$$$$\n", encoding="utf-8") or True),
    )

    ckpt_path = tmp_path / "work" / "checkpoint.json"
    adapter = build_tool_adapter("boltz2_conf", cfg["tools"]["boltz2_conf"])
    res1 = adapter.run_molecules(
        task_id="t1_mmp8", molecules=[mol_b, mol_a], isomers_by_key=isomers,
        output_bundle_dir=tmp_path / "out1", receptor_dir=rec_dir,
        work_dir=tmp_path / "work", checkpoint_path=ckpt_path, batch_size=3, ions={"ZN": 2},
    )
    assert submitted_batches == [[
        f"{mol_a.inchikey_27}__00",
        f"{mol_a.inchikey_27}__01",
        f"{mol_b.inchikey_27}__00",
    ]]
    assert ckpt_path.is_file()
    ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert ckpt_data["tool_id"] == "boltz2_conf" and ckpt_data["seed"] == 42
    for stem in (f"{mol_a.inchikey_27}__00", f"{mol_a.inchikey_27}__01"):
        entry = ckpt_data["completed"][stem]
        assert "predictions" in entry["prediction_dir"]
        assert "chunk_0000_out" not in entry["prediction_dir"]
        assert "predictions" in entry["pose_path"]
        assert "chunk_0000_out" not in entry["pose_path"]
    by_key1 = {r.inchikey_27: r for r in res1.rows}
    assert by_key1[mol_a.inchikey_27].status == "ok"
    assert by_key1[mol_a.inchikey_27].primary_score == pytest.approx(0.94)
    assert by_key1[mol_b.inchikey_27].status == "failed"
    assert by_key1[mol_b.inchikey_27].error_code == "cofolding_failed"

    # Resume in the exact same work_dir so chunk_0000_out is deleted and overwritten.
    res2 = adapter.run_molecules(
        task_id="t1_mmp8", molecules=[mol_b, mol_a], isomers_by_key=isomers,
        output_bundle_dir=tmp_path / "out2", receptor_dir=rec_dir,
        work_dir=tmp_path / "work", checkpoint_path=ckpt_path, batch_size=3, ions={"ZN": 2},
    )
    assert submitted_batches[1] == [f"{mol_b.inchikey_27}__00"]
    assert res2.diagnostics["resumed_isomers"] == 2
    assert res2.diagnostics["executed_isomers"] == 1
    by_key2 = {r.inchikey_27: r for r in res2.rows}
    assert by_key2[mol_a.inchikey_27].status == "ok"
    assert by_key2[mol_a.inchikey_27].primary_score == pytest.approx(0.94)
    assert by_key2[mol_b.inchikey_27].status == "ok"
    assert by_key2[mol_b.inchikey_27].primary_score == pytest.approx(0.88)
    for mol in (mol_a, mol_b):
        assert (tmp_path / "out2" / "poses" / f"{mol.inchikey_27}.cif").is_file()
        assert (tmp_path / "out2" / "poses" / f"{mol.inchikey_27}_ligand.sdf").is_file()

    # Different seed invalidates prior checkpoint entries and reruns all isomers.
    res3 = adapter.run_molecules(
        task_id="t1_mmp8", molecules=[mol_b, mol_a], isomers_by_key=isomers,
        output_bundle_dir=tmp_path / "out3", receptor_dir=rec_dir,
        work_dir=tmp_path / "work", checkpoint_path=ckpt_path, batch_size=3, seed=99,
        ions={"ZN": 2},
    )
    assert res3.diagnostics["resumed_isomers"] == 0
    assert res3.diagnostics["executed_isomers"] == 3
    assert len(submitted_batches[2]) == 3

    # Corrupted confidence JSON yields explicit invalid_output instead of crashing the batch.
    bad_dir = tmp_path / "corrupt_pred"
    bad_dir.mkdir()
    (bad_dir / "pred.cif").write_text(
        "loop_\n_atom_site.group_PDB\n_atom_site.auth_asym_id\nATOM A\nHETATM LIG\n",
        encoding="utf-8",
    )
    (bad_dir / "confidence_pred.json").write_text("{corrupt json", encoding="utf-8")
    bad_parsed = boltz_mod._parse_boltz_outputs(bad_dir, ["A"], predict_affinity=False, elapsed=1.0)
    assert bad_parsed["status"] == "failed" and bad_parsed["error_code"] == "invalid_output"


def test_boltz2_shared_trunk_conf_export_matches_aff_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.boltz2 as boltz_mod
    from assayloop.tools.adapters.boltz2 import export_boltz2_conf_from_aff_predictions

    cfg = load_pilot_tools()
    mol = _sample_mol("FMEHHGANHOSPDY-HSZRJFAPSA-N")
    isomers = {
        mol.inchikey_27: {
            "isomer_smiles": ["CCO", "CCN"], "n_isomers_kept": 2, "is_truncated": False
        }
    }
    aff_root = tmp_path / "aff_preds"
    _write_fake_boltz_stem_pred(
        aff_root / "chunk_0000_out" / "boltz_results_batch_0000" / "predictions"
        / f"{mol.inchikey_27}__00",
        f"{mol.inchikey_27}__00",
        l2p=0.9877482056617737, p2l=0.7605170011520386,
        ligand_iptm=0.9867201447486877, complex_plddt=0.9715555906295776,
        aff_val=-1.3298726081848145, aff_prob=0.9901142716407776,
    )
    _write_fake_boltz_stem_pred(
        aff_root / "chunk_0000_out" / "boltz_results_batch_0000" / "predictions"
        / f"{mol.inchikey_27}__01",
        f"{mol.inchikey_27}__01",
        l2p=0.9211111111111111, p2l=0.701,
        ligand_iptm=0.915, complex_plddt=0.941,
        aff_val=-2.5, aff_prob=0.999,
    )
    monkeypatch.setattr(boltz_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _cif, _smi, dst, _ik: (dst.write_text("M  END\n$$$$\n", encoding="utf-8") or True),
    )

    exp_dir = tmp_path / "conf_bundle"
    exported = export_boltz2_conf_from_aff_predictions(
        task_id="t1_mmp8", molecules=[mol], isomers_by_key=isomers,
        aff_predictions_root=aff_root, output_bundle_dir=exp_dir,
        conf_config=cfg["tools"]["boltz2_conf"], chain_sequences={"A": "AAA"},
        write_bundle=True,
    )
    assert exported.diagnostics["derived_from_aff_predictions"] is True
    assert exported.rows[0].primary_score == 0.9877482056617737
    assert exported.rows[0].extra_metrics["ligand_iptm"] == 0.9867201447486877
    assert "affinity_pred_value" not in exported.rows[0].extra_metrics
    loaded = read_tool_output_bundle(exp_dir, verify_sha256=True)
    assert loaded.rows[0].primary_score == 0.9877482056617737
    assert (exp_dir / "poses" / f"{mol.inchikey_27}.cif").is_file()
    assert (exp_dir / "poses" / f"{mol.inchikey_27}_ligand.sdf").is_file()

    via_adapter = build_tool_adapter("boltz2_conf", cfg["tools"]["boltz2_conf"]).run_molecules(
        task_id="t1_mmp8", molecules=[mol], isomers_by_key=isomers,
        output_bundle_dir=tmp_path / "conf_via_adapter",
        chain_sequences={"A": "AAA"}, shared_aff_predictions_dir=aff_root,
    )
    assert via_adapter.rows[0].primary_score == exported.rows[0].primary_score


def test_autodock4_adapter_supports_cli_and_python_vina_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.docking as docking_mod

    cfg = load_pilot_tools()
    mol = _sample_mol("AAAAAAAAAAAAAA-UHFFFAOYSA-N")
    rec_dir = tmp_path / "rec"
    (rec_dir / "autodock4zn_maps").mkdir(parents=True)
    (rec_dir / "autodock4_maps").mkdir(parents=True)

    monkeypatch.setattr(docking_mod, "_prepare_ligand_3d_sdf", lambda *_a: True)
    monkeypatch.setattr(docking_mod, "_convert_sdf_to_pdbqt", lambda *_a, **_kw: True)
    monkeypatch.setattr(docking_mod, "_convert_pose_to_sanitized_sdf", lambda *_a, **_kw: True)

    seen_cli: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd: list[str], **_kw: Any) -> _FakeProc:
        seen_cli.append(cmd)
        out_path = Path(cmd[cmd.index("--out") + 1])
        out_path.write_text("REMARK VINA RESULT:   -10.305      0.0      0.0\n", encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(docking_mod.shutil, "which", lambda _name: "/usr/bin/vina")
    monkeypatch.setattr(docking_mod.subprocess, "run", _fake_run)
    cli_zn = build_tool_adapter("autodock4zn", cfg["tools"]["autodock4zn"]).run_molecules(
        task_id="t1_mmp8", molecules=[mol], isomers_by_key={},
        output_bundle_dir=tmp_path / "cli_zn", receptor_dir=rec_dir,
    )
    assert cli_zn.diagnostics["backend"] == "cli"
    assert cli_zn.rows[0].primary_score == pytest.approx(-10.305)
    assert seen_cli[0][seen_cli[0].index("--maps") + 1].endswith("receptor_tz")

    calls: list[tuple[str, Any]] = []

    class _FakeVina:
        def __init__(self, sf_name: str, seed: int, verbosity: int = 1) -> None:
            calls.append(("init", (sf_name, seed, verbosity)))

        def load_maps(self, prefix: str) -> None:
            calls.append(("load_maps", prefix))

        def set_ligand_from_file(self, lig: str) -> None:
            calls.append(("set_ligand", lig))

        def dock(self, exhaustiveness: int, n_poses: int) -> None:
            calls.append(("dock", (exhaustiveness, n_poses)))

        def write_poses(self, out_file: str, n_poses: int, overwrite: bool) -> None:
            assert n_poses == 1 and overwrite is True
            Path(out_file).write_text(
                "REMARK VINA RESULT:   -11.412      0.0      0.0\n", encoding="utf-8"
            )

        def energies(self, n_poses: int = 1) -> list[list[float]]:
            return [[-11.412]]

    fake_mod = ModuleType("vina")
    setattr(fake_mod, "Vina", _FakeVina)
    monkeypatch.setitem(sys.modules, "vina", fake_mod)
    monkeypatch.setattr(docking_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        docking_mod.importlib.util, "find_spec",
        lambda name: object() if name == "vina" else None,
    )
    py_ad4 = build_tool_adapter("autodock4", cfg["tools"]["autodock4"]).run_molecules(
        task_id="t2_fxa", molecules=[mol], isomers_by_key={},
        output_bundle_dir=tmp_path / "py_ad4", receptor_dir=rec_dir, seed=42,
    )
    assert py_ad4.diagnostics["backend"] == "python_vina"
    assert py_ad4.rows[0].status == "ok"
    assert py_ad4.rows[0].primary_score == pytest.approx(-11.412)
    assert calls[0] == ("init", ("ad4", 42, 0))
    assert str(calls[1][1]).endswith("receptor")

    monkeypatch.setattr(docking_mod.importlib.util, "find_spec", lambda _name: None)
    missing = build_tool_adapter("autodock4", cfg["tools"]["autodock4"]).run_molecules(
        task_id="t2_fxa", molecules=[mol], isomers_by_key={},
        output_bundle_dir=tmp_path / "missing_ad4", receptor_dir=rec_dir,
    )
    assert missing.rows[0].status == "failed"
    assert missing.rows[0].error_code == "missing_dependency"


def test_tool_score_row_rejects_non_finite_scores() -> None:
    bad_values = (float("nan"), float("inf"), float("-inf"))
    for val in bad_values:
        with pytest.raises(ValueError, match="finite primary_score"):
            ToolScoreRow(
                inchikey_27="AAAAAAAAAAAAAA-UHFFFAOYSA-N", status="ok",
                primary_score=val, mean_score=0.5,
                n_isomers_enumerated=1, n_isomers_succeeded=1,
                is_truncated=False, runtime_sec=1.0,
            ).validate()
        with pytest.raises(ValueError, match="finite mean_score"):
            ToolScoreRow(
                inchikey_27="AAAAAAAAAAAAAA-UHFFFAOYSA-N", status="ok",
                primary_score=0.5, mean_score=val,
                n_isomers_enumerated=1, n_isomers_succeeded=1,
                is_truncated=False, runtime_sec=1.0,
            ).validate()


def test_boltz2_checkpoint_input_fingerprint_invalidation_and_msa_relocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.boltz2 as boltz_mod

    cfg = load_pilot_tools()
    mol = _sample_mol("AAAAAAAAAAAAAA-UHFFFAOYSA-N")
    work_dir = tmp_path / "work"
    ckpt_path = work_dir / "checkpoint.json"
    calls: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd: list[str], **_kw: Any) -> _FakeProc:
        in_dir = Path(cmd[cmd.index("predict") + 1])
        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
        stems = sorted(p.stem for p in in_dir.glob("*.yaml"))
        calls.append(stems)
        for stem in stems:
            _write_fake_boltz_stem_pred(
                out_dir / f"boltz_results_{in_dir.name}" / "predictions" / stem,
                stem, l2p=0.91,
            )
        return _FakeProc()

    monkeypatch.setattr(boltz_mod.shutil, "which", lambda _name: "/bin/boltz")
    monkeypatch.setattr(boltz_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _cif, _smi, dst, _ik: (dst.write_text("M  END\n$$$$\n", encoding="utf-8") or True),
    )

    def _make_rec(name: str, seq: str, msa_text: str) -> Path:
        rec = tmp_path / name
        msa_dir = rec / "msa"
        msa_dir.mkdir(parents=True, exist_ok=True)
        (rec / "chain_sequences.json").write_text(json.dumps({"A": seq}), encoding="utf-8")
        (msa_dir / "msa_A.csv").write_text(msa_text, encoding="utf-8")
        return rec

    adapter = build_tool_adapter("boltz2_conf", cfg["tools"]["boltz2_conf"])
    rec_base = _make_rec("rec_base", "AAA", "key,sequence\n0,AAA\n")
    rec_seq = _make_rec("rec_seq", "AAB", "key,sequence\n0,AAA\n")
    rec_msa_diff = _make_rec("rec_msa_diff", "AAA", "key,sequence\n0,AAB\n")
    rec_relocated = _make_rec("rec_relocated", "AAA", "key,sequence\n0,AAA\n")

    def _run_case(tag: str, task_id: str, rec: Path, ions: dict[str, int]) -> Any:
        return adapter.run_molecules(
            task_id=task_id, molecules=[mol], isomers_by_key={},
            output_bundle_dir=tmp_path / tag, receptor_dir=rec,
            ions=ions, work_dir=work_dir, checkpoint_path=ckpt_path,
            batch_size=2, seed=42,
        )

    res0 = _run_case("o0", "t1_mmp8", rec_base, {"ZN": 2})
    assert len(calls) == 1 and res0.diagnostics["executed_isomers"] == 1
    base_fp = res0.diagnostics["input_fingerprint"]

    # Mutating task_id, chain_sequences, ions, or equal-size MSA content invalidates checkpoint.
    for tag, tid, rec, ions in (
        ("o1_task", "t2_fxa", rec_base, {"ZN": 2}),
        ("o2_seq", "t1_mmp8", rec_seq, {"ZN": 2}),
        ("o3_ions", "t1_mmp8", rec_base, {"ZN": 1}),
        ("o4_msa", "t1_mmp8", rec_msa_diff, {"ZN": 2}),
    ):
        before = len(calls)
        res = _run_case(tag, tid, rec, ions)
        assert len(calls) == before + 1
        assert res.diagnostics["resumed_isomers"] == 0
        assert res.diagnostics["executed_isomers"] == 1
        assert res.diagnostics["input_fingerprint"] != base_fp

    # Legacy checkpoint missing input_fingerprint is rejected and rewritten cleanly.
    res_base = _run_case("o5_base", "t1_mmp8", rec_base, {"ZN": 2})
    legacy = json.loads(ckpt_path.read_text(encoding="utf-8"))
    legacy.pop("input_fingerprint")
    ckpt_path.write_text(json.dumps(legacy), encoding="utf-8")
    before = len(calls)
    res_legacy = _run_case("o6_legacy", "t1_mmp8", rec_base, {"ZN": 2})
    assert len(calls) == before + 1
    assert res_legacy.diagnostics["resumed_isomers"] == 0
    assert res_legacy.diagnostics["input_fingerprint"] == res_base.diagnostics["input_fingerprint"]

    # Relocating identical MSA content to a different directory preserves input_fingerprint.
    before = len(calls)
    res_reloc = _run_case("o7_reloc", "t1_mmp8", rec_relocated, {"ZN": 2})
    assert len(calls) == before
    assert res_reloc.diagnostics["resumed_isomers"] == 1
    assert res_reloc.diagnostics["executed_isomers"] == 0
    assert res_reloc.diagnostics["input_fingerprint"] == base_fp


def test_boltz2_hardening_ions_env_oom_and_bond_order_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types
    import assayloop.tools.adapters.boltz2 as boltz_mod

    cfg = load_pilot_tools()
    mol = _sample_mol("CCCCCCCCCCCCCC-UHFFFAOYSA-N")
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    (rec_dir / "chain_sequences.json").write_text(json.dumps({"A": "AAA"}), encoding="utf-8")
    adapter = build_tool_adapter("boltz2_conf", cfg["tools"]["boltz2_conf"])

    with pytest.raises(ValueError, match="explicit ions mapping"):
        adapter.run_molecules(
            task_id="t1_mmp8", molecules=[mol], isomers_by_key={},
            output_bundle_dir=tmp_path / "no_ions", receptor_dir=rec_dir,
        )
    with pytest.raises(ValueError, match="explicit ions mapping"):
        adapter.run_molecules(
            task_id="t1_mmp8", molecules=[mol], isomers_by_key={},
            output_bundle_dir=tmp_path / "none_ions", receptor_dir=rec_dir, ions=None,
        )

    env_default = boltz_mod._build_boltz_subprocess_env({"OTHER": "1"})
    assert env_default["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    env_merged = boltz_mod._build_boltz_subprocess_env(
        {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}
    )
    assert env_merged["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128,expandable_segments:True"
    env_kept = boltz_mod._build_boltz_subprocess_env(
        {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False,max_split_size_mb:64"}
    )
    assert env_kept["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:False,max_split_size_mb:64"
    )

    captured_env: list[dict[str, str]] = []

    class _OomProc:
        returncode = 1
        stdout = ""
        stderr = "torch.OutOfMemoryError: CUDA out of memory."

    def _fake_oom_run(_cmd: list[str], **kw: Any) -> _OomProc:
        captured_env.append(dict(kw["env"]))
        return _OomProc()

    monkeypatch.setattr(boltz_mod.shutil, "which", lambda _name: "/bin/boltz")
    monkeypatch.setattr(boltz_mod.subprocess, "run", _fake_oom_run)
    res_oom = adapter.run_molecules(
        task_id="t2_fxa", molecules=[mol], isomers_by_key={},
        output_bundle_dir=tmp_path / "oom_out", receptor_dir=rec_dir, ions={},
    )
    assert "expandable_segments:True" in captured_env[0]["PYTORCH_CUDA_ALLOC_CONF"]
    assert res_oom.rows[0].status == "failed"
    assert res_oom.rows[0].error_code == "cuda_oom"

    fake_atom = types.SimpleNamespace(
        serial=1, name="C1", element=types.SimpleNamespace(name="C"),
        pos=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )
    fake_res = [fake_atom]

    class _FakeChain:
        name = "LIG"

        def __iter__(self) -> Any:
            return iter([fake_res])

    fake_gemmi = types.SimpleNamespace(read_structure=lambda _p: [[_FakeChain()]])
    fake_chem = types.SimpleNamespace(
        MolFromSmiles=lambda _s: object(),
        MolFromPDBBlock=lambda *_a, **_kw: object(),
        SDWriter=lambda _p: None,
    )

    def _raise_bond_order(*_a: Any) -> Any:
        raise ValueError("No matching substructure found")

    fake_allchem = types.SimpleNamespace(AssignBondOrdersFromTemplate=_raise_bond_order)
    fake_chem.AllChem = fake_allchem
    fake_rdkit = types.SimpleNamespace(Chem=fake_chem)
    monkeypatch.setitem(sys.modules, "gemmi", fake_gemmi)
    monkeypatch.setitem(sys.modules, "rdkit", fake_rdkit)
    monkeypatch.setitem(sys.modules, "rdkit.Chem", fake_chem)
    monkeypatch.setitem(sys.modules, "rdkit.Chem.AllChem", fake_allchem)
    dest_sdf = tmp_path / "broken_ligand.sdf"
    assert boltz_mod.extract_bond_order_restored_ligand_sdf(
        tmp_path / "dummy.cif", "CCO", dest_sdf, mol.inchikey_27
    ) is False
    assert not dest_sdf.exists()


def test_budget_cpu_high_mem_and_shared_trunk_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.boltz2 as boltz_mod

    cfg = load_pilot_tools()
    budget = estimate_prerun_cu_budget(
        isomer_counts_by_task={"t1_mmp8": 779, "t2_fxa": 1080},
        measured_sec_per_isomer={
            "t1_mmp8": {"autodock4zn": 37.29, "boltz2_aff": 71.349, "boltz2_conf": 71.293},
            "t2_fxa": {"autodock4": 71.21, "boltz2_conf": 32.404},
        },
        tool_compute_tiers={
            "autodock4zn": "cpu_high_mem",
            "autodock4": "cpu_high_mem",
            "boltz2_aff": "L4",
            "boltz2_conf": "L4",
        },
        budget_cfg=cfg["budget_and_checkpoint1"],
        admitted_tool_ids_by_task={
            "t1_mmp8": ["autodock4zn", "boltz2_aff", "boltz2_conf"],
            "t2_fxa": ["autodock4", "boltz2_conf"],
        },
        shared_trunk_sources_by_task={"t1_mmp8": {"boltz2_conf": "boltz2_aff"}},
    )
    items = {(i["task_id"], i["tool_id"]): i for i in budget["breakdown"]}
    assert items[("t1_mmp8", "autodock4zn")]["hourly_cu_rate"] == pytest.approx(0.26)
    assert items[("t1_mmp8", "boltz2_conf")]["estimated_cu"] == 0.0
    assert items[("t1_mmp8", "boltz2_conf")]["estimated_hours"] == 0.0
    assert items[("t1_mmp8", "boltz2_conf")]["derived_from_tool"] == "boltz2_aff"
    assert items[("t1_mmp8", "boltz2_conf")]["incremental_gpu_runtime_sec"] == 0.0
    assert items[("t2_fxa", "boltz2_conf")]["estimated_cu"] > 20.0

    mol = _sample_mol("FMEHHGANHOSPDY-HSZRJFAPSA-N")
    aff_root = tmp_path / "aff_preds"
    _write_fake_boltz_stem_pred(
        aff_root / "predictions" / f"{mol.inchikey_27}__00",
        f"{mol.inchikey_27}__00",
        l2p=0.91,
    )
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _cif, _smi, dst, _ik: (dst.write_text("M  END\n$$$$\n", encoding="utf-8") or True),
    )
    res = boltz_mod.export_boltz2_conf_from_aff_predictions(
        task_id="t1_mmp8", molecules=[mol], isomers_by_key={},
        aff_predictions_root=aff_root, output_bundle_dir=tmp_path / "conf_out",
        conf_config=cfg["tools"]["boltz2_conf"], chain_sequences={"A": "AAA"},
        write_bundle=False,
    )
    assert res.diagnostics["derived_from_aff_predictions"] is True
    assert res.diagnostics["incremental_gpu_runtime_sec"] == 0.0


def test_cli_aggregate_only_reevaluates_repro_and_isolates_failed_tools(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_dir = tmp_path / "stage2_audit"
    keys = [f"REVALKY{i:07d}-UHFFFAOYSA-N" for i in range(12)]
    gt_rows = [
        {
            "inchikey_27": k, "inchikey_14": k[:14], "raw_id": f"RAW_{i}",
            "standardized_smiles": "CCO", "raw_target_text": "7.0", "target_numeric": "7.0",
            "target_modifier": "=", "is_exact": "true", "is_hit": "false",
            "official_series": "SER_SECRET", "date": "2004-06-15",
            "stereo_spec_status": "achiral_none", "needs_3d_stereo_enumeration": "false",
            "is_ambiguous_14_group": "false", "ambiguous_14_group_id": "",
            "ambiguous_14_reason": "", "agg_avg_d60": "0",
        }
        for i, k in enumerate(keys)
    ]
    _write_fake_gt(data_root / "private_gt", "t1_mmp8", gt_rows)
    for tid in ("t1_mmp8", "t2_fxa"):
        rec = data_root / "receptors" / tid
        rec.mkdir(parents=True)
        (rec / "receptor_clean.pdb").write_text("ok\n", encoding="utf-8")
    eligible = {
        tid: {"eligible_for_gpu_smoke": True}
        for tid in ("unidock_vina", "gnina_1_3", "boltz2_conf", "boltz2_aff", "autodock4zn")
    }
    eligible["metalprognet"] = {"eligible_for_gpu_smoke": False}
    out_dir.mkdir(parents=True)
    (out_dir / "cpu_pruning_manifest.json").write_text(
        json.dumps({"by_task": {"t1_mmp8": eligible}}), encoding="utf-8"
    )
    repro_dir = out_dir / "repro"
    repro_dir.mkdir()
    base_scores = [float(-i) for i in range(12)]
    # Passing tools (with stale passed=false on boltz2_aff that must flip to true)
    # plus a failing tool (autodock4zn) identical in ranking to unidock_vina that must NOT
    # prune unidock_vina or force Checkpoint 1 HOLD.
    specs = (
        ("unidock_vina", "sdf", base_scores, {
            "passed": True, "status_match_fraction": 1.0, "spearman": 0.998,
            "median_abs_diff": 0.02, "max_abs_diff": 0.14, "pose_rmsd_max_angstrom": 1.2,
        }),
        ("gnina_1_3", "sdf", [float(i if i % 2 == 0 else 11 - i) for i in range(12)], {
            "passed": True, "status_match_fraction": 1.0, "spearman": 1.0,
            "median_abs_diff": 0.0, "max_abs_diff": 0.0,
        }),
        ("boltz2_aff", "boltz2_cif_and_sdf", [6.0 + 0.1 * ((i * 7) % 12) for i in range(12)], {
            "passed": False, "status_match_fraction": 1.0, "spearman": 1.0,
            "median_abs_diff": 0.0, "max_abs_diff": 0.047,
        }),
        ("boltz2_conf", "boltz2_cif_and_sdf", [0.5 + 0.02 * ((i * 5) % 12) for i in range(12)], {
            "passed": False, "status_match_fraction": 1.0, "spearman": 1.0,
            "median_abs_diff": 0.0, "max_abs_diff": 0.027,
        }),
        ("autodock4zn", "sdf", base_scores, {
            "passed": True, "status_match_fraction": 1.0, "spearman": 1.0,
            "median_abs_diff": 0.0, "max_abs_diff": 0.5,
        }),
    )
    for tool_id, pose_fmt, score_seq, repro_payload in specs:
        rows = [_ok_row(k, score_seq[i], runtime=1.0) for i, k in enumerate(keys)]
        _write_fake_pose_bundle(
            data_root / "tool_outputs_smoke" / "t1_mmp8" / tool_id,
            "t1_mmp8", tool_id, rows, pose_fmt,
        )
        (repro_dir / f"t1_mmp8__{tool_id}.json").write_text(
            json.dumps(repro_payload), encoding="utf-8"
        )
        if tool_id in {"unidock_vina", "gnina_1_3", "autodock4zn"}:
            _write_fake_pose_bundle(
                out_dir / "redundancy" / "t1_mmp8" / tool_id,
                "t1_mmp8", tool_id, rows, pose_fmt,
            )

    cli = _load_script_module("run_stage2_audit.py")
    rc = cli.main([
        "--phase", "gpu_smoke", "--aggregate-only", "--tasks", "t1_mmp8",
        "--data-root", str(data_root), "--output-dir", str(out_dir),
    ])
    assert rc == 0
    audit = json.loads((out_dir / "stage2_audit_report.json").read_text(encoding="utf-8"))
    assert audit["checkpoint1"]["status"] == "PASS"
    assert audit["reproducibility"]["t1_mmp8"]["boltz2_aff"]["passed"] is True
    assert audit["reproducibility"]["t1_mmp8"]["boltz2_conf"]["passed"] is True
    assert audit["reproducibility"]["t1_mmp8"]["autodock4zn"]["passed"] is False
    assert audit["redundancy"]["t1_mmp8"]["pruning"]["pruned_tools"] == {} or (
        "unidock_vina" not in audit["redundancy"]["t1_mmp8"]["pruning"]["pruned_tools"]
    )
    assert "autodock4zn" not in audit["redundancy"]["t1_mmp8"]["matrix"]
    budget_map = {(i["task_id"], i["tool_id"]): i for i in audit["budget"]["breakdown"]}
    assert budget_map[("t1_mmp8", "boltz2_conf")]["estimated_cu"] == 0.0
    assert budget_map[("t1_mmp8", "boltz2_conf")]["derived_from_tool"] == "boltz2_aff"


def test_wave1_gates_docking_timeouts_and_boltz2_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.adapters.boltz2 as boltz_mod
    import assayloop.tools.adapters.docking as docking_mod

    cfg = load_pilot_tools()
    assert "docking_exhaustiveness" not in cfg["smoke_test"]
    r_cfg = cfg["gates"]["runtime"]
    assert r_cfg["cpu_physics_subprocess_timeout_sec"] == 360
    cpu_fast = evaluate_runtime_gate(
        29.0, is_cofolding=False, runtime_cfg=r_cfg, compute_tier="cpu"
    )
    assert cpu_fast["passed"] and cpu_fast["runtime_tier"] == "fast_tool"
    assert not evaluate_runtime_gate(
        31.0, is_cofolding=False, runtime_cfg=r_cfg, compute_tier="cpu"
    )["passed"]
    cpu_dock = evaluate_runtime_gate(
        71.2, is_cofolding=False, runtime_cfg=r_cfg, compute_tier="cpu_high_mem"
    )
    assert cpu_dock["passed"] and cpu_dock["runtime_tier"] == "cpu_physics_docking"

    ud_timeouts: list[float] = []
    ad4_timeouts: list[float] = []

    class _OkProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_ud_run(cmd: list[str], **kw: Any) -> _OkProc:
        ud_timeouts.append(float(kw["timeout"]))
        out_dir = Path(cmd[cmd.index("--dir") + 1])
        for idx in range(11):
            (out_dir / f"IK{idx:012d}-UHFFFAOYSA-N_0_out.pdbqt").write_text(
                "REMARK VINA RESULT:   -9.0      0.0      0.0\n", encoding="utf-8"
            )
        return _OkProc()

    monkeypatch.setattr(docking_mod.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(docking_mod, "_prepare_ligand_3d_sdf", lambda *_a: True)
    monkeypatch.setattr(docking_mod, "_convert_sdf_to_pdbqt", lambda *_a, **_kw: True)
    monkeypatch.setattr(docking_mod, "_convert_pose_to_sanitized_sdf", lambda *_a, **_kw: True)
    monkeypatch.setattr(docking_mod.subprocess, "run", _fake_ud_run)
    rec = tmp_path / "rec"
    (rec / "autodock4_maps").mkdir(parents=True)
    (rec / "receptor_clean.pdbqt").write_text("ATOM\n", encoding="utf-8")
    (rec / "docking_box.json").write_text(
        json.dumps({"center_x": 0, "center_y": 0, "center_z": 0,
                    "size_x": 22, "size_y": 22, "size_z": 22}),
        encoding="utf-8",
    )
    mols11 = [_sample_mol(f"IK{i:012d}-UHFFFAOYSA-N") for i in range(11)]
    build_tool_adapter("unidock_vina", cfg["tools"]["unidock_vina"]).run_molecules(
        task_id="t2_fxa", molecules=mols11, isomers_by_key={},
        output_bundle_dir=tmp_path / "ud_out", receptor_dir=rec, runtime_cfg=r_cfg,
    )
    assert ud_timeouts == [360.0]

    def _fake_ad4_run(cmd: list[str], **kw: Any) -> _OkProc:
        ad4_timeouts.append(float(kw["timeout"]))
        out_p = Path(cmd[cmd.index("--out") + 1])
        out_p.write_text("REMARK VINA RESULT:   -8.5      0.0      0.0\n", encoding="utf-8")
        return _OkProc()

    monkeypatch.setattr(docking_mod.subprocess, "run", _fake_ad4_run)
    build_tool_adapter("autodock4", cfg["tools"]["autodock4"]).run_molecules(
        task_id="t2_fxa", molecules=mols11[:1], isomers_by_key={},
        output_bundle_dir=tmp_path / "ad4_out", receptor_dir=rec,
        backend="cli", runtime_cfg=r_cfg,
    )
    assert ad4_timeouts == [360.0]

    # Verify Boltz-2 cleans batch/chunk temp dirs, resolves portable checkpoint paths,
    # and retries multi-item cuda_oom batches at batch_size=1.
    mol_a = _sample_mol("AAAAAAAAAAAAAA-UHFFFAOYSA-N")
    mol_b = _sample_mol("BBBBBBBBBBBBBB-UHFFFAOYSA-N")
    b_rec = tmp_path / "b_rec"
    b_rec.mkdir()
    (b_rec / "chain_sequences.json").write_text(json.dumps({"A": "AAA"}), encoding="utf-8")
    batch_sizes_seen: list[int] = []

    class _FailOom:
        returncode = 1
        stdout = ""
        stderr = "CUDA out of memory"

    def _fake_boltz_run(cmd: list[str], **_kw: Any) -> Any:
        in_dir = Path(cmd[cmd.index("predict") + 1])
        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
        stems = sorted(p.stem for p in in_dir.glob("*.yaml"))
        batch_sizes_seen.append(len(stems))
        if len(stems) > 1:
            return _FailOom()
        for stem in stems:
            _write_fake_boltz_stem_pred(
                out_dir / f"boltz_results_{in_dir.name}" / "predictions" / stem,
                stem, l2p=0.90,
            )
        return _OkProc()

    monkeypatch.setattr(boltz_mod.shutil, "which", lambda _name: "/bin/boltz")
    monkeypatch.setattr(boltz_mod.subprocess, "run", _fake_boltz_run)
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _cif, _smi, dst, _ik: (dst.write_text("M  END\n$$$$\n", encoding="utf-8") or True),
    )
    work_dir = tmp_path / "b_work"
    ckpt = work_dir / "boltz2_conf" / "checkpoint.json"
    adapter = build_tool_adapter("boltz2_conf", cfg["tools"]["boltz2_conf"])
    res = adapter.run_molecules(
        task_id="t1_mmp8", molecules=[mol_a, mol_b], isomers_by_key={},
        output_bundle_dir=tmp_path / "b_out", receptor_dir=b_rec,
        work_dir=work_dir, checkpoint_path=ckpt, batch_size=2, ions={"ZN": 2},
    )
    assert batch_sizes_seen == [2, 1, 1]
    assert all(row.status == "ok" for row in res.rows)
    scratch_dir = work_dir / "boltz2_conf"
    assert not list(scratch_dir.glob("batch_*")) and not list(scratch_dir.glob("chunk_*_out"))

    # Relocate checkpoint + predictions dir and rewrite stale absolute paths to test portability.
    reloc_dir = tmp_path / "reloc_work"
    import shutil
    shutil.copytree(scratch_dir / "predictions", reloc_dir / "predictions")
    reloc_ckpt = reloc_dir / "checkpoint.json"
    ckpt_data = json.loads(ckpt.read_text(encoding="utf-8"))
    for entry in ckpt_data["completed"].values():
        entry["prediction_dir"] = "/nonexistent/old/host/predictions/x"
        entry["pose_path"] = f"/nonexistent/old/host/{Path(entry['pose_path']).name}"
    reloc_ckpt.write_text(json.dumps(ckpt_data), encoding="utf-8")
    loaded = boltz_mod._load_completed_checkpoint(
        reloc_ckpt, tool_id="boltz2_conf", seed=42,
        input_fingerprint=res.diagnostics["input_fingerprint"],
    )
    assert set(loaded) == {f"{mol_a.inchikey_27}__00", f"{mol_b.inchikey_27}__00"}
    assert all(Path(e["pose_path"]).is_file() for e in loaded.values())


def test_prerun_sharding_resume_merge_t5_migration_and_gate1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import assayloop.tools.prerun as prerun_mod
    import assayloop.tools.adapters.boltz2 as boltz_mod
    from assayloop.config import load_data_paths

    cfg = load_pilot_tools()
    data_root = tmp_path / "data"
    keys = [f"PREKEY{i:08d}-UHFFFAOYSA-N" for i in range(12)]
    gt_rows = [
        {
            "inchikey_27": k, "inchikey_14": k[:14], "raw_id": f"RAW_{i}",
            "standardized_smiles": "CCO", "raw_target_text": "7.0", "target_numeric": "7.0",
            "target_modifier": "=", "is_exact": "true", "is_hit": "false",
            "official_series": "SER_HIDE", "date": "2004-06-15",
            "stereo_spec_status": "achiral_none", "needs_3d_stereo_enumeration": "false",
            "is_ambiguous_14_group": "false", "ambiguous_14_group_id": "",
            "ambiguous_14_reason": "", "agg_avg_d60": "0",
        }
        for i, k in enumerate(keys)
    ]
    _write_fake_gt(data_root / "private_gt", "t1_mmp8", gt_rows)
    _write_fake_gt(data_root / "private_gt", "t5_openadmet_hlm", gt_rows)
    dev_csv = data_root / "private_gt" / "t5_openadmet_hlm" / "dev_train_3759.csv"
    dev_csv.write_text("inchikey_27\nDEVONLY0000000-UHFFFAOYSA-N\n", encoding="utf-8")
    paths = load_data_paths(data_root=data_root)
    monkeypatch.setitem(prerun_mod.EXPECTED_FORMAL_COUNTS, "t1_mmp8", 12)
    monkeypatch.setitem(prerun_mod.EXPECTED_FORMAL_COUNTS, "t5_openadmet_hlm", 12)

    mols = [_sample_mol(k) for k in keys]
    iso_map = {k: {"n_isomers_kept": 2 if i % 2 == 0 else 1} for i, k in enumerate(keys)}
    lead_keys = [keys[0], keys[2], keys[5]]
    shards = prerun_mod.build_deterministic_shards(
        mols, iso_map, target_isomers_per_shard=4, lead_inchikeys=lead_keys
    )
    assert prerun_mod.count_lead_shards(shards, lead_keys) == 2
    assert {m.inchikey_27 for s in shards[:2] for m in s} == set(lead_keys)

    # Pre-populate shard 0 and verify run_prerun_shards skips it cleanly.
    shards_root = tmp_path / "shards"
    calls: list[list[str]] = []

    class _FakeAdapter:
        pose_format = "sdf"
        require_primary_score = True

        def run_molecules(self, *, task_id: str, molecules: Any, output_bundle_dir: Path, **_k):
            calls.append([m.inchikey_27 for m in molecules])
            poses = output_bundle_dir / "poses"
            poses.mkdir(parents=True, exist_ok=True)
            rows = []
            for idx, m in enumerate(molecules):
                (poses / f"{m.inchikey_27}.sdf").write_text(
                    f"{m.inchikey_27}\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8"
                )
                rows.append(_ok_row(m.inchikey_27, -8.0 - idx * 0.1, runtime=1.0))
            from assayloop.tools.adapters.base import AdapterRunResult
            return AdapterRunResult(
                task_id=task_id, tool_id="unidock_vina", tool_version="unidock_vina",
                rows=rows, pose_format="sdf", require_primary_score=True,
                diagnostics={"positive_energy_count": 0},
            )

    monkeypatch.setattr(prerun_mod, "build_tool_adapter", lambda *_a: _FakeAdapter())
    first_run = prerun_mod.run_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="unidock_vina",
        shards=shards, isomers_by_key=iso_map, shards_root=shards_root,
    )
    assert len(first_run["shards"]) == len(shards)
    calls.clear()
    second_run = prerun_mod.run_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="unidock_vina",
        shards=shards, isomers_by_key=iso_map, shards_root=shards_root,
    )
    assert calls == [] and all(item["skipped"] for item in second_run["shards"])
    merged = prerun_mod.merge_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="unidock_vina",
        expected_molecules=mols, shards_root=shards_root, n_shards=len(shards),
    )
    assert merged["row_count"] == 12 and merged["audit"]["passed"] is True

    # Test T5 migration + formal audit.
    for tool_id, spec in cfg["tools"].items():
        if "t5_openadmet_hlm" not in spec["tasks"]:
            continue
        req = bool(spec["is_ranking_tool"])
        rows = [
            ToolScoreRow(
                inchikey_27=k, status="ok", primary_score=(float(i) if req else None),
                mean_score=(float(i) if req else None), n_isomers_enumerated=1,
                n_isomers_succeeded=1, is_truncated=False, runtime_sec=0.1, error_code="",
            )
            for i, k in enumerate(keys)
        ]
        write_tool_output_bundle(
            paths.tool_outputs_smoke / "t5_openadmet_hlm" / tool_id,
            task_id="t5_openadmet_hlm", tool_id=tool_id, rows=rows,
            pose_format="none", require_primary_score=req, tool_version=tool_id,
        )
    mig = prerun_mod.migrate_t5_smoke_to_formal(paths=paths, tools_cfg=cfg)
    assert len(mig["migrated_tools"]) == 6
    assert all(res["passed"] for res in mig["migrated_tools"].values())

    # Test Gate 1 decision (prune vs retain).
    ref_dir = tmp_path / "g1_ref"
    hi_dir = tmp_path / "g1_hi"
    lo_dir = tmp_path / "g1_lo"
    _write_fake_pose_bundle(
        ref_dir, "t2_fxa", "unidock_vina",
        [_ok_row(k, -float(i), runtime=1.0) for i, k in enumerate(keys)], "none",
    )
    _write_fake_pose_bundle(
        hi_dir, "t2_fxa", "autodock4",
        [_ok_row(k, -float(i), runtime=1.0) for i, k in enumerate(keys)], "none",
    )
    _write_fake_pose_bundle(
        lo_dir, "t2_fxa", "autodock4",
        [_ok_row(k, -float((i * 5) % 12), runtime=1.0) for i, k in enumerate(keys)], "none",
    )
    assert prerun_mod.evaluate_sub100_gate1_decision(
        reference_bundle_dir=ref_dir, candidate_bundle_dirs=[hi_dir],
        ref_direction="lower", cand_direction="lower", sub100_inchikeys=keys,
        bootstrap_reps=200, seed=42,
    )["decision"] == "prune_redundant"
    assert prerun_mod.evaluate_sub100_gate1_decision(
        reference_bundle_dir=ref_dir, candidate_bundle_dirs=[lo_dir],
        ref_direction="lower", cand_direction="lower", sub100_inchikeys=keys,
        bootstrap_reps=200, seed=42,
    )["decision"] == "retain_independent"

    # Test T1 boltz2_conf shared-trunk export.
    rec_t1 = paths.receptors / "t1_mmp8"
    rec_t1.mkdir(parents=True)
    (rec_t1 / "chain_sequences.json").write_text(json.dumps({"A": "AAA"}), encoding="utf-8")
    aff_root = tmp_path / "aff_preds"
    for k in keys:
        _write_fake_boltz_stem_pred(aff_root / "predictions" / f"{k}__00", f"{k}__00", l2p=0.91)
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _cif, _smi, dst, ik: (
            dst.write_text(f"{ik}\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8") or True
        ),
    )
    exported = prerun_mod.export_t1_boltz2_conf(
        paths=paths, tools_cfg=cfg, aff_predictions_root=aff_root, isomers_by_key={}
    )
    assert exported["audit"]["passed"] is True
    assert exported["diagnostics"]["incremental_gpu_runtime_sec"] == 0.0


def _make_fake_aff_adapter(calls: list[list[str]]) -> Any:
    from assayloop.tools.adapters.base import AdapterRunResult

    class _FakeAffAdapter:
        pose_format = "boltz2_cif_and_sdf"
        require_primary_score = True

        def run_molecules(
            self, *, task_id: str, molecules: Any, output_bundle_dir: Path,
            work_dir: Path, **_k: Any,
        ) -> AdapterRunResult:
            calls.append([m.inchikey_27 for m in molecules])
            poses = output_bundle_dir / "poses"
            poses.mkdir(parents=True, exist_ok=True)
            rows = []
            for idx, m in enumerate(molecules):
                stem = f"{m.inchikey_27}__00"
                _write_fake_boltz_stem_pred(
                    work_dir / "boltz2_aff" / "predictions" / stem, stem, l2p=0.80 + 0.01 * idx
                )
                (poses / f"{m.inchikey_27}.cif").write_text(
                    f"data_{m.inchikey_27}\n_atom_site.group_PDB ATOM\n", encoding="utf-8"
                )
                (poses / f"{m.inchikey_27}_ligand.sdf").write_text(
                    f"{m.inchikey_27}\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8"
                )
                rows.append(_ok_row(m.inchikey_27, 7.5 + 0.1 * idx, runtime=1.0))
            return AdapterRunResult(
                task_id=task_id, tool_id="boltz2_aff", tool_version="boltz2",
                rows=rows, pose_format="boltz2_cif_and_sdf", require_primary_score=True,
            )

    return _FakeAffAdapter()


def _setup_paired_boltz2_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keys: list[str],
) -> tuple[Any, dict[str, Any], list[list[str]]]:
    import assayloop.tools.adapters.boltz2 as boltz_mod
    import assayloop.tools.prerun as prerun_mod
    from assayloop.config import load_data_paths

    data_root = tmp_path / "data"
    gt_rows = [
        {
            "inchikey_27": k, "inchikey_14": k[:14], "raw_id": f"RAW_{i}",
            "standardized_smiles": "CCO", "raw_target_text": "7.0", "target_numeric": "7.0",
            "target_modifier": "=", "is_exact": "true", "is_hit": "false",
            "official_series": "SER_HIDE", "date": "2004-06-15",
            "stereo_spec_status": "achiral_none", "needs_3d_stereo_enumeration": "false",
            "is_ambiguous_14_group": "false", "ambiguous_14_group_id": "",
            "ambiguous_14_reason": "", "agg_avg_d60": "0",
        }
        for i, k in enumerate(keys)
    ]
    _write_fake_gt(data_root / "private_gt", "t1_mmp8", gt_rows)
    paths = load_data_paths(data_root=data_root)
    (paths.receptors / "t1_mmp8").mkdir(parents=True)
    (paths.receptors / "t1_mmp8" / "chain_sequences.json").write_text(
        json.dumps({"A": "AAA"}), encoding="utf-8"
    )
    monkeypatch.setitem(prerun_mod.EXPECTED_FORMAL_COUNTS, "t1_mmp8", len(keys))
    monkeypatch.setattr(
        boltz_mod, "extract_bond_order_restored_ligand_sdf",
        lambda _c, _s, dst, ik: (
            dst.write_text(f"{ik}\n  RDKit\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8") or True
        ),
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(prerun_mod, "build_tool_adapter", lambda *_a: _make_fake_aff_adapter(calls))
    return paths, load_pilot_tools(), calls


def test_prerun_paired_boltz2_conf_shard_export_resume_and_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    import shutil
    import assayloop.tools.prerun as prerun_mod

    sig_params = inspect.signature(prerun_mod.run_prerun_shards).parameters
    assert "keep_boltz_predictions" not in sig_params
    cli = _load_script_module("run_stage2_prerun.py")
    parser = cli.build_parser()
    assert not any("--keep-boltz-predictions" in a.option_strings for a in parser._actions)
    parsed = parser.parse_args(["--run-tool", "--export-paired-conf-shards"])
    assert parsed.export_paired_conf_shards is True

    keys = [f"PAIRKY{i:08d}-UHFFFAOYSA-N" for i in range(4)]
    paths, cfg, calls = _setup_paired_boltz2_env(tmp_path, monkeypatch, keys)
    mols = [_sample_mol(k) for k in keys]
    shards = prerun_mod.build_deterministic_shards(mols, {}, target_isomers_per_shard=2)
    shards_root, work_root = tmp_path / "shards", tmp_path / "work"
    res1 = prerun_mod.run_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="boltz2_aff",
        shards=shards, isomers_by_key={}, shards_root=shards_root, work_root=work_root,
        export_paired_conf_shards=True,
    )
    assert all(item["paired_conf_exported"] for item in res1["shards"])
    assert not (work_root / "shard_0000").exists() and not (work_root / "shard_0001").exists()
    calls.clear()
    res2 = prerun_mod.run_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="boltz2_aff",
        shards=shards, isomers_by_key={}, shards_root=shards_root, work_root=work_root,
        export_paired_conf_shards=True,
    )
    assert calls == [] and all(item["skipped"] for item in res2["shards"])
    shutil.rmtree(shards_root / "t1_mmp8" / "boltz2_conf" / "shard_0000")
    res3 = prerun_mod.run_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="boltz2_aff",
        shards=shards, isomers_by_key={}, shards_root=shards_root, work_root=work_root,
        export_paired_conf_shards=True,
    )
    assert len(calls) == 1 and not res3["shards"][0]["skipped"] and res3["shards"][1]["skipped"]
    merged_aff = prerun_mod.merge_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="boltz2_aff",
        expected_molecules=mols, shards_root=shards_root, n_shards=2,
    )
    merged_conf = prerun_mod.merge_prerun_shards(
        paths=paths, tools_cfg=cfg, task_id="t1_mmp8", tool_id="boltz2_conf",
        expected_molecules=mols, shards_root=shards_root, n_shards=2,
    )
    assert merged_aff["audit"]["passed"] and merged_conf["audit"]["passed"]
    aff_b = read_tool_output_bundle(paths.tool_outputs / "t1_mmp8" / "boltz2_aff")
    conf_b = read_tool_output_bundle(paths.tool_outputs / "t1_mmp8" / "boltz2_conf")
    assert all(a.primary_score != c.primary_score for a, c in zip(aff_b.rows, conf_b.rows))
