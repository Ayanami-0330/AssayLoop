"""Unit and integration tests for Stage 1 Part 1 chemistry, audit, diagnostics, and CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from assayloop import get_repo_root
import assayloop.data.diagnostics as diagnostics_mod
from assayloop.data import (
    AssayMeasurement,
    Entity27Summary,
    StandardizedMol,
    StandardizedRecord,
    StereoProfile,
    audit_cross_split_overlap,
    audit_split_records,
    audit_t5_censoring_and_thresholds,
    audit_t5_regime_shift,
    audit_target_pileup,
    classify_14_group_entities,
    classify_stereoisomer_pair,
    compute_censored_pool_quantiles,
    extract_t5_full_test_rows,
    parse_assay_measurement,
    parse_inchikey_blocks,
    parse_standard_inchi_layers,
    resolve_t5_sensitivity_thresholds,
    standardize_smiles_chembl,
    summarize_racemate_triplets,
)
from assayloop.data.chemistry import RecordOutcome


def _stereo(st: int = 0, ut: int = 0, sdb: int = 0, udb: int = 0) -> StereoProfile:
    return StereoProfile(st + ut + sdb + udb, st, ut, sdb, udb, 0, 0)


def _ent(
    ik27: str,
    inchi: str,
    val: str,
    rid: str,
    stereo: StereoProfile,
    frags: int = 1,
    idx: int = 0,
) -> Entity27Summary:
    ik14, b2, b3 = parse_inchikey_blocks(ik27)
    return Entity27Summary(
        ik27,
        ik14,
        b2,
        b3,
        f"SMI_{rid}",
        inchi,
        stereo,
        frags,
        frags > 1,
        True,
        False,
        0,
        1,
        (idx,),
        (rid,),
        (parse_assay_measurement(val),),
        ("S1",),
        ("2025-01-01",),
    )


def _rec(
    idx: int,
    rid: str,
    val: str,
    outcome: RecordOutcome = "valid_organic",
    ik27: str | None = None,
    inchi: str = "InChI=1S/C4H9NO/t2-/m0/s1",
    stereo: StereoProfile | None = None,
    series: str | None = "S1",
) -> StandardizedRecord:
    ik14 = b2 = b3 = None
    if ik27 is not None:
        ik14, b2, b3 = parse_inchikey_blocks(ik27)
    is_valid = outcome in {"valid_organic", "valid_inorganic"}
    mol = StandardizedMol(
        record_outcome=outcome,
        standardized_smiles=f"SMI_{rid}" if is_valid else None,
        inchikey_27=ik27,
        inchikey_14=ik14,
        inchikey_block2=b2,
        inchikey_block3=b3,
        standard_inchi=inchi if is_valid else None,
        stereo_profile=stereo or (_stereo() if is_valid else None),
        excluded_by_chembl=outcome == "chembl_excluded",
        num_parent_fragments=1 if is_valid else 0,
        is_organic=outcome == "valid_organic",
    )
    return StandardizedRecord(idx, rid, "C", parse_assay_measurement(val), mol, series_id=series)


@pytest.mark.parametrize(
    ("raw", "thr", "op", "expected"),
    [
        ("4.5", 4.5, "<=", "hit"),
        ("5.0", 4.5, "<=", "non_hit"),
        ("< 4.5", 4.5, "<=", "hit"),
        ("< 4.5", 5.0, "<=", "hit"),
        ("< 4.5", 3.0, "<=", "undecidable"),
        ("> 252.5", 25.0, "<=", "non_hit"),
        ("> 252.5", 252.5, "<=", "non_hit"),
        ("> 252.5", 300.0, "<=", "undecidable"),
        ("< 4.5", 4.5, ">=", "non_hit"),
        ("> 10.0", 10.0, ">=", "hit"),
    ],
)
def test_assay_measurement_hit_decidability(
    raw: str, thr: float, op: Any, expected: str
) -> None:
    meas = parse_assay_measurement(raw)
    assert meas.evaluate_hit(thr, op) == expected
    assert isinstance(meas, AssayMeasurement)


def test_inchikey_and_standard_inchi_parsers() -> None:
    assert parse_inchikey_blocks("QNAYBMKLOCPYGJ-REOHCLBHSA-N") == (
        "QNAYBMKLOCPYGJ",
        "REOHCLBHSA",
        "N",
    )
    for bad in (
        "SHORT-REOHCLBHSA-N",
        "QNAYBMKLOCPYGJ-REOHCLBHSA",
        "qnaybmkLocpygj-REOHCLBHSA-N",
    ):
        with pytest.raises(ValueError):
            parse_inchikey_blocks(bad)
    lay = parse_standard_inchi_layers(
        "InChI=1S/C3H7NO2/c1-2(4)3(5)6/p+1/b1-2+/t2-/m0/s1/i1D"
    )
    parsed_tuple = (
        lay.formula,
        lay.proton,
        lay.double_bond,
        lay.tetrahedral,
        lay.stereo_inversion,
        lay.stereo_type,
        lay.isotope,
    )
    assert parsed_tuple == ("C3H7NO2", "+1", "1-2+", "2-", "0", "1", "1D")
    with pytest.raises(ValueError):
        parse_standard_inchi_layers("InChI=1/CH4/h1H4")


def test_two_layer_conservation_mixed_groups() -> None:
    recs = [
        _rec(0, "INV", "5.0", outcome="invalid_smiles"),
        _rec(1, "EXCL", "6.0", outcome="chembl_excluded"),
        _rec(2, "M1_R1", "8.0", ik27="AAAAAAAAAAAAAA-BBBBBBBBBB-N", stereo=_stereo(st=1)),
        _rec(3, "M1_R2", "9.0", ik27="AAAAAAAAAAAAAA-BBBBBBBBBB-N", stereo=_stereo(st=1)),
        _rec(
            4,
            "M1_U",
            "7.0",
            ik27="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
            inchi="InChI=1S/C4H9NO",
            stereo=_stereo(ut=1),
        ),
        _rec(5, "M2_R1", "8.6", ik27="BBBBBBBBBBBBBB-RRRRRRRRRR-N", stereo=_stereo(st=1)),
        _rec(6, "M2_R2", "8.8", ik27="BBBBBBBBBBBBBB-RRRRRRRRRR-N", stereo=_stereo(st=1)),
        _rec(
            7,
            "M2_S",
            "5.2",
            ik27="BBBBBBBBBBBBBB-SSSSSSSSSS-N",
            inchi="InChI=1S/C4H9NO/t2-/m1/s1",
            stereo=_stereo(st=1),
        ),
        _rec(
            8,
            "SOLO",
            "4.5",
            ik27="CCCCCCCCCCCCCC-UHFFFAOYSA-N",
            inchi="InChI=1S/C2H6O",
            stereo=_stereo(),
        ),
    ]
    rep, entities = audit_split_records(
        recs, split_name="mix", hit_threshold=8.5, threshold_operator=">="
    )
    l1 = rep["layer1_records"]
    l2 = rep["layer2_entities"]
    sq = rep["structural_quality"]
    assert l1["conserved"] and l2["conserved"]
    l1_tuple = (
        l1["total_records"],
        l1["invalid_smiles"],
        l1["chembl_excluded"],
        l1["singleton_27"],
        l1["exact_duplicate_27"],
    )
    assert l1_tuple == (9, 1, 1, 3, 4)
    assert l1["threshold_discordant_27_group_count"] == 1
    l2_tuple = (
        len(entities),
        l2["singleton_14_entities"],
        l2["distinct_stereoisomer_14_entities"],
        l2["ambiguous_collision_14_entities"],
        l2["clean_unique_entities"],
    )
    assert l2_tuple == (5, 1, 2, 2, 3)
    assert sq["entities_needing_3d_stereo_enumeration"] == 1
    assert rep["ambiguous_collision_14_groups"][0]["reason"] == "chiral_vs_unspecified_stereo"
    amb_counts = sorted(
        e["row_count"] for e in rep["ambiguous_collision_14_groups"][0]["entities"]
    )
    assert amb_counts == [1, 2]
    pair_type = rep["distinct_stereoisomer_14_groups"][0]["pair_details"][0]["pair_type"]
    assert pair_type == "enantiomer_pair"


@pytest.mark.parametrize(
    ("ent_a", "ent_b", "expected_class", "expected_reason"),
    [
        (
            _ent(
                "DDDDDDDDDDDDDD-AAAAAAAAAA-N",
                "InChI=1S/C4H9NO/t2-/m0/s1",
                "6",
                "A",
                _stereo(st=1),
            ),
            _ent(
                "DDDDDDDDDDDDDD-BBBBBBBBBB-O",
                "InChI=1S/C4H9NO/p+1/t2-/m1/s1",
                "7",
                "B",
                _stereo(st=1),
            ),
            "ambiguous_collision_14",
            "protonation_mismatch",
        ),
        (
            _ent(
                "DDDDDDDDDDDDDD-AAAAAAAAAA-N",
                "InChI=1S/C4H9NO.ClH/t2-/m0/s1",
                "6",
                "A",
                _stereo(st=1),
                frags=2,
            ),
            _ent(
                "DDDDDDDDDDDDDD-BBBBBBBBBB-N",
                "InChI=1S/C4H9NO/t2-/m1/s1",
                "6",
                "B",
                _stereo(st=1),
                frags=1,
            ),
            "ambiguous_collision_14",
            "multicomponent_14_collision",
        ),
        (
            _ent(
                "DDDDDDDDDDDDDD-AAAAAAAAAA-N",
                "InChI=1S/C4H9NO/t2-/m0/s1",
                "6",
                "A",
                _stereo(st=1),
            ),
            _ent(
                "DDDDDDDDDDDDDD-BBBBBBBBBB-N",
                "InChI=1S/C4H9NO/t2-/m0/s1/i1D",
                "6",
                "B",
                _stereo(st=1),
            ),
            "ambiguous_collision_14",
            "isotope_difference_14",
        ),
        (
            _ent(
                "DDDDDDDDDDDDDD-AAAAAAAAAA-N",
                "InChI=1S/C5H10O2/t2-,3-/m0/s1",
                "7",
                "A",
                _stereo(st=2),
            ),
            _ent(
                "DDDDDDDDDDDDDD-BBBBBBBBBB-N",
                "InChI=1S/C5H10O2/t2-/m0/s1",
                "7.5",
                "B",
                _stereo(st=1, ut=1),
            ),
            "ambiguous_collision_14",
            "partial_vs_specified_stereo",
        ),
        (
            _ent(
                "DDDDDDDDDDDDDD-AAAAAAAAAA-N",
                "InChI=1S/C4H9NO/t2-/m0/s1",
                "6",
                "A",
                _stereo(st=1),
            ),
            _ent(
                "DDDDDDDDDDDDDD-BBBBBBBBBB-N",
                "InChI=1S/C4H9NO/t2-/m1/s1",
                "8",
                "B",
                _stereo(st=1),
            ),
            "distinct_stereoisomer_14",
            "explicit_stereoisomers",
        ),
        (
            _ent(
                "DDDDDDDDDDDDDD-AAAAAAAAAA-N",
                "InChI=1S/C4H6O6/t2-,3-/m0/s1",
                "6",
                "A",
                _stereo(st=2),
            ),
            _ent(
                "DDDDDDDDDDDDDD-BBBBBBBBBB-N",
                "InChI=1S/C4H6O6/t2-,3+",
                "8",
                "B",
                _stereo(st=2),
            ),
            "distinct_stereoisomer_14",
            "explicit_stereoisomers",
        ),
    ],
)
def test_classify_14_group_precedence(
    ent_a: Entity27Summary,
    ent_b: Entity27Summary,
    expected_class: str,
    expected_reason: str,
) -> None:
    res = classify_14_group_entities([ent_a, ent_b])
    assert res["group_class"] == expected_class
    assert res["reason"] == expected_reason
    geom_pair = classify_stereoisomer_pair(
        parse_standard_inchi_layers("InChI=1S/C4H8/b2-1+"),
        parse_standard_inchi_layers("InChI=1S/C4H8/b2-1-"),
    )
    assert geom_pair == "diastereomer_or_geometric_pair"


def test_cross_split_overlap_reuses_14_classifier() -> None:
    tr = [
        _ent(
            "EXACTKEYAAAAAA-BBBBBBBBBB-N",
            "InChI=1S/C3H7NO2/t2-/m0/s1",
            "12.0",
            "TR_EX",
            _stereo(st=1),
        ),
        _ent(
            "SHAREDCHIRALAA-RRRRRRRRRR-N",
            "InChI=1S/C4H9NO2/t2-/m0/s1",
            "10.0",
            "TR_R",
            _stereo(st=1),
        ),
    ]
    te = [
        _ent(
            "EXACTKEYAAAAAA-BBBBBBBBBB-N",
            "InChI=1S/C3H7NO2/t2-/m0/s1",
            "< 4.5",
            "TE_EX",
            _stereo(st=1),
        ),
        _ent(
            "SHAREDCHIRALAA-SSSSSSSSSS-N",
            "InChI=1S/C4H9NO2/t2-/m1/s1",
            "40.0",
            "TE_S",
            _stereo(st=1),
        ),
        _ent(
            "SHAREDCHIRALAA-UHFFFAOYSA-N",
            "InChI=1S/C4H9NO2",
            "25.0",
            "TE_U",
            _stereo(ut=1),
        ),
    ]
    ov = audit_cross_split_overlap(tr, te)
    counts = (
        ov["shared_14_skeleton_count"],
        ov["exact_27_overlap_count"],
        ov["ambiguous_14_overlap_pair_count"],
        ov["distinct_stereoisomer_14_overlap_pair_count"],
    )
    assert counts == (2, 1, 1, 1)
    assert ov["exact_27_overlaps"][0]["abs_target_diff"] is None
    assert ov["distinct_stereoisomer_14_overlaps"][0]["pair_type"] == "enantiomer_pair"
    assert ov["ambiguous_14_overlaps"][0]["reason"] == "chiral_vs_unspecified_stereo"


def test_t5_censoring_regime_shift_and_full_pool_thresholds() -> None:
    tr_rows = [
        {"Molecule Name": "E-0001001", "HLM CLint": "20.0"},
        {"Molecule Name": "E-0001002", "HLM CLint": "0.0"},
        {"Molecule Name": "E-0001003", "HLM CLint": ""},
    ]
    te_rows = [
        {"Molecule Name": "E-0021000", "HLM CLint": "4.8"},
        {"Molecule Name": "E-0021001", "HLM CLint": "0.0"},
        {"Molecule Name": "E-0022000", "HLM CLint": "30.0"},
        {"Molecule Name": "E-0022001", "HLM CLint": ""},
        {"Molecule Name": "E-0022002", "HLM CLint": ""},
    ]
    rw_rows = [
        {"Molecule Name": "E-0001001", "HLM CLint": "20"},
        {"Molecule Name": "E-0001002", "HLM CLint": "0"},
        {"Molecule Name": "E-0001003", "HLM CLint": "< 8.6"},
        {"Molecule Name": "E-0021000", "HLM CLint": "4.8"},
        {"Molecule Name": "E-0021001", "HLM CLint": "0"},
        {"Molecule Name": "E-0022000", "HLM CLint": "30"},
        {"Molecule Name": "E-0022001", "HLM CLint": "< 4.5"},
        {"Molecule Name": "E-0022002", "HLM CLint": "> 252.5"},
    ]
    tr_recs = [
        _rec(0, "E-0001001", "20.0", ik27="AAAAAAAAAAAAAA-UHFFFAOYSA-N"),
        _rec(1, "E-0001002", "0.0", ik27="BBBBBBBBBBBBBB-UHFFFAOYSA-N"),
    ]
    te_full = [
        _rec(0, "E-0021000", "4.8", ik27="CCCCCCCCCCCCCC-UHFFFAOYSA-N"),
        _rec(1, "E-0021001", "0.0", ik27="DDDDDDDDDDDDDD-UHFFFAOYSA-N"),
        _rec(2, "E-0022000", "30.0", ik27="EEEEEEEEEEEEEE-UHFFFAOYSA-N"),
        _rec(3, "E-0022001", "< 4.5", ik27="FFFFFFFFFFFFFF-UHFFFAOYSA-N"),
        _rec(4, "E-0022002", "> 252.5", ik27="GGGGGGGGGGGGGG-UHFFFAOYSA-N"),
    ]
    te_782 = [r for r in te_full if r.measurement.is_exact]

    res = audit_t5_censoring_and_thresholds(
        tr_rows,
        te_rows,
        rw_rows,
        train_records=tr_recs,
        test_full_records=te_full,
        test_ml_ready_records=te_782,
        candidate_thresholds=(4.5, 5.0),
    )
    assert res["censoring_matrix"]["test_csv|missing"] == {"< 4.5": 1, "> 252.5": 1}
    assert res["test_zero_records"][0]["raw_value_category"] == "zero_numeric"
    thr_45 = res["distributions"]["test_full_1010"]["candidate_thresholds"][0]
    assert (
        thr_45["hit_count"],
        thr_45["non_hit_count"],
        thr_45["undecidable_count"],
        thr_45["total_count"],
    ) == (2, 3, 0, 5)

    reg = audit_t5_regime_shift(te_782, te_full, cutoff_id="E-0021088", thresholds=(4.5, 5.0))
    assert reg["test_ml_ready_782"]["thresholds"][1]["post_hits"] == 0
    assert reg["test_full_1010"]["thresholds"][0]["post_hits"] == 1

    with pytest.raises(ValueError, match="Duplicate identifier"):
        audit_t5_censoring_and_thresholds(
            tr_rows,
            te_rows,
            [*rw_rows, rw_rows[0]],
            train_records=tr_recs,
            test_full_records=te_full,
            test_ml_ready_records=te_782,
            candidate_thresholds=(4.5, 5.0),
        )


def test_censored_pool_quantiles_and_no_hardcoded_threshold_defaults() -> None:
    assert not hasattr(diagnostics_mod, "DEFAULT_T5_CANDIDATE_THRESHOLDS")
    assert not hasattr(diagnostics_mod, "DEFAULT_REGIME_THRESHOLDS")

    # 6 items: [< 4.5, 4.0 (below bound), 10.2, 15.6, 15.7, > 252.5].
    # q=0.50 -> pos=2.5 -> midpoint(10.2, 15.6) = 12.9; q=0.70 -> pos=3.5 -> 15.65.
    meas = [
        parse_assay_measurement(v)
        for v in ("< 4.5", "4.0", "10.2", "15.6", "15.7", "> 252.5")
    ]
    resolved = compute_censored_pool_quantiles(meas, (0.50, 0.70))
    assert resolved[0]["value"] == pytest.approx(12.9)
    assert resolved[1]["value"] == pytest.approx(15.65)

    # Undecidable: inside left-censored zone, below max_left_bound, straddling bound, or right.
    for bad_q in (0.10, 0.20, 0.30, 0.90):
        with pytest.raises(ValueError, match="censored|undecidable"):
            compute_censored_pool_quantiles(meas, (bad_q,))

    recs = [
        _rec(idx, f"E-002100{idx}", val, ik27=f"AAAAAAAAAAAA{idx:02d}-UHFFFAOYSA-N")
        for idx, val in enumerate(("< 4.5", "4.0", "10.2", "15.6", "15.7", "> 252.5"))
    ]
    combined, computed = resolve_t5_sensitivity_thresholds(
        recs,
        fixed_thresholds=(4.5, 18.9),
        quantile_levels=(0.70,),
    )
    assert combined == pytest.approx((4.5, 15.65, 18.9))
    assert computed == [{"quantile": 0.70, "value": pytest.approx(15.65)}]


def test_valid_inorganic_record_conservation() -> None:
    recs = [
        _rec(0, "ORG", "7.0", ik27="AAAAAAAAAAAAAA-UHFFFAOYSA-N", inchi="InChI=1S/C2H6O"),
        _rec(
            1,
            "INORG",
            "5.0",
            outcome="valid_inorganic",
            ik27="MHAJPDPJQMAIIY-UHFFFAOYSA-N",
            inchi="InChI=1S/H2O2/c1-2/h1-2H",
        ),
    ]
    rep, entities = audit_split_records(recs, split_name="inorg_mix")
    assert rep["layer1_records"]["conserved"] is True
    assert rep["layer2_entities"]["conserved"] is True
    assert len(entities) == 2
    assert rep["structural_quality"]["entity_inorganic_count"] == 1


def test_t5_loader_cross_file_consistency() -> None:
    base_test = [
        {"Molecule Name": "E-1", "SMILES": "CCO", "HLM CLint": "0.0"},
        {"Molecule Name": "E-2", "SMILES": "CCC", "HLM CLint": ""},
    ]
    base_raw = [
        {"Molecule Name": "E-1", "SMILES": "CCO", "HLM CLint": "0"},
        {"Molecule Name": "E-2", "SMILES": "CCC", "HLM CLint": "< 4.5"},
    ]
    rows = extract_t5_full_test_rows(
        base_test, base_raw, "Molecule Name", "SMILES", "HLM CLint", 1, expected_censored=1
    )
    assert len(rows) == 2

    with pytest.raises(ValueError, match="absent from t5_raw"):
        extract_t5_full_test_rows(
            base_test, base_raw[:1], "Molecule Name", "SMILES", "HLM CLint", 1
        )
    with pytest.raises(ValueError, match="SMILES mismatch"):
        bad_raw = [{**base_raw[0], "SMILES": "CCN"}, base_raw[1]]
        extract_t5_full_test_rows(
            base_test, bad_raw, "Molecule Name", "SMILES", "HLM CLint", 1
        )
    with pytest.raises(ValueError, match="Target mismatch"):
        bad_raw = [{**base_raw[0], "HLM CLint": "< 0"}, base_raw[1]]
        extract_t5_full_test_rows(
            base_test, bad_raw, "Molecule Name", "SMILES", "HLM CLint", 1
        )
    with pytest.raises(ValueError, match="Target mismatch"):
        bad_raw = [{**base_raw[0], "HLM CLint": "1.0"}, base_raw[1]]
        extract_t5_full_test_rows(
            base_test, bad_raw, "Molecule Name", "SMILES", "HLM CLint", 1
        )
    with pytest.raises(ValueError, match="Missing exact target"):
        bad_raw = [base_raw[0], {**base_raw[1], "HLM CLint": "12.5"}]
        extract_t5_full_test_rows(
            base_test, bad_raw, "Molecule Name", "SMILES", "HLM CLint", 1
        )


def test_racemate_triplets_and_floor_pileup() -> None:
    grp = classify_14_group_entities(
        [
            _ent(
                "TTTTTTTTTTTTTT-AAAAAAAAAA-N",
                "InChI=1S/C4H9NO/t2-/m0/s1",
                "8.6",
                "R",
                _stereo(st=1),
            ),
            _ent(
                "TTTTTTTTTTTTTT-BBBBBBBBBB-N",
                "InChI=1S/C4H9NO/t2-/m1/s1",
                "5.8",
                "S",
                _stereo(st=1),
            ),
            _ent(
                "TTTTTTTTTTTTTT-UHFFFAOYSA-N",
                "InChI=1S/C4H9NO",
                "8.1",
                "RAC",
                _stereo(ut=1),
            ),
        ]
    )
    trip = summarize_racemate_triplets([grp], margin=0.15)
    assert (
        trip["triplet_count"],
        trip["in_interval_count"],
        trip["strictly_between_count"],
    ) == (1, 1, 1)

    pile = audit_target_pileup(
        [
            _rec(0, "C0", "4.0", series="P"),
            _rec(1, "C1", "4.000000000000001", series="P"),
            _rec(2, "C2", "4.1549", series="A"),
        ]
    )
    assert (
        pile["near_target_count"],
        pile["exact_target_count"],
        pile["float_offset_count"],
    ) == (2, 1, 1)
    assert pile["by_series"][0]["series_id"] == "P"


def test_run_stage1_audit_cli_end_to_end(tmp_path: Path) -> None:
    script_path = get_repo_root() / "scripts" / "run_stage1_audit.py"
    spec = importlib.util.spec_from_file_location("run_stage1_audit", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    raw = tmp_path / "AssayLoop_Data" / "raw"
    for d in ("t1_mmp8", "t2_fxa", "t5_openadmet_hlm"):
        (raw / d).mkdir(parents=True)
    (raw / "t1_mmp8" / "data.csv").write_text(
        "DATE,CPD_ID,SERIES_ID,SMILES,pIC50\n"
        "2001-01-01,C0,S1,CCO,4.000000000000001\n",
        encoding="utf-8",
    )
    (raw / "t2_fxa" / "data.csv").write_text(
        "DATE,CPD_ID,SERIES_ID,SMILES,pKi\n2002-01-01,F0,A1,CCC,4.0\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_train.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\nE-0001001,CCO,15.0\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_test.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\n"
        "E-0021000,CCC,0.0\n"
        "E-0021001,CCCO,15.6\n"
        "E-0021002,CCCCO,15.7\n"
        "E-0022000,CCCC,\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_raw.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\n"
        "E-0001001,CCO,15\n"
        "E-0021000,CCC,0\n"
        "E-0021001,CCCO,15.6\n"
        "E-0021002,CCCCO,15.7\n"
        "E-0022000,CCCC,< 4.5\n",
        encoding="utf-8",
    )

    cfg = tmp_path / "tasks.yaml"
    cfg.write_text(
        "protocol: {rounds: 5, batch_size: 8, total_budget: 40}\n"
        "tasks:\n"
        "  t1_mmp8:\n"
        "    raw_files: {main: t1_mmp8/data.csv}\n"
        "    columns: {id: CPD_ID, smiles: SMILES, target: pIC50, date: DATE, "
        "official_series: SERIES_ID}\n"
        "    optimization: {hit_threshold: 8.5, threshold_operator: '>='}\n"
        "    expected_raw_rows: 1\n"
        "  t2_fxa:\n"
        "    raw_files: {main: t2_fxa/data.csv}\n"
        "    columns: {id: CPD_ID, smiles: SMILES, target: pKi, date: DATE, "
        "official_series: SERIES_ID}\n"
        "    optimization: {hit_threshold: 8.5, threshold_operator: '>='}\n"
        "    expected_raw_rows: 1\n"
        "  t5_openadmet_hlm:\n"
        "    raw_files:\n"
        "      train: t5_openadmet_hlm/expansion_data_train.csv\n"
        "      test: t5_openadmet_hlm/expansion_data_test.csv\n"
        "      raw_with_modifiers: t5_openadmet_hlm/expansion_data_raw.csv\n"
        "    columns: {id: 'Molecule Name', smiles: SMILES, target: 'HLM CLint'}\n"
        "    optimization:\n"
        "      hit_threshold: 4.5\n"
        "      threshold_operator: '<='\n"
        "      fixed_sensitivity_thresholds:\n"
        "        - {value: 4.5, label: late_test_assay_lloq}\n"
        "        - {value: 8.6, label: early_train_reporting_lloq}\n"
        "      quantile_sensitivity_levels:\n"
        "        - {quantile: 0.8333333333333334, label: full_pool_high_q}\n"
        "    expected_non_null_rows: {train: 1, test: 3}\n",
        encoding="utf-8",
    )

    keys = {
        "CCO": ("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "InChI=1S/C2H6O/c1-2-3"),
        "CCC": ("ATUOYWHBWRKTHZ-UHFFFAOYSA-N", "InChI=1S/C3H8/c1-3-2"),
        "CCCC": ("IJDNQMDRQITEOD-UHFFFAOYSA-N", "InChI=1S/C4H10/c1-3-4-2"),
        "CCCO": ("BDERNNLLQCIKSG-UHFFFAOYSA-N", "InChI=1S/C3H8O/c1-2-3-4"),
        "CCCCO": ("LRHPLDYGYMQRHN-UHFFFAOYSA-N", "InChI=1S/C4H10O/c1-2-3-4-5"),
    }

    def fake_std(smi: str | None) -> StandardizedMol:
        ik27, inchi = keys[str(smi)]
        ik14, b2, b3 = parse_inchikey_blocks(ik27)
        return StandardizedMol(
            "valid_organic",
            None,
            smi,
            ik27,
            ik14,
            b2,
            b3,
            inchi,
            _stereo(),
            False,
            1,
            1,
            False,
            True,
        )

    out = mod.run_stage1_audit(
        data_root=tmp_path / "AssayLoop_Data",
        verify_manifest=False,
        standardizer_fn=fake_std,
        tasks_config_path=cfg,
    )
    data = json.loads(out["json_path"].read_text(encoding="utf-8"))
    assert data["splits"]["t5_test_ml_ready"]["layer1_records"]["total_records"] == 3
    assert data["splits"]["t5_test_full"]["layer1_records"]["total_records"] == 4
    assert data["t5_cross_split_overlap"]["train_vs_test_full"]["exact_27_overlap_count"] == 0
    assert data["t5_sensitivity_thresholds"]["runtime_quantiles"][0]["value"] == pytest.approx(
        15.65
    )
    assert data["t5_sensitivity_thresholds"]["resolved_thresholds"] == pytest.approx(
        [4.5, 8.6, 15.65]
    )
    md = out["md_path"].read_text(encoding="utf-8")
    assert "## Executive Summary" in md and "E-0021088" in md and "flowchart LR" in md
    assert "15.65" in md
    assert "N = 4" in md and "1 `< 4.5`" in md and "3 Exact Hits" in md and "Full 4 Hits" in md
    assert "1010" not in md and "228" not in md and "Pyrimidine_bisamide" not in md
    assert "dev_train_3759" not in md and "430" not in md
    assert r"| Split \| Status |" in md
    assert r"| `test_csv\|missing` |" in md

    # Changing primary hit_threshold removes 4.5 and renders dynamically around 8.6.
    alt_cfg = tmp_path / "tasks_alt_thr.yaml"
    alt_text = cfg.read_text(encoding="utf-8")
    alt_text = alt_text.replace("hit_threshold: 4.5", "hit_threshold: 8.6")
    alt_text = alt_text.replace("        - {value: 4.5, label: late_test_assay_lloq}\n", "")
    alt_cfg.write_text(alt_text, encoding="utf-8")
    alt_out = mod.run_stage1_audit(
        data_root=tmp_path / "AssayLoop_Data",
        output_dir=tmp_path / "alt_audit_out",
        verify_manifest=False,
        standardizer_fn=fake_std,
        tasks_config_path=alt_cfg,
    )
    alt_md = alt_out["md_path"].read_text(encoding="utf-8")
    assert "<= 8.6" in alt_md
    assert "1/2 = 50.0% censored hits" in alt_md

    # Missing primary hit_threshold inside fixed_sensitivity_thresholds raises ValueError.
    missing_primary_cfg = tmp_path / "tasks_missing_primary.yaml"
    missing_primary_cfg.write_text(
        cfg.read_text(encoding="utf-8").replace("hit_threshold: 4.5", "hit_threshold: 9.9"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fixed_sensitivity_thresholds"):
        mod.run_stage1_audit(
            data_root=tmp_path / "AssayLoop_Data",
            verify_manifest=False,
            standardizer_fn=fake_std,
            tasks_config_path=missing_primary_cfg,
        )

    # Missing required sensitivity threshold config fails loudly instead of falling back.
    bad_cfg = tmp_path / "tasks_missing_thr.yaml"
    bad_cfg.write_text(
        cfg.read_text(encoding="utf-8").replace(
            "fixed_sensitivity_thresholds", "removed_key"
        ),
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="fixed_sensitivity_thresholds"):
        mod.run_stage1_audit(
            data_root=tmp_path / "AssayLoop_Data",
            verify_manifest=False,
            standardizer_fn=fake_std,
            tasks_config_path=bad_cfg,
        )


def test_chembl_standardizer_organic_rules_and_isotope_flag() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("chembl_structure_pipeline")
    ibu = standardize_smiles_chembl("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    ibu_na = standardize_smiles_chembl("CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+].O")
    ibu_ca = standardize_smiles_chembl(
        "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Ca+2]"
    )
    assert ibu_na.inchikey_27 == ibu.inchikey_27 and ibu_na.had_salt_or_solvent_stripped
    assert ibu_ca.inchikey_27 == ibu.inchikey_27
    # All-salt entry keeps both components per Bento et al. (2020).
    assert standardize_smiles_chembl("O=C([O-])c1ccccc1.[Na+].O").is_mixture is True
    assert (
        standardize_smiles_chembl("CCN.Cl").inchikey_27
        == standardize_smiles_chembl("CCN").inchikey_27
    )
    deut = standardize_smiles_chembl("[2H]C([2H])([2H])O")
    assert deut.inchikey_27 == standardize_smiles_chembl("CO").inchikey_27
    assert deut.had_isotope_stripped is True
    assert (
        standardize_smiles_chembl("[13CH3]O").inchikey_27
        == standardize_smiles_chembl("CO").inchikey_27
    )
    quat = standardize_smiles_chembl("C[N+](C)(C)C.[Cl-]")
    assert quat.formal_charge == 1 and quat.has_permanent_charge
    assert quat.had_salt_or_solvent_stripped
    nitro = standardize_smiles_chembl("c1ccccc1[N+](=O)[O-]")
    assert nitro.inchikey_27 == standardize_smiles_chembl("c1ccccc1N(=O)=O").inchikey_27
    assert nitro.formal_charge == 0 and nitro.has_permanent_charge is False
    dinitro = standardize_smiles_chembl("c1cc([N+](=O)[O-])ccc1[N+](=O)[O-]")
    assert dinitro.formal_charge == 0 and dinitro.has_permanent_charge is False
    azide = standardize_smiles_chembl("CCN=[N+]=[N-]")
    assert azide.formal_charge == 0 and azide.has_permanent_charge is False
    betaine = standardize_smiles_chembl("C[N+](C)(C)CC(=O)[O-]")
    assert betaine.formal_charge == 0 and betaine.has_permanent_charge is True
    # Isotopic platinum complex stays excluded with had_isotope_stripped=False.
    iso_pt = standardize_smiles_chembl("[195Pt](Cl)(Cl)(N)N")
    assert iso_pt.record_outcome == "chembl_excluded" and iso_pt.had_isotope_stripped is False


def test_chembl_standardizer_chirality_and_stereo_pairs() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("chembl_structure_pipeline")
    ala_l = standardize_smiles_chembl("C[C@H](N)C(=O)O")
    ala_d = standardize_smiles_chembl("C[C@@H](N)C(=O)O")
    ala_u = standardize_smiles_chembl("CC(N)C(=O)O")
    assert ala_l.inchikey_14 == ala_d.inchikey_14 == ala_u.inchikey_14
    assert ala_l.inchikey_27 != ala_d.inchikey_27
    assert ala_l.inchikey_27 is not None
    assert ala_l.standard_inchi is not None
    assert ala_l.stereo_profile is not None
    assert ala_d.inchikey_27 is not None
    assert ala_d.standard_inchi is not None
    assert ala_d.stereo_profile is not None
    assert ala_u.inchikey_27 is not None
    assert ala_u.standard_inchi is not None
    assert ala_u.stereo_profile is not None
    el = _ent(ala_l.inchikey_27, ala_l.standard_inchi, "8", "L", ala_l.stereo_profile)
    ed = _ent(ala_d.inchikey_27, ala_d.standard_inchi, "6", "D", ala_d.stereo_profile)
    eu = _ent(ala_u.inchikey_27, ala_u.standard_inchi, "7", "U", ala_u.stereo_profile)
    assert classify_14_group_entities([el, ed])["pair_details"][0]["pair_type"] == "enantiomer_pair"
    assert classify_14_group_entities([el, eu])["reason"] == "chiral_vs_unspecified_stereo"
    b_rr = standardize_smiles_chembl("C[C@H](O)[C@@H](O)C")
    b_ss = standardize_smiles_chembl("C[C@@H](O)[C@H](O)C")
    b_meso = standardize_smiles_chembl("C[C@H](O)[C@H](O)C")
    assert b_rr.standard_inchi is not None
    assert b_ss.standard_inchi is not None
    assert b_meso.standard_inchi is not None
    rr_ss = classify_stereoisomer_pair(
        parse_standard_inchi_layers(b_rr.standard_inchi),
        parse_standard_inchi_layers(b_ss.standard_inchi),
    )
    rr_meso = classify_stereoisomer_pair(
        parse_standard_inchi_layers(b_rr.standard_inchi),
        parse_standard_inchi_layers(b_meso.standard_inchi),
    )
    assert rr_ss == "enantiomer_pair"
    assert rr_meso == "diastereomer_or_geometric_pair"
    thal_r = standardize_smiles_chembl("O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1")
    thal_s = standardize_smiles_chembl("O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1")
    assert thal_r.inchikey_27 != thal_s.inchikey_27


def test_chembl_standardizer_invalid_excluded_and_mixture() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("chembl_structure_pipeline")
    assert standardize_smiles_chembl("C1CC(invalid").record_outcome == "invalid_smiles"
    assert standardize_smiles_chembl("   ").record_outcome == "invalid_smiles"
    assert standardize_smiles_chembl("N.N.[Cl-].[Cl-].[Pt+2]").record_outcome == "chembl_excluded"
    assert standardize_smiles_chembl("[Pt](Cl)(Cl)(N)N").record_outcome == "chembl_excluded"
    mix = standardize_smiles_chembl(
        "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC.Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1"
    )
    assert mix.record_outcome == "valid_organic"
    assert mix.is_mixture and mix.num_parent_fragments == 2
    inorg = standardize_smiles_chembl("OO")
    assert inorg.is_organic is False
    assert inorg.record_outcome == "valid_inorganic"
