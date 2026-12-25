"""Unit and integration tests for Stage 1 Part 1 curation and two-layer audit logic.

Pure-Python tests execute locally without heavy dependencies. Real RDKit and
``chembl_structure_pipeline`` tests run in full on Google Colab Pro pure CPU.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from assayloop import get_repo_root
from assayloop.data.curation import (
    Entity27Summary,
    StandardizedRecord,
    StereoProfile,
    audit_cross_split_overlap,
    audit_split_records,
    audit_t5_zeros_and_censoring,
    audit_target_pileup,
    classify_14_group_entities,
    classify_stereoisomer_pair,
    parse_inchikey_blocks,
    parse_standard_inchi_layers,
    standardize_smiles_chembl,
)


def _load_script_module(script_name: str) -> ModuleType:
    script_path = get_repo_root() / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(f"assayloop_script_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_stereo_profile(
    *,
    spec_tet: int = 0,
    unspec_tet: int = 0,
    spec_db: int = 0,
    unspec_db: int = 0,
) -> StereoProfile:
    total = spec_tet + unspec_tet + spec_db + unspec_db
    return StereoProfile(
        total_potential=total,
        specified_tetrahedral=spec_tet,
        unspecified_tetrahedral=unspec_tet,
        specified_double_bond=spec_db,
        unspecified_double_bond=unspec_db,
        specified_other=0,
        unspecified_other=0,
    )


def _make_entity(
    *,
    ik27: str,
    inchi: str,
    stereo: StereoProfile,
    target: float,
    record_id: str,
    num_frags: int = 1,
    row_index: int = 0,
) -> Entity27Summary:
    ik14, b2, b3 = parse_inchikey_blocks(ik27)
    return Entity27Summary(
        inchikey_27=ik27,
        inchikey_14=ik14,
        inchikey_block2=b2,
        inchikey_block3=b3,
        standardized_smiles=f"MOCK_{record_id}",
        standard_inchi=inchi,
        stereo_profile=stereo,
        num_parent_fragments=num_frags,
        is_mixture=num_frags > 1,
        is_organic=True,
        has_permanent_charge=False,
        num_radical_electrons=0,
        row_count=1,
        row_indices=(row_index,),
        record_ids=(record_id,),
        target_values=(target,),
        series_ids=("SeriesA",),
        dates=("2025-01-01",),
    )


def test_parse_inchikey_blocks_and_standard_inchi_layers() -> None:
    ik14, b2, b3 = parse_inchikey_blocks("QNAYBMKLOCPYGJ-REOHCLBHSA-N")
    assert (ik14, b2, b3) == ("QNAYBMKLOCPYGJ", "REOHCLBHSA", "N")

    with pytest.raises(ValueError, match="3 hyphen-separated"):
        parse_inchikey_blocks("QNAYBMKLOCPYGJ-REOHCLBHSA")
    with pytest.raises(ValueError, match="lengths"):
        parse_inchikey_blocks("SHORT-REOHCLBHSA-N")
    with pytest.raises(ValueError, match="uppercase alphanumeric"):
        parse_inchikey_blocks("qnaybmkLocpygj-REOHCLBHSA-N")

    layers = parse_standard_inchi_layers(
        "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/p+1/b1-2+/t2-/m0/s1/i1D"
    )
    assert layers.formula == "C3H7NO2"
    assert layers.connectivity == "1-2(4)3(5)6"
    assert layers.proton == "+1"
    assert layers.double_bond == "1-2+"
    assert layers.tetrahedral == "2-"
    assert layers.stereo_inversion == "0"
    assert layers.stereo_type == "1"
    assert layers.isotope == "1D"

    with pytest.raises(ValueError, match="InChI=1S/"):
        parse_standard_inchi_layers("InChI=1/CH4/h1H4")


def test_two_layer_conservation_on_mixed_groups() -> None:
    ik14_mix1 = "AAAAAAAAAAAAAA"
    ik14_mix2 = "BBBBBBBBBBBBBB"
    ik14_solo = "CCCCCCCCCCCCCC"

    records = [
        # invalid and ChEMBL-excluded rows
        StandardizedRecord(
            row_index=0,
            record_id="INV_1",
            raw_smiles="not_a_smiles",
            target_value=5.0,
            record_outcome="invalid_smiles",
            failure_reason="parse_failed",
        ),
        StandardizedRecord(
            row_index=1,
            record_id="PT_1",
            raw_smiles="N.N.[Cl-].[Cl-].[Pt+2]",
            target_value=6.0,
            record_outcome="chembl_excluded",
            excluded_by_chembl=True,
        ),
        # Mixed group 1: {(R), (R), (?)} -> 27-dup (discordant across 8.5) AND 14-ambiguous
        StandardizedRecord(
            row_index=2,
            record_id="M1_R1",
            raw_smiles="R",
            target_value=8.0,
            series_id="S1",
            date="2020-01-01",
            record_outcome="valid_organic",
            standardized_smiles="R",
            inchikey_27=f"{ik14_mix1}-BBBBBBBBBB-N",
            inchikey_14=ik14_mix1,
            inchikey_block2="BBBBBBBBBB",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C4H9NO/c1-2-3-4/t2-/m0/s1",
            stereo_profile=_make_stereo_profile(spec_tet=1),
            is_organic=True,
            num_parent_fragments=1,
        ),
        StandardizedRecord(
            row_index=3,
            record_id="M1_R2",
            raw_smiles="R",
            target_value=9.0,
            series_id="S1",
            date="2020-02-01",
            record_outcome="valid_organic",
            standardized_smiles="R",
            inchikey_27=f"{ik14_mix1}-BBBBBBBBBB-N",
            inchikey_14=ik14_mix1,
            inchikey_block2="BBBBBBBBBB",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C4H9NO/c1-2-3-4/t2-/m0/s1",
            stereo_profile=_make_stereo_profile(spec_tet=1),
            is_organic=True,
            num_parent_fragments=1,
        ),
        StandardizedRecord(
            row_index=4,
            record_id="M1_U",
            raw_smiles="U",
            target_value=7.0,
            series_id="S1",
            date="2020-03-01",
            record_outcome="valid_organic",
            standardized_smiles="U",
            inchikey_27=f"{ik14_mix1}-UHFFFAOYSA-N",
            inchikey_14=ik14_mix1,
            inchikey_block2="UHFFFAOYSA",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C4H9NO/c1-2-3-4",
            stereo_profile=_make_stereo_profile(unspec_tet=1),
            is_organic=True,
            num_parent_fragments=1,
        ),
        # Mixed group 2: {(R), (R), (S)} -> 27-dup AND distinct enantiomer pair in Layer 2
        StandardizedRecord(
            row_index=5,
            record_id="M2_R1",
            raw_smiles="R2",
            target_value=8.6,
            series_id="S2",
            date="2021-01-01",
            record_outcome="valid_organic",
            standardized_smiles="R2",
            inchikey_27=f"{ik14_mix2}-RRRRRRRRRR-N",
            inchikey_14=ik14_mix2,
            inchikey_block2="RRRRRRRRRR",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C5H9NO/c1-2-3-4-5/t2-/m0/s1",
            stereo_profile=_make_stereo_profile(spec_tet=1),
            is_organic=True,
            num_parent_fragments=1,
        ),
        StandardizedRecord(
            row_index=6,
            record_id="M2_R2",
            raw_smiles="R2",
            target_value=8.8,
            series_id="S2",
            date="2021-01-02",
            record_outcome="valid_organic",
            standardized_smiles="R2",
            inchikey_27=f"{ik14_mix2}-RRRRRRRRRR-N",
            inchikey_14=ik14_mix2,
            inchikey_block2="RRRRRRRRRR",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C5H9NO/c1-2-3-4-5/t2-/m0/s1",
            stereo_profile=_make_stereo_profile(spec_tet=1),
            is_organic=True,
            num_parent_fragments=1,
        ),
        StandardizedRecord(
            row_index=7,
            record_id="M2_S",
            raw_smiles="S2",
            target_value=5.2,
            series_id="S2",
            date="2021-01-03",
            record_outcome="valid_organic",
            standardized_smiles="S2",
            inchikey_27=f"{ik14_mix2}-SSSSSSSSSS-N",
            inchikey_14=ik14_mix2,
            inchikey_block2="SSSSSSSSSS",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C5H9NO/c1-2-3-4-5/t2-/m1/s1",
            stereo_profile=_make_stereo_profile(spec_tet=1),
            is_organic=True,
            num_parent_fragments=1,
        ),
        # Singleton valid organic entity
        StandardizedRecord(
            row_index=8,
            record_id="SOLO_1",
            raw_smiles="CCO",
            target_value=4.5,
            series_id="S3",
            date="2022-01-01",
            record_outcome="valid_organic",
            standardized_smiles="CCO",
            inchikey_27=f"{ik14_solo}-UHFFFAOYSA-N",
            inchikey_14=ik14_solo,
            inchikey_block2="UHFFFAOYSA",
            inchikey_block3="N",
            standard_inchi="InChI=1S/C2H6O/c1-2-3",
            stereo_profile=_make_stereo_profile(),
            is_organic=True,
            num_parent_fragments=1,
        ),
    ]

    report, entities = audit_split_records(
        records,
        split_name="synthetic_mixed",
        hit_threshold=8.5,
        threshold_operator=">=",
    )
    l1 = report["layer1_records"]
    l2 = report["layer2_entities"]

    # Layer 1 conservation: 1 invalid + 1 excluded + 3 singletons + 4 dup rows = 9
    assert l1["total_records"] == 9
    assert l1["invalid_smiles"] == 1
    assert l1["chembl_excluded"] == 1
    assert l1["singleton_27"] == 3
    assert l1["exact_duplicate_27"] == 4
    assert l1["conserved"] is True
    assert l1["unique_27_entities"] == 5
    assert len(entities) == 5
    assert l1["threshold_discordant_27_group_count"] == 1

    # Layer 2 conservation: 1 singleton + 2 distinct stereoisomers + 2 ambiguous = 5
    assert l2["total_entities_27"] == 5
    assert l2["unique_14_skeletons"] == 3
    assert l2["singleton_14_entities"] == 1
    assert l2["distinct_stereoisomer_14_entities"] == 2
    assert l2["ambiguous_collision_14_entities"] == 2
    assert l2["clean_unique_entities"] == 3
    assert l2["conserved"] is True
    assert l2["distinct_stereoisomer_pair_counts"] == {
        "enantiomer_pair": 1,
        "diastereomer_or_geometric_pair": 0,
    }
    # Both M1_R (row_count=2) and M1_U stay attached inside the ambiguous group.
    amb_grp = report["ambiguous_collision_14_groups"][0]
    assert amb_grp["reason"] == "chiral_vs_unspecified_stereo"
    assert sorted(ent["row_count"] for ent in amb_grp["entities"]) == [1, 2]
    # M2_R (row_count=2) and M2_S stay paired as a distinct enantiomer group.
    dist_grp = report["distinct_stereoisomer_14_groups"][0]
    assert dist_grp["pair_details"][0]["pair_type"] == "enantiomer_pair"
    assert sorted([dist_grp["pair_details"][0]["row_count_a"], dist_grp["pair_details"][0]["row_count_b"]]) == [1, 2]


def test_classify_14_group_chemical_precedence() -> None:
    ik14 = "DDDDDDDDDDDDDD"

    # 1. Protonation mismatch takes precedence even when block2 AND block3 both differ.
    p_a = _make_entity(
        ik27=f"{ik14}-AAAAAAAAAA-N",
        inchi="InChI=1S/C4H9NO/t2-/m0/s1",
        stereo=_make_stereo_profile(spec_tet=1),
        target=6.0,
        record_id="P_A",
    )
    p_b = _make_entity(
        ik27=f"{ik14}-BBBBBBBBBB-O",
        inchi="InChI=1S/C4H9NO/p+1/t2-/m1/s1",
        stereo=_make_stereo_profile(spec_tet=1),
        target=7.0,
        record_id="P_B",
    )
    assert classify_14_group_entities([p_a, p_b])["reason"] == "protonation_mismatch"

    # 2. Multi-component collision.
    m_a = _make_entity(
        ik27=f"{ik14}-AAAAAAAAAA-N",
        inchi="InChI=1S/C4H9NO.ClH/t2-/m0/s1",
        stereo=_make_stereo_profile(spec_tet=1),
        target=6.0,
        record_id="M_A",
        num_frags=2,
    )
    m_b = _make_entity(
        ik27=f"{ik14}-BBBBBBBBBB-N",
        inchi="InChI=1S/C4H9NO/t2-/m1/s1",
        stereo=_make_stereo_profile(spec_tet=1),
        target=6.0,
        record_id="M_B",
        num_frags=1,
    )
    assert classify_14_group_entities([m_a, m_b])["reason"] == "multicomponent_14_collision"

    # 3. Isotope difference (/i layer differs).
    i_a = _make_entity(
        ik27=f"{ik14}-AAAAAAAAAA-N",
        inchi="InChI=1S/C4H9NO/t2-/m0/s1",
        stereo=_make_stereo_profile(spec_tet=1),
        target=6.0,
        record_id="I_A",
    )
    i_b = _make_entity(
        ik27=f"{ik14}-BBBBBBBBBB-N",
        inchi="InChI=1S/C4H9NO/t2-/m0/s1/i1D",
        stereo=_make_stereo_profile(spec_tet=1),
        target=6.0,
        record_id="I_B",
    )
    assert classify_14_group_entities([i_a, i_b])["reason"] == "isotope_difference_14"

    # 4. Partial vs fully specified stereo.
    ps_a = _make_entity(
        ik27=f"{ik14}-AAAAAAAAAA-N",
        inchi="InChI=1S/C5H10O2/t2-,3-/m0/s1",
        stereo=_make_stereo_profile(spec_tet=2),
        target=7.0,
        record_id="PS_A",
    )
    ps_b = _make_entity(
        ik27=f"{ik14}-BBBBBBBBBB-N",
        inchi="InChI=1S/C5H10O2/t2-/m0/s1",
        stereo=_make_stereo_profile(spec_tet=1, unspec_tet=1),
        target=7.5,
        record_id="PS_B",
    )
    assert classify_14_group_entities([ps_a, ps_b])["reason"] == "partial_vs_specified_stereo"

    # 5. Stereoisomer pair subtypes: enantiomer vs diastereomer vs E/Z geometric.
    l_r = parse_standard_inchi_layers("InChI=1S/C4H6O6/t2-,3-/m0/s1")
    l_s = parse_standard_inchi_layers("InChI=1S/C4H6O6/t2-,3-/m1/s1")
    l_meso = parse_standard_inchi_layers("InChI=1S/C4H6O6/t2-,3+")
    l_e = parse_standard_inchi_layers("InChI=1S/C4H8/b2-1+")
    l_z = parse_standard_inchi_layers("InChI=1S/C4H8/b2-1-")

    assert classify_stereoisomer_pair(l_r, l_s) == "enantiomer_pair"
    assert classify_stereoisomer_pair(l_r, l_meso) == "diastereomer_or_geometric_pair"
    assert classify_stereoisomer_pair(l_e, l_z) == "diastereomer_or_geometric_pair"


def test_audit_cross_split_overlap_reuses_14_classifier() -> None:
    tr_entities = [
        _make_entity(
            ik27="EXACTKEYAAAAAA-BBBBBBBBBB-N",
            inchi="InChI=1S/C3H7NO2/t2-/m0/s1",
            stereo=_make_stereo_profile(spec_tet=1),
            target=12.0,
            record_id="TR_EXACT",
        ),
        _make_entity(
            ik27="SHAREDCHIRALAA-RRRRRRRRRR-N",
            inchi="InChI=1S/C4H9NO2/t2-/m0/s1",
            stereo=_make_stereo_profile(spec_tet=1),
            target=10.0,
            record_id="TR_R",
        ),
        _make_entity(
            ik27="SHAREDPROTOAAA-AAAAAAAAAA-N",
            inchi="InChI=1S/C5H9NO2/t2-/m0/s1",
            stereo=_make_stereo_profile(spec_tet=1),
            target=20.0,
            record_id="TR_PROTO",
        ),
    ]
    te_entities = [
        _make_entity(
            ik27="EXACTKEYAAAAAA-BBBBBBBBBB-N",
            inchi="InChI=1S/C3H7NO2/t2-/m0/s1",
            stereo=_make_stereo_profile(spec_tet=1),
            target=15.0,
            record_id="TE_EXACT",
        ),
        _make_entity(
            ik27="SHAREDCHIRALAA-SSSSSSSSSS-N",
            inchi="InChI=1S/C4H9NO2/t2-/m1/s1",
            stereo=_make_stereo_profile(spec_tet=1),
            target=40.0,
            record_id="TE_S",
        ),
        _make_entity(
            ik27="SHAREDCHIRALAA-UHFFFAOYSA-N",
            inchi="InChI=1S/C4H9NO2",
            stereo=_make_stereo_profile(unspec_tet=1),
            target=25.0,
            record_id="TE_UNSPEC",
        ),
        _make_entity(
            ik27="SHAREDPROTOAAA-BBBBBBBBBB-O",
            inchi="InChI=1S/C5H9NO2/p+1/t2-/m0/s1",
            stereo=_make_stereo_profile(spec_tet=1),
            target=30.0,
            record_id="TE_PROTO",
        ),
    ]

    overlap = audit_cross_split_overlap(tr_entities, te_entities)
    assert overlap["shared_14_skeleton_count"] == 3
    assert overlap["exact_27_overlap_count"] == 1
    assert overlap["distinct_stereoisomer_14_overlap_pair_count"] == 1
    assert overlap["distinct_stereoisomer_14_overlaps"][0]["pair_type"] == "enantiomer_pair"
    assert overlap["distinct_stereoisomer_14_overlaps"][0]["fold_change"] == pytest.approx(4.0)
    assert overlap["ambiguous_14_overlap_pair_count"] == 2
    reasons = {item["reason"] for item in overlap["ambiguous_14_overlaps"]}
    assert reasons == {"chiral_vs_unspecified_stereo", "protonation_mismatch"}


def test_audit_t5_zeros_and_2d_censoring_matrix() -> None:
    train_rows = [
        {"Molecule Name": "TR_POS", "SMILES": "CCO", "HLM CLint": "20.0"},
        {"Molecule Name": "TR_ZERO", "SMILES": "CCC", "HLM CLint": "0.0"},
        {"Molecule Name": "TR_CENS", "SMILES": "CCN", "HLM CLint": ""},
    ]
    test_rows = [
        {"Molecule Name": "TE_POS", "SMILES": "CCCO", "HLM CLint": "40.0"},
        {"Molecule Name": "TE_ZERO", "SMILES": "CCCC", "HLM CLint": "0.0"},
        {"Molecule Name": "TE_CENS", "SMILES": "CCCN", "HLM CLint": ""},
    ]
    raw_rows = [
        {"Molecule Name": "TR_POS", "SMILES": "CCO", "HLM CLint": "20"},
        {"Molecule Name": "TR_ZERO", "SMILES": "CCC", "HLM CLint": "0"},
        {"Molecule Name": "TR_CENS", "SMILES": "CCN", "HLM CLint": "< 4.5"},
        {"Molecule Name": "TE_POS", "SMILES": "CCCO", "HLM CLint": "40"},
        {"Molecule Name": "TE_ZERO", "SMILES": "CCCC", "HLM CLint": "0"},
        {"Molecule Name": "TE_CENS", "SMILES": "CCCN", "HLM CLint": "< 8.6"},
        {"Molecule Name": "RAW_ONLY", "SMILES": "CO", "HLM CLint": "> 252.5"},
    ]

    train_records = [
        StandardizedRecord(0, "TR_POS", "CCO", 20.0, "valid_organic", inchikey_27="AAAAAAAAAAAAAA-UHFFFAOYSA-N", inchikey_14="AAAAAAAAAAAAAA"),
        StandardizedRecord(1, "TR_ZERO", "CCC", 0.0, "valid_organic", inchikey_27="BBBBBBBBBBBBBB-UHFFFAOYSA-N", inchikey_14="BBBBBBBBBBBBBB"),
    ]
    test_records = [
        StandardizedRecord(0, "TE_POS", "CCCO", 40.0, "valid_organic", inchikey_27="CCCCCCCCCCCCCC-UHFFFAOYSA-N", inchikey_14="CCCCCCCCCCCCCC"),
        StandardizedRecord(1, "TE_ZERO", "CCCC", 0.0, "valid_organic", inchikey_27="DDDDDDDDDDDDDD-UHFFFAOYSA-N", inchikey_14="DDDDDDDDDDDDDD"),
    ]

    def mock_std(smi: str | None) -> dict[str, Any]:
        mapping = {
            "CCCC": ("DDDDDDDDDDDDDD-UHFFFAOYSA-N", "DDDDDDDDDDDDDD"),
            "CCC": ("BBBBBBBBBBBBBB-UHFFFAOYSA-N", "BBBBBBBBBBBBBB"),
        }
        if smi in mapping:
            ik27, ik14 = mapping[smi]
            return {"record_outcome": "valid_organic", "inchikey_27": ik27, "inchikey_14": ik14}
        return {"record_outcome": "valid_organic", "inchikey_27": "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N", "inchikey_14": "ZZZZZZZZZZZZZZ"}

    res = audit_t5_zeros_and_censoring(
        train_rows,
        test_rows,
        raw_rows,
        train_records=train_records,
        test_records=test_records,
        candidate_thresholds=(10.0, 20.0, 40.0),
        standardizer_fn=mock_std,
    )
    assert res["censored_total_in_raw"] == 3
    assert res["censored_by_membership"] == {"train_csv": 1, "test_csv": 1, "raw_only": 1}
    assert res["censoring_matrix"]["test_csv|missing"]["< 8.6"] == 1
    assert res["censoring_matrix"]["train_csv|missing"]["< 4.5"] == 1
    assert res["censoring_matrix"]["raw_only|missing"]["> 252.5"] == 1
    assert res["censoring_matrix"]["test_csv|measured"]["zero_numeric"] == 1
    assert res["split_censoring_rates"]["test_csv"]["censored_share"] == pytest.approx(1 / 3)
    assert res["test_zero_count"] == 1
    assert res["test_zero_records"][0]["raw_value_category"] == "zero_numeric"
    assert len(res["test_zero_records"][0]["inchikey_27_raw_matches"]) == 1
    # Check all vs positive-only distributions.
    assert res["distributions"]["test_all_measured"]["count"] == 2
    assert res["distributions"]["test_positive_only"]["count"] == 1
    assert res["distributions"]["test_all_measured"]["quantiles"]["p50"] == pytest.approx(20.0)
    assert res["distributions"]["test_positive_only"]["quantiles"]["p50"] == pytest.approx(40.0)


def test_audit_target_pileup_t1_and_t2_float_precision() -> None:
    recs = [
        StandardizedRecord(0, "C0", "CCO", 4.0, "valid_organic", series_id="Pyrim"),
        StandardizedRecord(1, "C1", "CCN", 4.000000000000001, "valid_organic", series_id="Pyrim"),
        StandardizedRecord(2, "C2", "CCC", 4.1549, "valid_organic", series_id="Tetra"),
        StandardizedRecord(3, "C3", "COC", 4.0, "valid_organic", series_id="Tetra"),
        StandardizedRecord(4, "C4", "CSC", 8.6, "valid_organic", series_id="Tetra"),
    ]
    pile = audit_target_pileup(recs, target_value=4.0, tol=1e-9)
    assert pile["total_records"] == 5
    assert pile["near_target_count"] == 3
    assert pile["exact_target_count"] == 2
    assert pile["float_offset_count"] == 1
    assert pile["float_offset_records"][0]["record_id"] == "C1"
    assert pile["below_target_count"] == 0
    assert pile["smallest_values_above_target"] == [4.1549, 8.6]
    assert pile["by_series"][0]["series_id"] == "Pyrim"
    assert pile["by_series"][0]["near_target_fraction"] == pytest.approx(1.0)


def test_run_stage1_audit_cli_with_mock_standardizer(tmp_path: Path) -> None:
    audit_script = _load_script_module("run_stage1_audit.py")
    data_root = tmp_path / "AssayLoop_Data"
    raw = data_root / "raw"
    (raw / "t1_mmp8").mkdir(parents=True)
    (raw / "t2_fxa").mkdir(parents=True)
    (raw / "t5_openadmet_hlm").mkdir(parents=True)

    (raw / "t1_mmp8" / "data.csv").write_text(
        "DATE,CPD_ID,SERIES_ID,SMILES,pIC50\n"
        "2001-01-01,C0,S1,CCO,4.000000000000001\n"
        "2001-01-02,C1,S1,CCN,8.7\n",
        encoding="utf-8",
    )
    (raw / "t2_fxa" / "data.csv").write_text(
        "DATE,CPD_ID,SERIES_ID,SMILES,pKi\n"
        "2002-01-01,F0,A1,CCC,4.0\n"
        "2002-01-02,F1,A1,CCCC,8.6\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_train.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\n"
        "E-1,CCO,15.0\n"
        "E-2,CCN,\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_test.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\n"
        "E-3,CCC,0.0\n"
        "E-4,CCCC,\n",
        encoding="utf-8",
    )
    (raw / "t5_openadmet_hlm" / "expansion_data_raw.csv").write_text(
        "Molecule Name,SMILES,HLM CLint\n"
        "E-1,CCO,15\n"
        "E-2,CCN,< 4.5\n"
        "E-3,CCC,0\n"
        "E-4,CCCC,< 8.6\n",
        encoding="utf-8",
    )

    custom_tasks = tmp_path / "pilot_tasks.yaml"
    custom_tasks.write_text(
        """
protocol:
  rounds: 5
  batch_size: 8
  total_budget: 40
tasks:
  t1_mmp8:
    raw_files: { main: "t1_mmp8/data.csv" }
    columns: { id: CPD_ID, smiles: SMILES, target: pIC50, date: DATE, official_series: SERIES_ID }
    optimization: { provisional_hit_threshold: 8.5, threshold_operator: ">=" }
    expected_raw_rows: 2
  t2_fxa:
    raw_files: { main: "t2_fxa/data.csv" }
    columns: { id: CPD_ID, smiles: SMILES, target: pKi, date: DATE, official_series: SERIES_ID }
    optimization: { provisional_hit_threshold: 8.5, threshold_operator: ">=" }
    expected_raw_rows: 2
  t5_openadmet_hlm:
    raw_files:
      train: "t5_openadmet_hlm/expansion_data_train.csv"
      test: "t5_openadmet_hlm/expansion_data_test.csv"
      raw_with_modifiers: "t5_openadmet_hlm/expansion_data_raw.csv"
    columns: { id: "Molecule Name", smiles: SMILES, target: "HLM CLint" }
    expected_non_null_rows: { train: 1, test: 1 }
""".strip(),
        encoding="utf-8",
    )

    def fake_std(smi: str | None) -> dict[str, Any]:
        keys = {
            "CCO": ("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "InChI=1S/C2H6O/c1-2-3"),
            "CCN": ("QUSNBJAOQETVEO-UHFFFAOYSA-N", "InChI=1S/C2H7N/c1-2-3"),
            "CCC": ("ATUOYWHBWRKTHZ-UHFFFAOYSA-N", "InChI=1S/C3H8/c1-3-2"),
            "CCCC": ("IJDNQMDRQITEOD-UHFFFAOYSA-N", "InChI=1S/C4H10/c1-3-4-2"),
        }
        ik27, inchi = keys[str(smi)]
        ik14, b2, b3 = parse_inchikey_blocks(ik27)
        return {
            "record_outcome": "valid_organic",
            "standardized_smiles": smi,
            "inchikey_27": ik27,
            "inchikey_14": ik14,
            "inchikey_block2": b2,
            "inchikey_block3": b3,
            "standard_inchi": inchi,
            "stereo_profile": _make_stereo_profile(),
            "num_raw_fragments": 1,
            "num_parent_fragments": 1,
            "is_organic": True,
        }

    out = audit_script.run_stage1_audit(
        data_root=data_root,
        verify_manifest=False,
        standardizer_fn=fake_std,
        tasks_config_path=custom_tasks,
    )
    assert out["json_path"].is_file()
    assert out["md_path"].is_file()
    loaded = json.loads(out["json_path"].read_text(encoding="utf-8"))
    assert loaded["floor_pileups"]["t1_mmp8"]["float_offset_count"] == 1
    assert loaded["floor_pileups"]["t2_fxa"]["exact_target_count"] == 1
    assert loaded["t5_zeros_and_censoring"]["censored_by_membership"]["test_csv"] == 1
    assert loaded["t5_zeros_and_censoring"]["censored_by_membership"]["train_csv"] == 1
    md_text = out["md_path"].read_text(encoding="utf-8")
    assert "先用大白话看结论" in md_text
    assert "flowchart LR" in md_text


def test_chembl_standardizer_salt_solvent_isotope_charge_and_nitro() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("chembl_structure_pipeline")

    # Non-salt organic acid (ibuprofen) + water hydrate + Na+ -> neutralized ibuprofen parent.
    ibu_na_hydrate = standardize_smiles_chembl("CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Na+].O")
    ibu_neutral = standardize_smiles_chembl("CC(C)Cc1ccc(C(C)C(=O)O)cc1")
    assert ibu_na_hydrate["record_outcome"] == "valid_organic"
    assert ibu_na_hydrate["inchikey_27"] == ibu_neutral["inchikey_27"]
    assert ibu_na_hydrate["had_salt_or_solvent_stripped"] is True

    # 2:1 calcium salt of non-salt organic acid (ibuprofen) -> single neutralized parent molecule.
    ibu_ca_salt = standardize_smiles_chembl(
        "CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.CC(C)Cc1ccc(C(C)C(=O)[O-])cc1.[Ca+2]"
    )
    assert ibu_ca_salt["record_outcome"] == "valid_organic"
    assert ibu_ca_salt["inchikey_27"] == ibu_neutral["inchikey_27"]

    # All-salt entry (sodium benzoate) keeps both salt components per Bento et al. (2020) rules.
    na_benzoate = standardize_smiles_chembl("O=C([O-])c1ccccc1.[Na+].O")
    assert na_benzoate["record_outcome"] == "valid_organic"
    assert na_benzoate["is_mixture"] is True
    assert na_benzoate["num_parent_fragments"] == 2

    # Amine HCl salt -> neutralized free amine.
    hcl_salt = standardize_smiles_chembl("CCN.Cl")
    amine = standardize_smiles_chembl("CCN")
    assert hcl_salt["inchikey_27"] == amine["inchikey_27"]

    # Isotope stripping (deuterium & 13C).
    deuterated = standardize_smiles_chembl("[2H]C([2H])([2H])O")
    labeled_c = standardize_smiles_chembl("[13CH3]O")
    methanol = standardize_smiles_chembl("CO")
    assert deuterated["inchikey_27"] == methanol["inchikey_27"]
    assert labeled_c["inchikey_27"] == methanol["inchikey_27"]
    assert deuterated["had_isotope_stripped"] is True

    # Permanent quaternary nitrogen keeps +1 charge while chloride is stripped.
    quat = standardize_smiles_chembl("C[N+](C)(C)C.[Cl-]")
    assert quat["record_outcome"] == "valid_organic"
    assert quat["formal_charge"] == 1
    assert quat["has_permanent_charge"] is True
    assert quat["had_salt_or_solvent_stripped"] is True

    # Pentavalent hypervalent nitro normalizes to charge-separated nitro.
    hyper_nitro = standardize_smiles_chembl("c1ccccc1N(=O)=O")
    std_nitro = standardize_smiles_chembl("c1ccccc1[N+](=O)[O-]")
    assert hyper_nitro["record_outcome"] == "valid_organic"
    assert hyper_nitro["inchikey_27"] == std_nitro["inchikey_27"]


def test_chembl_standardizer_preserves_chirality_and_stereo_classes() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("chembl_structure_pipeline")

    ala_l = standardize_smiles_chembl("C[C@H](N)C(=O)O")
    ala_d = standardize_smiles_chembl("C[C@@H](N)C(=O)O")
    ala_rac = standardize_smiles_chembl("CC(N)C(=O)O")
    assert ala_l["inchikey_14"] == ala_d["inchikey_14"] == ala_rac["inchikey_14"]
    assert ala_l["inchikey_27"] != ala_d["inchikey_27"]
    assert ala_l["stereo_profile"].spec_status == "fully_specified"
    assert ala_rac["stereo_profile"].spec_status == "unspecified"

    ent_l = _make_entity(
        ik27=ala_l["inchikey_27"],
        inchi=ala_l["standard_inchi"],
        stereo=ala_l["stereo_profile"],
        target=8.0,
        record_id="L_ALA",
    )
    ent_d = _make_entity(
        ik27=ala_d["inchikey_27"],
        inchi=ala_d["standard_inchi"],
        stereo=ala_d["stereo_profile"],
        target=6.0,
        record_id="D_ALA",
    )
    ent_rac = _make_entity(
        ik27=ala_rac["inchikey_27"],
        inchi=ala_rac["standard_inchi"],
        stereo=ala_rac["stereo_profile"],
        target=7.0,
        record_id="RAC_ALA",
    )
    pair_res = classify_14_group_entities([ent_l, ent_d])
    assert pair_res["group_class"] == "distinct_stereoisomer_14"
    assert pair_res["pair_details"][0]["pair_type"] == "enantiomer_pair"

    amb_res = classify_14_group_entities([ent_l, ent_rac])
    assert amb_res["group_class"] == "ambiguous_collision_14"
    assert amb_res["reason"] == "chiral_vs_unspecified_stereo"

    # 2,3-Butanediol (non-salt molecule): (2R,3R) vs (2S,3S) enantiomers vs (2R,3S) meso diastereomer.
    # (ChEMBL intentionally flattens tartrate counterion stereochemistry via flatten_tartrate_mol.)
    b_rr = standardize_smiles_chembl("C[C@H](O)[C@@H](O)C")
    b_ss = standardize_smiles_chembl("C[C@@H](O)[C@H](O)C")
    b_meso = standardize_smiles_chembl("C[C@H](O)[C@H](O)C")
    l_rr = parse_standard_inchi_layers(b_rr["standard_inchi"])
    l_ss = parse_standard_inchi_layers(b_ss["standard_inchi"])
    l_meso = parse_standard_inchi_layers(b_meso["standard_inchi"])
    assert classify_stereoisomer_pair(l_rr, l_ss) == "enantiomer_pair"
    assert classify_stereoisomer_pair(l_rr, l_meso) == "diastereomer_or_geometric_pair"

    # Thalidomide R vs S remain distinct after ChEMBL standardization.
    thal_r = standardize_smiles_chembl("O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1")
    thal_s = standardize_smiles_chembl("O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1")
    assert thal_r["inchikey_14"] == thal_s["inchikey_14"]
    assert thal_r["inchikey_27"] != thal_s["inchikey_27"]


def test_chembl_standardizer_separates_invalid_excluded_and_mixture() -> None:
    pytest.importorskip("rdkit")
    pytest.importorskip("chembl_structure_pipeline")

    bad = standardize_smiles_chembl("C1CC(invalid")
    assert bad["record_outcome"] == "invalid_smiles"

    empty = standardize_smiles_chembl("   ")
    assert empty["record_outcome"] == "invalid_smiles"

    pt_complex = standardize_smiles_chembl("N.N.[Cl-].[Cl-].[Pt+2]")
    assert pt_complex["record_outcome"] == "chembl_excluded"
    assert pt_complex["excluded_by_chembl"] is True

    pt_coord = standardize_smiles_chembl("[Pt](Cl)(Cl)(N)N")
    assert pt_coord["record_outcome"] == "chembl_excluded"
    assert pt_coord["excluded_by_chembl"] is True

    # Two-component organic drug mixture (co-trimoxazole: trimethoprim + sulfamethoxazole).
    mixture = standardize_smiles_chembl(
        "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC.Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1"
    )
    assert mixture["record_outcome"] == "valid_organic"
    assert mixture["is_mixture"] is True
    assert mixture["num_parent_fragments"] == 2
