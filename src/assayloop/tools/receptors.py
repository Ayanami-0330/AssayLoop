"""Independent holo receptor quality audit, docking-box sizing, and whitelist cleaning.

Heavy structural and cheminformatics packages stay strictly inside runtime functions so
geometry, missing-atom, docking-box, and gate tests run locally on lightweight Windows.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from assayloop.tools.sanitizer import sanitize_pdb_whitelist, select_highest_occupancy_pdb_lines
from assayloop.tools.schema import LabelFreeMolecule

_THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _parse_pdb_atom_coords(pdb_text: str) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec not in {"ATOM", "HETATM"} or len(line) < 54:
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else line[12:16].strip()[:1]
        atoms.append(
            {
                "record": rec,
                "name": line[12:16].strip().upper(),
                "resname": line[17:20].strip().upper(),
                "chain": line[21].strip(),
                "resseq": line[22:26].strip(),
                "element": element,
                "coord": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
            }
        )
    return atoms


def compute_shared_docking_box(
    ligand_coords: Sequence[tuple[float, float, float]],
    *,
    max_pool_rg: float,
    quality_gates: Mapping[str, Any],
) -> dict[str, float]:
    """Compute a cubic docking box centered on the co-crystal ligand using 2.9 * R_g.

    Implements Feinstein & Brylinski (J. Cheminform. 2015, 7:18; Runs N' Poses Ref 67).
    """
    if not ligand_coords:
        raise ValueError("ligand_coords must be non-empty.")
    xs, ys, zs = [c[0] for c in ligand_coords], [c[1] for c in ligand_coords], [
        c[2] for c in ligand_coords
    ]
    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    edge = max(
        float(quality_gates["box_min_edge_angstrom"]),
        float(quality_gates["box_rg_multiplier"]) * float(max_pool_rg),
        span + float(quality_gates["box_padding_angstrom"]),
    )
    return {
        "center_x": sum(xs) / len(xs),
        "center_y": sum(ys) / len(ys),
        "center_z": sum(zs) / len(zs),
        "size_x": edge,
        "size_y": edge,
        "size_z": edge,
        "ligand_span_angstrom": span,
        "max_pool_rg_angstrom": float(max_pool_rg),
    }


def _extract_pocket_residue_keys(
    atoms: Sequence[Mapping[str, Any]],
    ligand_coords: Sequence[tuple[float, float, float]],
    cutoff: float,
) -> set[tuple[str, int]]:
    pocket: set[tuple[str, int]] = set()
    for atom in atoms:
        if atom["record"] != "ATOM":
            continue
        if any(_dist(atom["coord"], lc) <= cutoff for lc in ligand_coords):
            try:
                resnum = int(atom["resseq"])
            except ValueError:
                continue
            pocket.add((str(atom["chain"]), resnum))
    return pocket


def _parse_remark_missing_entries(
    raw_pdb_text: str,
) -> tuple[list[tuple[str, int]], list[tuple[str, int, int]]]:
    missing_residues: list[tuple[str, int]] = []
    missing_heavy_atoms: list[tuple[str, int, int]] = []
    for line in raw_pdb_text.splitlines():
        if line.startswith("REMARK 465") and len(line) >= 22:
            chain = line[19:20].strip()
            raw_seq = line[21:26].strip()
            if chain and raw_seq.lstrip("-").isdigit():
                missing_residues.append((chain, int(raw_seq)))
        elif line.startswith("REMARK 470") and len(line) >= 25:
            chain = line[19:20].strip()
            raw_seq = line[20:24].strip()
            atom_tokens = line[24:].split()
            if chain and raw_seq.lstrip("-").isdigit() and atom_tokens:
                missing_heavy_atoms.append((chain, int(raw_seq), len(atom_tokens)))
    return missing_residues, missing_heavy_atoms


def parse_pdb_missing_pocket_atoms(
    raw_pdb_text: str,
    ligand_coords: Sequence[tuple[float, float, float]],
    *,
    pocket_cutoff_angstrom: float,
) -> dict[str, Any]:
    """Count REMARK 465 missing residues and REMARK 470 missing heavy atoms near the pocket."""
    atoms = _parse_pdb_atom_coords(raw_pdb_text)
    pocket = _extract_pocket_residue_keys(atoms, ligand_coords, pocket_cutoff_angstrom)
    expanded = {(ch, num + delta) for ch, num in pocket for delta in (-1, 0, 1)}
    miss_res, miss_atoms = _parse_remark_missing_entries(raw_pdb_text)
    pocket_miss_res = [f"{ch}:{num}" for ch, num in miss_res if (ch, num) in expanded]
    pocket_miss_atoms = [
        f"{ch}:{num}({cnt})" for ch, num, cnt in miss_atoms if (ch, num) in expanded
    ]
    total_heavy = sum(cnt for ch, num, cnt in miss_atoms if (ch, num) in expanded)
    return {
        "missing_pocket_residue_count": len(pocket_miss_res),
        "missing_pocket_heavy_atoms": total_heavy + len(pocket_miss_res),
        "missing_pocket_residues": pocket_miss_res,
        "missing_pocket_atom_entries": pocket_miss_atoms,
    }


def measure_ion_distance_to_box(
    pdb_text: str,
    ion_resname: str,
    box: Mapping[str, float],
) -> dict[str, Any]:
    """Measure minimum distance from retained structural ions (e.g. NA) to the docking box."""
    target = ion_resname.upper()
    ions = [a for a in _parse_pdb_atom_coords(pdb_text) if a["resname"] == target]
    if not ions:
        return {"ion_resname": target, "count": 0, "min_distance_to_center_angstrom": None}
    center = (float(box["center_x"]), float(box["center_y"]), float(box["center_z"]))
    dists = [_dist(a["coord"], center) for a in ions]
    return {
        "ion_resname": target,
        "count": len(ions),
        "min_distance_to_center_angstrom": min(dists),
        "max_distance_to_center_angstrom": max(dists),
    }


def _his_neighbors_for_zn(
    zn_coord: tuple[float, float, float],
    his_n_atoms: Sequence[Mapping[str, Any]],
    zn_n_min: float,
    zn_n_max: float,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for n_atom in his_n_atoms:
        d_zn_n = _dist(zn_coord, n_atom["coord"])
        if zn_n_min <= d_zn_n <= zn_n_max:
            matches.append(
                {
                    "chain": n_atom["chain"],
                    "resseq": n_atom["resseq"],
                    "atom": n_atom["name"],
                    "zn_n_angstrom": d_zn_n,
                }
            )
    return matches


def _find_his_proton_clashes(
    zn_coord: tuple[float, float, float],
    his_h_atoms: Sequence[Mapping[str, Any]],
    clash_min: float,
) -> list[dict[str, Any]]:
    return [
        {
            "chain": h["chain"],
            "resseq": h["resseq"],
            "atom": h["name"],
            "zn_h_angstrom": d_zn_h,
        }
        for h in his_h_atoms
        if (d_zn_h := _dist(zn_coord, h["coord"])) < clash_min
    ]


def _evaluate_zn_contacts(
    zn_atoms: Sequence[Mapping[str, Any]],
    his_n: Sequence[Mapping[str, Any]],
    his_h: Sequence[Mapping[str, Any]],
    quality_gates: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    zn_min = float(quality_gates["zn_n_min_angstrom"])
    zn_max = float(quality_gates["zn_n_max_angstrom"])
    clash_min = float(quality_gates["zn_h_clash_min_angstrom"])
    best_matches: list[dict[str, Any]] = []
    clashes: list[dict[str, Any]] = []
    for zn in zn_atoms:
        matches = _his_neighbors_for_zn(zn["coord"], his_n, zn_min, zn_max)
        if len(matches) > len(best_matches):
            best_matches = matches
        clashes.extend(_find_his_proton_clashes(zn["coord"], his_h, clash_min))
    return best_matches, clashes


def _split_zn_atoms(
    atoms: Sequence[Mapping[str, Any]],
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    zn = [a for a in atoms if a["resname"] == "ZN"]
    hs = [a for a in atoms if a["element"] == "H"]
    his_n = [a for a in atoms if a["resname"] == "HIS" and a["element"] == "N"]
    his_h = [a for a in hs if a["resname"] == "HIS"]
    return zn, hs, his_n, his_h


def check_zn_his_coordination_geometry(
    pdb_text: str,
    *,
    quality_gates: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify catalytic Zn2+ histidine coordination geometry after pH 7.4 protonation."""
    zn_atoms, h_atoms, his_n, his_h = _split_zn_atoms(_parse_pdb_atom_coords(pdb_text))
    if not zn_atoms:
        return {"passed": False, "reason": "No ZN atoms found.", "catalytic_his_count": 0}
    if not h_atoms:
        return {
            "passed": False,
            "reason": "Input PDB contains zero hydrogens; run pH 7.4 protonation first.",
            "catalytic_his_count": 0,
            "protonated": False,
        }
    best_matches, clashes = _evaluate_zn_contacts(zn_atoms, his_n, his_h, quality_gates)
    expected_his = int(quality_gates["expected_catalytic_his_count"])
    return {
        "passed": len(best_matches) >= expected_his and not clashes,
        "protonated": True,
        "catalytic_his_count": len(best_matches),
        "expected_his_count": expected_his,
        "coordinating_histidines": best_matches,
        "proton_clashes": clashes,
    }


def extract_chain_sequences_from_pdb(pdb_text: str) -> dict[str, str]:
    """Extract amino-acid sequences per chain from ATOM CA records for Boltz-2 parity."""
    seen: dict[str, list[str]] = {}
    recorded: set[tuple[str, str]] = set()
    for atom in _parse_pdb_atom_coords(pdb_text):
        if atom["record"] != "ATOM" or atom["name"] != "CA":
            continue
        key = (atom["chain"], atom["resseq"])
        if key in recorded:
            continue
        recorded.add(key)
        seen.setdefault(atom["chain"], []).append(_THREE_TO_ONE.get(atom["resname"], "X"))
    return {chain: "".join(seq) for chain, seq in sorted(seen.items())}


def evaluate_receptor_gates(
    metrics: Mapping[str, Any],
    *,
    quality_gates: Mapping[str, Any],
    require_zn_check: bool = False,
) -> dict[str, Any]:
    """Evaluate Block 2 hard Gates 1-3 strictly from quality_gates config values."""
    delta_r = float(metrics["r_free"]) - float(metrics["r_work"])
    missing_heavy = int(metrics["missing_pocket_heavy_atoms"])
    zn_ok = bool(metrics["zn_his_geometry_passed"]) if require_zn_check else True
    gate1 = (
        float(metrics["r_free"]) <= float(quality_gates["max_r_free"])
        and abs(delta_r) <= float(quality_gates["max_r_free_minus_r_work"])
        and missing_heavy <= int(quality_gates["max_missing_pocket_heavy_atoms"])
        and zn_ok
    )
    smiles_resolved = bool(metrics.get("ligand_smiles_resolved", False))
    gate2 = (
        smiles_resolved
        and int(metrics["exact_27_overlap_count"]) == 0
        and int(metrics["ambiguous_14_overlap_count"]) == 0
    )
    redock_rmsd = metrics.get("redock_rmsd_angstrom")
    gate3 = redock_rmsd is not None and float(redock_rmsd) <= float(
        quality_gates["max_redock_rmsd_angstrom"]
    )
    return {
        "gate1_quality_and_metal": gate1,
        "gate2_exact_zero_overlap": gate2,
        "gate3_redock_rmsd": gate3,
        "all_passed": gate1 and gate2 and gate3,
        "delta_r": delta_r,
        "ligand_smiles_resolved": smiles_resolved,
        "max_2d_ecfp4_tanimoto": metrics.get("max_2d_ecfp4_tanimoto"),
    }


def fetch_rcsb_chemcomp_smiles(ccd_id: str, *, timeout_sec: float = 20.0) -> str | None:
    """Resolve canonical SMILES for a PDB co-crystal ligand CCD code via RCSB Data API."""
    url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_id.upper()}"
    try:
        with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except OSError:
        return None
    desc = data.get("rcsb_chem_comp_descriptor") or {}
    smiles = (
        desc.get("SMILES_stereo")
        or desc.get("SMILES")
        or desc.get("smiles_stereo")
        or desc.get("smiles")
    )
    return str(smiles).strip() if smiles else None


def fetch_rcsb_entry_metadata(pdb_id: str, *, timeout_sec: float = 20.0) -> dict[str, Any]:
    """Fetch experimental resolution and refinement metrics from the RCSB Data API."""
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.upper()}"
    with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    refine = (data.get("refine") or [{}])[0]
    info = data.get("rcsb_entry_info") or {}
    return {
        "pdb_id": pdb_id.upper(),
        "resolution_angstrom": (info.get("resolution_combined") or [None])[0],
        "r_work": refine.get("ls_R_factor_R_work"),
        "r_free": refine.get("ls_R_factor_R_free"),
        "deposition_date": (data.get("rcsb_accession_info") or {}).get("deposit_date"),
    }


def download_pdb_structure(
    pdb_id: str,
    dest_path: Path | str,
    *,
    timeout_sec: float = 30.0,
) -> Path:
    """Download a PDB coordinate file from RCSB into evaluator_only receptors/ storage."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(
        f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb",
        timeout=timeout_sec,
    ) as resp:
        target.write_bytes(resp.read())
    return target


def _estimate_pool_max_rg(smiles_list: Sequence[str]) -> float:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import Descriptors3D

    max_rg = 0.0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 2025
        if AllChem.EmbedMolecule(mol_h, params) == 0:
            max_rg = max(max_rg, float(Descriptors3D.RadiusOfGyration(mol_h)))
    return max_rg


def _compute_pool_max_rg_if_rdkit_present(pool_smiles: Sequence[str]) -> float:
    if importlib.util.find_spec("rdkit") is None:
        return 0.0
    return _estimate_pool_max_rg(pool_smiles)


def extract_cocrystal_ligand_lines(
    raw_text: str,
    ligand_resname: str,
    allowed_chains: Collection[str] | None = None,
) -> list[str]:
    """Extract chain-filtered co-crystal ligand HETATM lines with altloc deduplication."""
    target = ligand_resname.strip().upper()
    allowed_ch = {ch.strip() for ch in allowed_chains} if allowed_chains is not None else None
    matched: list[str] = []
    for line in raw_text.splitlines():
        if line[:6].strip() != "HETATM" or len(line) < 20:
            continue
        if line[17:20].strip().upper() != target:
            continue
        chain = line[21:22].strip() if len(line) >= 22 else ""
        if allowed_ch is not None and chain not in allowed_ch:
            continue
        matched.append(line)
    return select_highest_occupancy_pdb_lines(matched)


def _strip_rigid_pdbqt_headers(pdbqt_path: Path) -> None:
    """Keep only rigid receptor coordinate records accepted by AutoDock Vina 1.2."""
    allowed = {"ATOM", "HETATM", "TER", "END"}
    lines = pdbqt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    kept = [line for line in lines if line[:6].strip() in allowed]
    pdbqt_path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def _prepare_protonated_receptor(clean_pdb: Path, out_dir: Path) -> tuple[Path, Path | None]:
    """Protonate cleaned PDB at pH 7.4 and produce a rigid docking PDBQT via OpenBabel."""
    prot_pdb = out_dir / "receptor_protonated.pdb"
    pdbqt = out_dir / "receptor_clean.pdbqt"
    obabel = shutil.which("obabel")
    if obabel is None:
        return clean_pdb, None
    subprocess.run(
        [obabel, "-ipdb", str(clean_pdb), "-opdb", "-O", str(prot_pdb), "-p", "7.4"],
        capture_output=True,
        check=False,
    )
    subprocess.run(
        [obabel, "-ipdb", str(prot_pdb), "-opdbqt", "-O", str(pdbqt), "-xr"],
        capture_output=True,
        check=False,
    )
    if pdbqt.is_file():
        _strip_rigid_pdbqt_headers(pdbqt)
    return (prot_pdb if prot_pdb.is_file() else clean_pdb), (pdbqt if pdbqt.is_file() else None)


def _compute_cocrystal_redock_rmsd(
    raw_text: str,
    ligand_resname: str,
    allowed_chains: Collection[str] | None,
    receptor_pdbqt: Path | None,
    box: Mapping[str, float] | None,
    work_dir: Path,
) -> float | None:
    """Redock extracted co-crystal ligand with Vina and return symmetry-corrected RMSD."""
    vina = shutil.which("vina")
    obabel = shutil.which("obabel")
    if vina is None or obabel is None or receptor_pdbqt is None or box is None:
        return None
    lig_lines = extract_cocrystal_ligand_lines(raw_text, ligand_resname, allowed_chains)
    if not lig_lines:
        return None
    ref_pdb = work_dir / "cocrystal_ref.pdb"
    ref_pdbqt = work_dir / "cocrystal_ref.pdbqt"
    redock_pdbqt = work_dir / "cocrystal_redock.pdbqt"
    ref_pdb.write_text("\n".join([*lig_lines, "END"]) + "\n", encoding="utf-8")
    subprocess.run([obabel, "-ipdb", str(ref_pdb), "-opdbqt", "-O", str(ref_pdbqt)], check=False)
    if not ref_pdbqt.is_file():
        return None
    cmd = [
        vina, "--receptor", str(receptor_pdbqt), "--ligand", str(ref_pdbqt),
        "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]),
        "--center_z", str(box["center_z"]), "--size_x", str(box["size_x"]),
        "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
        "--exhaustiveness", "8", "--num_modes", "1", "--seed", "42",
        "--out", str(redock_pdbqt),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not redock_pdbqt.is_file():
        return None
    return _symmetry_corrected_rmsd(ref_pdb, redock_pdbqt)


def _symmetry_corrected_rmsd(ref_pdb: Path, docked_pdbqt: Path) -> float | None:
    try:
        from spyrmsd import io as spyio
        from spyrmsd import rmsd as spyrmsd

        ref = spyio.loadmol(str(ref_pdb))
        mob = spyio.loadmol(str(docked_pdbqt))
        ref.strip()
        mob.strip()
        return float(
            spyrmsd.symmrmsd(
                ref.coordinates, mob.coordinates,
                ref.atomicnums, mob.atomicnums,
                ref.adjacency_matrix, mob.adjacency_matrix,
            )
        )
    except Exception:  # noqa: BLE001
        return None


def _resolve_ligand_overlap_and_sim(
    lig_smiles: str | None,
    pool_27: set[str],
    pool_by_14: Mapping[str, Sequence[LabelFreeMolecule]],
    pool_smiles: Sequence[str],
) -> tuple[bool, int, int, float | None]:
    if not lig_smiles:
        return False, 0, 0, None
    from assayloop.data.chemistry import standardize_smiles_chembl
    from assayloop.tools.leakage import classify_danazol_overlap
    from assayloop.tools.leakage import compute_2d_template_similarity_summary

    std = standardize_smiles_chembl(lig_smiles)
    has_unspec = (
        std.stereo_profile.needs_3d_stereo_enumeration if std.stereo_profile else True
    )
    ov = classify_danazol_overlap(
        std.inchikey_27, std.inchikey_14, has_unspec, pool_27=pool_27, pool_by_14=pool_by_14
    )
    sims = compute_2d_template_similarity_summary([lig_smiles], pool_smiles)
    max_sim = sims[0] if sims else None
    return True, (1 if ov == "exact_27" else 0), (1 if ov == "ambiguous_14" else 0), max_sim


def _build_candidate_record(
    cand: Mapping[str, Any],
    *,
    task_id: str,
    quality_gates: Mapping[str, Any],
    clean_pdb_path: Path,
    pdbqt_path: Path | None,
    box: Mapping[str, float] | None,
    missing_info: Mapping[str, Any],
    zn_res: Mapping[str, Any],
    na_dist: Mapping[str, Any] | None,
    seqs: Mapping[str, str],
    overlap_tuple: tuple[bool, int, int, float | None],
    redock: float | None,
) -> dict[str, Any]:
    resolved, ov_27, ov_14, max_sim = overlap_tuple
    metrics = {
        "pdb_id": str(cand["pdb_id"]).upper(),
        "resolution_angstrom": cand["resolution_angstrom"],
        "r_work": cand["r_work"],
        "r_free": cand["r_free"],
        "missing_pocket_heavy_atoms": missing_info["missing_pocket_heavy_atoms"],
        "exact_27_overlap_count": ov_27,
        "ambiguous_14_overlap_count": ov_14,
        "ligand_smiles_resolved": resolved,
        "zn_his_geometry_passed": bool(zn_res["passed"]),
        "redock_rmsd_angstrom": redock,
        "max_2d_ecfp4_tanimoto": max_sim,
    }
    gates = evaluate_receptor_gates(
        metrics, quality_gates=quality_gates, require_zn_check=(task_id == "t1_mmp8")
    )
    return {
        **metrics, **gates, "status": "audited", "chains": list(cand["chains"]),
        "chain_sequences": dict(seqs), "missing_atom_details": dict(missing_info),
        "zn_check": dict(zn_res), "na_ion_distance": na_dist, "docking_box": box,
        "clean_pdb_path": str(clean_pdb_path),
        "pdbqt_path": str(pdbqt_path) if pdbqt_path else None,
    }


def _prepare_candidate_files(
    cand: Mapping[str, Any],
    *,
    receptor_cfg: Mapping[str, Any],
    quality_gates: Mapping[str, Any],
    max_rg: float,
    task_dir: Path,
    enable_network: bool,
) -> dict[str, Any] | None:
    pdb_id = str(cand["pdb_id"]).upper()
    raw_pdb = task_dir / "candidates_raw" / f"{pdb_id}.pdb"
    if enable_network and not raw_pdb.is_file():
        download_pdb_structure(pdb_id, raw_pdb)
    if not raw_pdb.is_file():
        return None
    raw_text = raw_pdb.read_text(encoding="utf-8", errors="replace")
    cand_dir = task_dir / "candidates_clean" / pdb_id
    cand_dir.mkdir(parents=True, exist_ok=True)
    clean_text = sanitize_pdb_whitelist(
        raw_text, allowed_het_resnames=set(receptor_cfg["retained_ions"]),
        allowed_chains=cand["chains"],
    )
    clean_pdb = cand_dir / "receptor_clean.pdb"
    clean_pdb.write_text(clean_text, encoding="utf-8")
    prot_pdb, pdbqt = _prepare_protonated_receptor(clean_pdb, cand_dir)
    lig_name = str(cand["ligand_resname"]).upper()
    lig_lines = extract_cocrystal_ligand_lines(raw_text, lig_name, cand["chains"])
    coords = [a["coord"] for a in _parse_pdb_atom_coords("\n".join(lig_lines))]
    box = compute_shared_docking_box(
        coords, max_pool_rg=max_rg, quality_gates=quality_gates
    ) if coords else None
    seqs = extract_chain_sequences_from_pdb(clean_text)
    if box is not None:
        (cand_dir / "docking_box.json").write_text(
            json.dumps(box, indent=2) + "\n", encoding="utf-8"
        )
    (cand_dir / "chain_sequences.json").write_text(
        json.dumps(seqs, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "raw_text": raw_text, "cand_dir": cand_dir, "clean_pdb": clean_pdb,
        "prot_pdb": prot_pdb, "pdbqt": pdbqt, "lig_name": lig_name,
        "coords": coords, "box": box, "seqs": seqs,
    }


def _audit_single_candidate(
    cand: Mapping[str, Any],
    *,
    task_id: str,
    receptor_cfg: Mapping[str, Any],
    quality_gates: Mapping[str, Any],
    pool_27: set[str],
    pool_by_14: Mapping[str, Sequence[LabelFreeMolecule]],
    pool_smiles: Sequence[str],
    max_rg: float,
    task_dir: Path,
    enable_network: bool,
) -> dict[str, Any]:
    prep = _prepare_candidate_files(
        cand, receptor_cfg=receptor_cfg, quality_gates=quality_gates,
        max_rg=max_rg, task_dir=task_dir, enable_network=enable_network,
    )
    if prep is None:
        return {
            "pdb_id": str(cand["pdb_id"]).upper(), "status": "missing_pdb", "all_passed": False,
            "resolution_angstrom": cand.get("resolution_angstrom"),
            "r_work": cand.get("r_work"), "r_free": cand.get("r_free"),
        }
    missing_info = parse_pdb_missing_pocket_atoms(
        prep["raw_text"], prep["coords"],
        pocket_cutoff_angstrom=float(quality_gates["pocket_cutoff_angstrom"]),
    ) if prep["coords"] else {"missing_pocket_heavy_atoms": 0}
    zn_res = check_zn_his_coordination_geometry(
        prep["prot_pdb"].read_text(encoding="utf-8", errors="replace"), quality_gates=quality_gates
    ) if task_id == "t1_mmp8" else {"passed": True, "skipped": True}
    na_dist = measure_ion_distance_to_box(prep["raw_text"], "NA", prep["box"]) if (
        bool(receptor_cfg.get("measure_na_distance", False)) and prep["box"] is not None
    ) else None
    lig_smiles = cand.get("ligand_smiles") or (
        fetch_rcsb_chemcomp_smiles(prep["lig_name"]) if enable_network else None
    )
    overlap_tuple = _resolve_ligand_overlap_and_sim(lig_smiles, pool_27, pool_by_14, pool_smiles)
    redock = _compute_cocrystal_redock_rmsd(
        prep["raw_text"],
        prep["lig_name"],
        cand["chains"],
        prep["pdbqt"],
        prep["box"],
        prep["cand_dir"],
    )
    return _build_candidate_record(
        cand, task_id=task_id, quality_gates=quality_gates, clean_pdb_path=prep["clean_pdb"],
        pdbqt_path=prep["pdbqt"], box=prep["box"], missing_info=missing_info, zn_res=zn_res,
        na_dist=na_dist, seqs=prep["seqs"], overlap_tuple=overlap_tuple, redock=redock,
    )


def export_selected_receptor(candidate_dir: Path, task_receptor_dir: Path) -> None:
    """Copy winning candidate artifacts to receptors/<task_id>/ for Stage 2 and Stage 4."""
    task_receptor_dir.mkdir(parents=True, exist_ok=True)
    filenames = (
        "receptor_clean.pdb",
        "receptor_clean.pdbqt",
        "docking_box.json",
        "chain_sequences.json",
    )
    for name in filenames:
        src = candidate_dir / name
        if src.is_file():
            shutil.copy2(src, task_receptor_dir / name)


def prepare_and_audit_candidate_receptors(
    *,
    task_id: str,
    receptor_cfg: Mapping[str, Any],
    quality_gates: Mapping[str, Any],
    pool_molecules: Sequence[LabelFreeMolecule],
    receptors_root: Path,
    enable_network: bool = True,
) -> list[dict[str, Any]]:
    """Audit candidate holo PDBs, clean via whitelist, protonate, and compute docking boxes."""
    excluded = {str(pdb).upper() for pdb in receptor_cfg["excluded_pdb_ids"]}
    task_dir = receptors_root / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    pool_smiles = [m.standardized_smiles for m in pool_molecules]
    pool_27 = {m.inchikey_27 for m in pool_molecules}
    pool_by_14: dict[str, list[LabelFreeMolecule]] = {}
    for mol in pool_molecules:
        pool_by_14.setdefault(mol.inchikey_14, []).append(mol)
    max_rg = _compute_pool_max_rg_if_rdkit_present(pool_smiles)

    results: list[dict[str, Any]] = []
    for cand in receptor_cfg["candidates"]:
        pdb_id = str(cand["pdb_id"]).upper()
        if pdb_id in excluded:
            raise ValueError(f"Candidate PDB '{pdb_id}' appears in hard exclusion list.")
        results.append(
            _audit_single_candidate(
                cand,
                task_id=task_id,
                receptor_cfg=receptor_cfg,
                quality_gates=quality_gates,
                pool_27=pool_27,
                pool_by_14=pool_by_14,
                pool_smiles=pool_smiles,
                max_rg=max_rg,
                task_dir=task_dir,
                enable_network=enable_network,
            )
        )
    return results
