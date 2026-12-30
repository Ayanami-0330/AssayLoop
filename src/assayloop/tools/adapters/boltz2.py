"""Boltz-2 co-folding adapter with per-chain paired MSA, dynamic CIF indexing, and SDF repair.

Preserves full header-stripped complex .cif files plus bond-order-restored *_ligand.sdf
files in the identical coordinate frame for PoseBusters and PLIP downstream checks.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop.tools.adapters.base import AdapterRunResult, ToolAdapter
from assayloop.tools.sanitizer import strip_cif_headers, strip_sdf_header
from assayloop.tools.schema import LabelFreeMolecule


def resolve_chain_msa_paths(
    msa_dir: Path,
    chain_ids: Sequence[str],
) -> dict[str, Path]:
    """Resolve distinct precomputed MSA files per protein chain."""
    ordered = sorted(chain_ids)
    if len(ordered) == 1:
        ch = ordered[0]
        for fname in (f"msa_{ch}.csv", f"msa_{ch}.a3m", "msa.a3m"):
            if (msa_dir / fname).is_file():
                return {ch: msa_dir / fname}
        return {}
    resolved = {
        ch: msa_dir / f"msa_{ch}.csv"
        for ch in ordered
        if (msa_dir / f"msa_{ch}.csv").is_file()
    }
    if resolved and len(resolved) != len(ordered):
        missing = [ch for ch in ordered if ch not in resolved]
        raise FileNotFoundError(
            f"Heterodimer MSA cache incomplete in {msa_dir}; missing chains: {missing}"
        )
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("Distinct heterodimer chains require distinct MSA CSV files.")
    return resolved


def _extract_atom_site_loop(lines: Sequence[str]) -> tuple[list[str], int]:
    idx = 0
    while idx < len(lines):
        if lines[idx].strip() == "loop_":
            idx += 1
            headers: list[str] = []
            while idx < len(lines) and lines[idx].strip().startswith("_atom_site."):
                headers.append(lines[idx].strip())
                idx += 1
            if headers:
                return headers, idx
        idx += 1
    raise ValueError("No _atom_site loop found in mmCIF text.")


def _collect_cif_chain_order(lines: Sequence[str], start_idx: int, asym_col: int) -> list[str]:
    seen: list[str] = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        if not stripped or stripped in {"#", "loop_"} or stripped.startswith("_"):
            break
        parts = stripped.split()
        if len(parts) > asym_col and parts[asym_col] not in seen:
            seen.append(parts[asym_col])
    return seen


def resolve_cif_chain_indices(
    cif_text: str,
    protein_chain_ids: Sequence[str],
    ligand_chain_id: str = "LIG",
) -> tuple[list[int], int]:
    """Parse mmCIF _atom_site chain order dynamically to index pair_chains_iptm."""
    lines = cif_text.splitlines()
    headers, data_start = _extract_atom_site_loop(lines)
    col_name = (
        "_atom_site.auth_asym_id"
        if "_atom_site.auth_asym_id" in headers
        else "_atom_site.label_asym_id"
    )
    seen = _collect_cif_chain_order(lines, data_start, headers.index(col_name))
    chain_to_idx = {name: pos for pos, name in enumerate(seen)}
    if ligand_chain_id not in chain_to_idx:
        raise ValueError(f"Ligand chain '{ligand_chain_id}' missing from mmCIF {seen}.")
    prot_indices = [chain_to_idx[ch] for ch in protein_chain_ids if ch in chain_to_idx]
    if len(prot_indices) != len(protein_chain_ids):
        raise ValueError(
            f"Protein chains {list(protein_chain_ids)} not fully present in mmCIF {seen}."
        )
    return prot_indices, chain_to_idx[ligand_chain_id]


def _opt_float(data: Mapping[str, Any], key: str) -> float | None:
    return float(data[key]) if data.get(key) is not None else None


def inspect_boltz_confidence_metrics(
    confidence_json: Mapping[str, Any],
    *,
    protein_chain_indices: Sequence[int],
    ligand_chain_index: int,
) -> dict[str, float | None]:
    """Extract directional pair_chains_iptm and authentic Boltz-2 confidence JSON fields."""
    pair_matrix = confidence_json.get("pair_chains_iptm") or {}
    lig_key = str(ligand_chain_index)
    l2p_vals: list[float] = []
    p2l_vals: list[float] = []
    for prot_idx in protein_chain_indices:
        prot_key = str(prot_idx)
        if isinstance(pair_matrix.get(lig_key), dict) and prot_key in pair_matrix[lig_key]:
            l2p_vals.append(float(pair_matrix[lig_key][prot_key]))
        if isinstance(pair_matrix.get(prot_key), dict) and lig_key in pair_matrix[prot_key]:
            p2l_vals.append(float(pair_matrix[prot_key][lig_key]))
    return {
        "pair_chains_iptm_l2p": (sum(l2p_vals) / len(l2p_vals)) if l2p_vals else None,
        "pair_chains_iptm_p2l": (sum(p2l_vals) / len(p2l_vals)) if p2l_vals else None,
        "ligand_iptm": _opt_float(confidence_json, "ligand_iptm"),
        "complex_plddt": _opt_float(confidence_json, "complex_plddt"),
        "complex_iplddt": _opt_float(confidence_json, "complex_iplddt"),
        "complex_pde": _opt_float(confidence_json, "complex_pde"),
        "complex_ipde": _opt_float(confidence_json, "complex_ipde"),
    }


def format_ligand_pdb_block(atoms: Sequence[Mapping[str, Any]]) -> str:
    """Format ligand atoms into a strict PDB block with single-character chain ID 'L'."""
    lines = [
        f"HETATM{int(atom['serial']):5d} {str(atom['name']):>4s} LIG L   1    "
        f"{float(atom['x']):8.3f}{float(atom['y']):8.3f}{float(atom['z']):8.3f}"
        f"  1.00  0.00          {str(atom['element']):>2s}"
        for atom in atoms
    ]
    return "\n".join([*lines, "END"]) + "\n"


def extract_bond_order_restored_ligand_sdf(
    complex_cif_path: Path,
    template_smiles: str,
    dest_sdf_path: Path,
    inchikey_27: str,
    ligand_chain_id: str = "LIG",
) -> bool:
    """Write a coordinate-matched ligand SDF with bond orders restored from SMILES template."""
    import gemmi
    from rdkit import Chem
    from rdkit.Chem import AllChem

    template = Chem.MolFromSmiles(template_smiles)
    if template is None:
        return False
    structure = gemmi.read_structure(str(complex_cif_path))
    atom_records = [
        {
            "serial": atom.serial, "name": atom.name,
            "x": atom.pos.x, "y": atom.pos.y, "z": atom.pos.z,
            "element": atom.element.name,
        }
        for chain in structure[0] if chain.name == ligand_chain_id
        for res in chain for atom in res
    ]
    if not atom_records:
        return False
    raw_mol = Chem.MolFromPDBBlock(
        format_ligand_pdb_block(atom_records), removeHs=True, sanitize=False
    )
    if raw_mol is None:
        return False
    restored = AllChem.AssignBondOrdersFromTemplate(template, raw_mol)
    writer = Chem.SDWriter(str(dest_sdf_path))
    writer.write(restored)
    writer.close()
    dest_sdf_path.write_text(
        strip_sdf_header(dest_sdf_path.read_text(encoding="utf-8"), inchikey_27),
        encoding="utf-8",
    )
    return dest_sdf_path.is_file()


def _load_chain_sequences(receptor_dir: Path | None, kwargs: Mapping[str, Any]) -> dict[str, str]:
    provided = kwargs.get("chain_sequences")
    if isinstance(provided, Mapping) and provided:
        return {str(k): str(v) for k, v in provided.items()}
    if receptor_dir is None:
        raise FileNotFoundError(
            "Boltz2Adapter requires receptor_dir containing chain_sequences.json."
        )
    seq_path = receptor_dir / "chain_sequences.json"
    if not seq_path.is_file():
        raise FileNotFoundError(f"Missing chain_sequences.json in {receptor_dir}")
    data = json.loads(seq_path.read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"Empty chain_sequences.json in {receptor_dir}")
    return {str(k): str(v) for k, v in data.items()}


def _write_boltz_input_yaml(
    yaml_path: Path,
    *,
    chain_sequences: Mapping[str, str],
    ligand_smiles: str,
    ions: Mapping[str, int],
    msa_by_chain: Mapping[str, Path],
    predict_affinity: bool,
) -> None:
    import yaml

    sequences: list[dict[str, Any]] = []
    for chain_id, seq in sorted(chain_sequences.items()):
        prot_entry: dict[str, Any] = {"id": chain_id, "sequence": seq}
        if chain_id in msa_by_chain:
            prot_entry["msa"] = str(msa_by_chain[chain_id])
        sequences.append({"protein": prot_entry})
    for ion_code, count in sorted(ions.items()):
        for idx in range(int(count)):
            sequences.append({"ligand": {"id": f"{ion_code}{idx + 1}", "ccd": ion_code}})
    sequences.append({"ligand": {"id": "LIG", "smiles": ligand_smiles}})
    payload: dict[str, Any] = {"version": 1, "sequences": sequences}
    if predict_affinity:
        payload["properties"] = [{"affinity": {"binder": "LIG"}}]
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _parse_boltz_outputs(
    out_sub: Path,
    chain_ids: Sequence[str],
    predict_affinity: bool,
    elapsed: float,
) -> dict[str, Any]:
    cif_hits = sorted(out_sub.rglob("*.cif"))
    conf_hits = sorted(out_sub.rglob("confidence_*.json"))
    if not cif_hits or not conf_hits:
        return {"status": "failed", "error_code": "cofolding_failed", "runtime_sec": elapsed}
    prot_idx, lig_idx = resolve_cif_chain_indices(
        cif_hits[0].read_text(encoding="utf-8", errors="replace"), chain_ids
    )
    metrics = inspect_boltz_confidence_metrics(
        json.loads(conf_hits[0].read_text(encoding="utf-8")),
        protein_chain_indices=prot_idx,
        ligand_chain_index=lig_idx,
    )
    primary = metrics["pair_chains_iptm_l2p"]
    extra_aff: dict[str, float | None] = {}
    if predict_affinity:
        aff_hits = sorted(out_sub.rglob("affinity_*.json"))
        aff_data = json.loads(aff_hits[0].read_text(encoding="utf-8")) if aff_hits else {}
        raw_aff = _opt_float(aff_data, "affinity_pred_value")
        aff_prob = _opt_float(aff_data, "affinity_probability_binary")
        primary = (6.0 - raw_aff) if raw_aff is not None else None
        extra_aff = {
            "affinity_pred_value": raw_aff,
            "affinity_probability_binary": aff_prob,
        }
    return {
        "status": "ok" if primary is not None else "failed",
        "error_code": "" if primary is not None else "invalid_output",
        "score": primary, "pose_path": str(cif_hits[0]), "runtime_sec": elapsed,
        "extra_metrics": {
            **metrics,
            **extra_aff,
            "cif_prot_indices": str(prot_idx),
            "cif_lig_index": lig_idx,
        },
    }


def _finalize_boltz_winner(
    poses_dir: Path,
    ikey: str,
    win: Mapping[str, Any],
    win_smi: str,
) -> tuple[bool, dict[str, Any]]:
    dest_cif = poses_dir / f"{ikey}.cif"
    dest_sdf = poses_dir / f"{ikey}_ligand.sdf"
    raw_cif = Path(str(win["pose_path"])).read_text(encoding="utf-8", errors="replace")
    dest_cif.write_text(strip_cif_headers(raw_cif, ikey), encoding="utf-8")
    if not extract_bond_order_restored_ligand_sdf(dest_cif, win_smi, dest_sdf, ikey):
        dest_cif.unlink(missing_ok=True)
        return False, {}
    return True, dict(win.get("extra_metrics", {}))


class Boltz2Adapter(ToolAdapter):
    """Adapter for Boltz-2 structure confidence (conf) and affinity head (aff)."""

    def _run_single_isomer(
        self,
        exe: str,
        scratch: Path,
        ikey: str,
        smi: str,
        idx: int,
        *,
        chain_sequences: Mapping[str, str],
        ions: Mapping[str, int],
        msa_by_chain: Mapping[str, Path],
        predict_affinity: bool,
        seed: int,
        timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        inp_yaml, out_sub = scratch / f"{ikey}_{idx}.yaml", scratch / f"{ikey}_{idx}_out"
        _write_boltz_input_yaml(
            inp_yaml, chain_sequences=chain_sequences, ligand_smiles=smi,
            ions=ions, msa_by_chain=msa_by_chain, predict_affinity=predict_affinity,
        )
        cmd = [
            exe, "predict", str(inp_yaml), "--out_dir", str(out_sub),
            "--seed", str(seed),
            "--diffusion_samples", str(int(self.config.get("diffusion_samples", 1))),
        ]
        if not msa_by_chain:
            cmd.append("--use_msa_server")
        if bool(self.config.get("write_full_pae", False)):
            cmd.append("--write_full_pae")
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout_sec, check=False
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "failed",
                "error_code": "timeout",
                "runtime_sec": time.perf_counter() - t0,
            }
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            return {"status": "failed", "error_code": "cofolding_failed", "runtime_sec": elapsed}
        return _parse_boltz_outputs(out_sub, sorted(chain_sequences), predict_affinity, elapsed)

    def run_molecules(
        self,
        *,
        task_id: str,
        molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]],
        output_bundle_dir: Path,
        receptor_dir: Path | None = None,
        seed: int = 42,
        work_dir: Path | None = None,
        **kwargs: Any,
    ) -> AdapterRunResult:
        exe = shutil.which("boltz")
        if exe is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", diagnostics={"binary": "boltz"},
            )
        seqs = _load_chain_sequences(receptor_dir, kwargs)
        ions = dict(kwargs.get("ions") or {})
        msa_dir = (receptor_dir / "msa") if receptor_dir else None
        msa_map = resolve_chain_msa_paths(msa_dir, sorted(seqs)) if (
            msa_dir and msa_dir.is_dir()
        ) else {}
        poses_dir = output_bundle_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        scratch = (work_dir or output_bundle_dir / "_scratch") / self.tool_id
        scratch.mkdir(parents=True, exist_ok=True)
        pred_aff = self.tool_id == "boltz2_aff"
        runtime_cfg = kwargs.get("runtime_cfg") or {}
        timeout_sec = float(
            kwargs.get("timeout_sec") or runtime_cfg.get("cofolding_subprocess_timeout_sec", 600.0)
        )
        rows = [
            self.run_isomer_loop(
                mol=mol,
                iso_entry=isomers_by_key.get(mol.inchikey_27, {}),
                score_one_isomer=lambda smi, idx, m=mol: self._run_single_isomer(
                    exe, scratch, m.inchikey_27, smi, idx, chain_sequences=seqs,
                    ions=ions, msa_by_chain=msa_map, predict_affinity=pred_aff,
                    seed=seed, timeout_sec=timeout_sec,
                ),
                finalize_winner=lambda win, ws, m=mol: _finalize_boltz_winner(
                    poses_dir, m.inchikey_27, win, ws
                ),
            )
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="boltz2",
            rows=rows, pose_format=self.pose_format,
            require_primary_score=self.require_primary_score,
            diagnostics={"msa_chains_cached": sorted(msa_map)},
        )
