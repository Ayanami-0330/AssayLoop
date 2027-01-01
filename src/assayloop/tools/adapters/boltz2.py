"""Boltz-2 co-folding adapter with directory batching, atomic resume, and dual-head export.

Preserves full header-stripped complex .cif files plus bond-order-restored *_ligand.sdf
files in the identical coordinate frame for PoseBusters and PLIP downstream checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop.tools.adapters.base import AdapterRunResult, ToolAdapter
from assayloop.tools.sanitizer import strip_cif_headers, strip_sdf_header
from assayloop.tools.schema import LabelFreeMolecule, ToolScoreRow, write_tool_output_bundle
from assayloop.tools.stereo import aggregate_isomer_outcomes
from assayloop.utils.hashing import sha256_file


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


def _matrix_lookup(
    pair_matrix: Mapping[str, Any],
    row_key: str,
    col_key: str,
) -> float | None:
    row = pair_matrix.get(row_key)
    if isinstance(row, Mapping) and col_key in row:
        return float(row[col_key])
    return None


def inspect_boltz_confidence_metrics(
    confidence_json: Mapping[str, Any],
    *,
    protein_chain_indices: Sequence[int],
    ligand_chain_index: int,
    protein_chain_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Extract directional pair_chains_iptm using max aggregation across protein chains.

    Per jwohlwend/boltz@v2.2.1 (confidence_utils.py:compute_ptms and writer.py),
    pair_chains_iptm[idx1][idx2] aligns on chain idx2 and scores chain idx1 atoms.
    Aggregating with max() across protein chains preserves catalytic-chain signal on
    heterodimers while recording per-chain values in pair_chains_iptm_by_chain.
    """
    pair_matrix = confidence_json.get("pair_chains_iptm") or {}
    lig_key = str(ligand_chain_index)
    use_ids = protein_chain_ids is not None and len(protein_chain_ids) == len(
        protein_chain_indices
    )
    labels = list(protein_chain_ids) if use_ids else [str(idx) for idx in protein_chain_indices]
    l2p_vals: list[float] = []
    p2l_vals: list[float] = []
    by_chain: dict[str, dict[str, float | None]] = {}
    for label, prot_idx in zip(labels, protein_chain_indices):
        prot_key = str(prot_idx)
        l2p = _matrix_lookup(pair_matrix, lig_key, prot_key)
        p2l = _matrix_lookup(pair_matrix, prot_key, lig_key)
        if l2p is not None:
            l2p_vals.append(l2p)
        if p2l is not None:
            p2l_vals.append(p2l)
        by_chain[label] = {"l2p": l2p, "p2l": p2l}
    return {
        "pair_chains_iptm_l2p": max(l2p_vals) if l2p_vals else None,
        "pair_chains_iptm_p2l": max(p2l_vals) if p2l_vals else None,
        "pair_chains_iptm_by_chain": by_chain,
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
    try:
        restored = AllChem.AssignBondOrdersFromTemplate(template, raw_mol)
        writer = Chem.SDWriter(str(dest_sdf_path))
        writer.write(restored)
        writer.close()
        dest_sdf_path.write_text(
            strip_sdf_header(dest_sdf_path.read_text(encoding="utf-8"), inchikey_27),
            encoding="utf-8",
        )
    except Exception:
        dest_sdf_path.unlink(missing_ok=True)
        return False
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


def _extract_affinity_fields(out_sub: Path) -> tuple[float | None, dict[str, float | None]]:
    aff_hits = sorted(out_sub.rglob("affinity_*.json"))
    aff_data = json.loads(aff_hits[0].read_text(encoding="utf-8")) if aff_hits else {}
    raw_aff = _opt_float(aff_data, "affinity_pred_value")
    aff_prob = _opt_float(aff_data, "affinity_probability_binary")
    primary = (6.0 - raw_aff) if raw_aff is not None else None
    return primary, {
        "affinity_pred_value": raw_aff,
        "affinity_probability_binary": aff_prob,
    }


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
    try:
        prot_idx, lig_idx = resolve_cif_chain_indices(
            cif_hits[0].read_text(encoding="utf-8", errors="replace"), chain_ids
        )
        metrics = inspect_boltz_confidence_metrics(
            json.loads(conf_hits[0].read_text(encoding="utf-8")),
            protein_chain_indices=prot_idx,
            ligand_chain_index=lig_idx,
            protein_chain_ids=chain_ids,
        )
        primary = metrics["pair_chains_iptm_l2p"]
        extra_aff: dict[str, float | None] = {}
        if predict_affinity:
            primary, extra_aff = _extract_affinity_fields(out_sub)
    except (ValueError, json.JSONDecodeError):
        return {"status": "failed", "error_code": "invalid_output", "runtime_sec": elapsed}
    scalar_metrics = {
        k: (json.dumps(v, sort_keys=True) if k == "pair_chains_iptm_by_chain" else v)
        for k, v in metrics.items()
    }
    return {
        "status": "ok" if primary is not None else "failed",
        "error_code": "" if primary is not None else "invalid_output",
        "score": primary, "pose_path": str(cif_hits[0]), "runtime_sec": elapsed,
        "extra_metrics": {
            **scalar_metrics,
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


def _boltz_isomer_stem(inchikey_27: str, idx: int) -> str:
    return f"{inchikey_27}__{idx:02d}"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def compute_boltz_input_fingerprint(
    *,
    task_id: str,
    tool_id: str,
    seed: int,
    chain_sequences: Mapping[str, str],
    ions: Mapping[str, int],
    msa_by_chain: Mapping[str, Path],
    diffusion_samples: int,
    predict_affinity: bool,
) -> str:
    """Compute a path-independent SHA-256 fingerprint over Boltz-2 inference inputs."""
    msa_digests = {
        str(chain_id): {
            "size_bytes": Path(path).stat().st_size,
            "sha256": sha256_file(path),
        }
        for chain_id, path in sorted(msa_by_chain.items())
    }
    payload = {
        "task_id": str(task_id),
        "tool_id": str(tool_id),
        "seed": int(seed),
        "chain_sequences": {str(ch): str(seq) for ch, seq in sorted(chain_sequences.items())},
        "ions": {str(ion): int(cnt) for ion, cnt in sorted(ions.items())},
        "msa_by_chain": msa_digests,
        "diffusion_samples": int(diffusion_samples),
        "predict_affinity": bool(predict_affinity),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_portable_pred_and_pose(
    base_root: Path,
    stem: str,
    entry: Mapping[str, Any],
) -> tuple[Path, Path] | None:
    raw_pose = str(entry.get("pose_path", ""))
    raw_pred = str(entry.get("prediction_dir", ""))
    if raw_pose:
        abs_pose = Path(raw_pose)
        if abs_pose.is_file():
            pred_dir = Path(raw_pred) if raw_pred else abs_pose.parent
            return pred_dir, abs_pose
    rel_pred_dir = base_root / "predictions" / stem
    if not rel_pred_dir.is_dir():
        return None
    if raw_pose:
        candidate = rel_pred_dir / Path(raw_pose).name
        if candidate.is_file():
            return rel_pred_dir, candidate
    cifs = sorted(rel_pred_dir.glob("*.cif"))
    return (rel_pred_dir, cifs[0]) if cifs else None


def _load_completed_checkpoint(
    checkpoint_path: Path,
    *,
    tool_id: str,
    seed: int,
    input_fingerprint: str,
) -> dict[str, dict[str, Any]]:
    if not checkpoint_path.is_file():
        return {}
    try:
        raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, Mapping):
        return {}
    expected = (tool_id, seed, input_fingerprint)
    if (raw.get("tool_id"), raw.get("seed"), raw.get("input_fingerprint")) != expected:
        return {}
    entries = raw.get("completed", {})
    if not isinstance(entries, Mapping):
        return {}
    restored: dict[str, dict[str, Any]] = {}
    for stem, entry in entries.items():
        if not isinstance(entry, Mapping) or entry.get("status") != "ok":
            continue
        resolved = _resolve_portable_pred_and_pose(checkpoint_path.parent, str(stem), entry)
        if resolved is None:
            continue
        copied = dict(entry)
        copied["prediction_dir"] = str(resolved[0])
        copied["pose_path"] = str(resolved[1])
        restored[str(stem)] = copied
    return restored


def _collect_sorted_isomer_tasks(
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for mol in sorted(molecules, key=lambda item: item.inchikey_27):
        iso_entry = isomers_by_key.get(mol.inchikey_27, {})
        iso_smiles = list(iso_entry.get("isomer_smiles") or [mol.standardized_smiles])
        for idx, smi in enumerate(iso_smiles):
            tasks.append({
                "ikey": mol.inchikey_27,
                "idx": idx,
                "stem": _boltz_isomer_stem(mol.inchikey_27, idx),
                "smi": smi,
            })
    return tasks


def _build_boltz_predict_cmd(
    exe: str,
    input_dir: Path,
    out_dir: Path,
    *,
    seed: int,
    diffusion_samples: int,
    use_msa_server: bool,
    write_full_pae: bool,
) -> list[str]:
    cmd = [
        exe, "predict", str(input_dir), "--out_dir", str(out_dir),
        "--seed", str(seed), "--diffusion_samples", str(diffusion_samples),
    ]
    if use_msa_server:
        cmd.append("--use_msa_server")
    if write_full_pae:
        cmd.append("--write_full_pae")
    return cmd


def _locate_stem_prediction_dir(out_root: Path, stem: str) -> Path | None:
    direct = (out_root / stem, out_root / "predictions" / stem)
    for candidate in direct:
        if candidate.is_dir():
            return candidate
    for pattern in (
        f"boltz_results_*/predictions/{stem}",
        f"chunk_*_out/boltz_results_*/predictions/{stem}",
    ):
        hits = sorted(p for p in out_root.glob(pattern) if p.is_dir())
        if hits:
            return hits[0]
    return None


def _index_checkpoint_predictions(predictions_root: Path) -> dict[str, tuple[Path, float]]:
    ckpt_path = predictions_root / "checkpoint.json"
    if not ckpt_path.is_file():
        return {}
    raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
    completed = raw.get("completed", {}) if isinstance(raw, Mapping) else {}
    indexed: dict[str, tuple[Path, float]] = {}
    for stem, entry in completed.items():
        if not isinstance(entry, Mapping) or entry.get("status") != "ok":
            continue
        resolved = _resolve_portable_pred_and_pose(predictions_root, str(stem), entry)
        if resolved is not None and resolved[0].is_dir():
            indexed[str(stem)] = (resolved[0], float(entry.get("runtime_sec", 0.0)))
    return indexed


def _index_prediction_dirs(predictions_root: Path) -> dict[str, tuple[Path, float]]:
    indexed = _index_checkpoint_predictions(predictions_root)
    patterns = (
        "predictions/*",
        "boltz_results_*/predictions/*",
        "chunk_*_out/boltz_results_*/predictions/*",
    )
    for pattern in patterns:
        for candidate in sorted(predictions_root.glob(pattern)):
            if candidate.is_dir() and candidate.name not in indexed:
                indexed[candidate.name] = (candidate, 0.0)
    for candidate in sorted(predictions_root.iterdir()) if predictions_root.is_dir() else ():
        if candidate.is_dir() and candidate.name not in indexed and any(candidate.glob("*.cif")):
            indexed[candidate.name] = (candidate, 0.0)
    return indexed


def _failed_batch_outcomes(
    chunk: Sequence[Mapping[str, Any]],
    error_code: str,
    per_item_sec: float,
) -> dict[str, dict[str, Any]]:
    return {
        str(item["stem"]): {
            "status": "failed",
            "error_code": error_code,
            "runtime_sec": per_item_sec,
            "isomer_index": int(item["idx"]),
        }
        for item in chunk
    }


def _archive_prediction_dir(src_dir: Path, permanent_root: Path, stem: str) -> Path:
    permanent_root.mkdir(parents=True, exist_ok=True)
    dest_dir = permanent_root / stem
    if src_dir.resolve() == dest_dir.resolve():
        return dest_dir
    tmp_dir = permanent_root / f"{stem}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(src_dir, tmp_dir)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    tmp_dir.replace(dest_dir)
    return dest_dir


def _parse_stem_output(
    out_root: Path,
    permanent_root: Path,
    stem: str,
    idx: int,
    chain_ids: Sequence[str],
    predict_affinity: bool,
    elapsed: float,
) -> dict[str, Any]:
    pred_dir = _locate_stem_prediction_dir(out_root, stem)
    if pred_dir is None:
        return {
            "status": "failed",
            "error_code": "cofolding_failed",
            "runtime_sec": elapsed,
            "isomer_index": idx,
        }
    parsed = _parse_boltz_outputs(pred_dir, chain_ids, predict_affinity, elapsed)
    parsed["isomer_index"] = idx
    if parsed["status"] == "ok":
        rel_pose = Path(str(parsed["pose_path"])).relative_to(pred_dir)
        archived_dir = _archive_prediction_dir(pred_dir, permanent_root, stem)
        parsed["prediction_dir"] = str(archived_dir)
        parsed["pose_path"] = str(archived_dir / rel_pose)
    return parsed


def _prepare_chunk_inputs(
    batch_dir: Path,
    chunk_out: Path,
    chunk: Sequence[Mapping[str, Any]],
    *,
    chain_sequences: Mapping[str, str],
    ions: Mapping[str, int],
    msa_by_chain: Mapping[str, Path],
    predict_affinity: bool,
) -> None:
    for target in (batch_dir, chunk_out):
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
    for item in chunk:
        _write_boltz_input_yaml(
            batch_dir / f"{item['stem']}.yaml",
            chain_sequences=chain_sequences,
            ligand_smiles=str(item["smi"]),
            ions=ions,
            msa_by_chain=msa_by_chain,
            predict_affinity=predict_affinity,
        )


_CUDA_OOM_MARKERS: tuple[str, ...] = (
    "cuda out of memory",
    "outofmemoryerror",
    "cudnn_status_alloc_failed",
    "cublas_status_alloc_failed",
)


def _build_boltz_subprocess_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    raw_conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
    items = [entry.strip() for entry in raw_conf.split(",") if entry.strip()]
    has_expandable = any(
        entry.split(":", 1)[0].strip().lower() == "expandable_segments" for entry in items
    )
    if not has_expandable:
        items.append("expandable_segments:True")
    env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(items)
    return env


def _is_cuda_oom_output(stdout: str | None, stderr: str | None) -> bool:
    combined = f"{stdout or ''}\n{stderr or ''}".lower()
    return any(marker in combined for marker in _CUDA_OOM_MARKERS)


def _resolve_required_ions(kwargs: Mapping[str, Any]) -> dict[str, int]:
    if "ions" not in kwargs or kwargs["ions"] is None:
        raise ValueError(
            "Boltz2Adapter requires an explicit ions mapping "
            "(pass {} only for ion-free targets)."
        )
    raw_ions = kwargs["ions"]
    if not isinstance(raw_ions, Mapping):
        raise ValueError("Boltz2Adapter ions argument must be a mapping of CCD code to count.")
    return {str(code): int(count) for code, count in raw_ions.items()}


def _run_boltz_batch_chunk(
    exe: str,
    scratch: Path,
    chunk_idx: int,
    chunk: Sequence[Mapping[str, Any]],
    *,
    chain_sequences: Mapping[str, str],
    ions: Mapping[str, int],
    msa_by_chain: Mapping[str, Path],
    predict_affinity: bool,
    seed: int,
    diffusion_samples: int,
    write_full_pae: bool,
    timeout_sec: float,
) -> dict[str, dict[str, Any]]:
    batch_dir = scratch / f"batch_{chunk_idx:04d}"
    chunk_out = scratch / f"chunk_{chunk_idx:04d}_out"
    try:
        _prepare_chunk_inputs(
            batch_dir, chunk_out, chunk,
            chain_sequences=chain_sequences, ions=ions,
            msa_by_chain=msa_by_chain, predict_affinity=predict_affinity,
        )
        cmd = _build_boltz_predict_cmd(
            exe, batch_dir, chunk_out, seed=seed,
            diffusion_samples=diffusion_samples,
            use_msa_server=not bool(msa_by_chain), write_full_pae=write_full_pae,
        )
        chunk_timeout = timeout_sec * max(1, math.ceil(len(chunk) / 2))
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=chunk_timeout,
                check=False, env=_build_boltz_subprocess_env(),
            )
        except subprocess.TimeoutExpired:
            return _failed_batch_outcomes(
                chunk, "timeout", (time.perf_counter() - t0) / max(1, len(chunk))
            )
        per_item = (time.perf_counter() - t0) / max(1, len(chunk))
        if proc.returncode != 0:
            err = "cuda_oom" if _is_cuda_oom_output(proc.stdout, proc.stderr) else (
                "cofolding_failed"
            )
            return _failed_batch_outcomes(chunk, err, per_item)
        ordered_chains = sorted(chain_sequences)
        permanent_root = scratch / "predictions"
        return {
            str(item["stem"]): _parse_stem_output(
                chunk_out, permanent_root, str(item["stem"]), int(item["idx"]),
                ordered_chains, predict_affinity, per_item,
            )
            for item in chunk
        }
    finally:
        shutil.rmtree(batch_dir, ignore_errors=True)
        shutil.rmtree(chunk_out, ignore_errors=True)


def _assemble_boltz_rows(
    adapter: ToolAdapter,
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    outcomes_by_stem: Mapping[str, Mapping[str, Any]],
    poses_dir: Path,
) -> list[ToolScoreRow]:
    rows: list[ToolScoreRow] = []
    for mol in molecules:
        iso_entry = isomers_by_key.get(mol.inchikey_27, {})
        iso_smiles = list(iso_entry.get("isomer_smiles") or [mol.standardized_smiles])
        n_enum = int(iso_entry.get("n_isomers_kept", len(iso_smiles)))
        is_trunc = bool(iso_entry.get("is_truncated", False))
        by_idx: dict[int, Mapping[str, Any]] = {}
        outcomes: list[Mapping[str, Any]] = []
        for idx in range(len(iso_smiles)):
            stem = _boltz_isomer_stem(mol.inchikey_27, idx)
            entry = outcomes_by_stem.get(stem, {
                "status": "failed", "error_code": "cofolding_failed",
                "runtime_sec": 0.0, "isomer_index": idx,
            })
            by_idx[idx] = entry
            outcomes.append(entry)
        agg = aggregate_isomer_outcomes(
            outcomes, score_direction=adapter.score_direction,
            n_isomers_enumerated=n_enum, is_truncated=is_trunc,
        )
        if agg["status"] != "ok":
            rows.append(adapter.build_failed_row(
                mol, error_code=str(agg["error_code"]), n_enumerated=n_enum,
                is_truncated=is_trunc, runtime_sec=float(agg["runtime_sec"]),
            ))
            continue
        win_idx = int(agg["winning_isomer_index"] or 0)
        ok_pose, extras = _finalize_boltz_winner(
            poses_dir, mol.inchikey_27, by_idx[win_idx], iso_smiles[win_idx]
        )
        if not ok_pose:
            rows.append(adapter.build_failed_row(
                mol, error_code="invalid_output", n_enumerated=n_enum,
                is_truncated=is_trunc, runtime_sec=float(agg["runtime_sec"]),
            ))
            continue
        rows.append(ToolScoreRow(
            inchikey_27=mol.inchikey_27, status="ok", primary_score=agg["primary_score"],
            mean_score=agg["mean_score"], n_isomers_enumerated=n_enum,
            n_isomers_succeeded=int(agg["n_isomers_succeeded"]), is_truncated=is_trunc,
            runtime_sec=float(agg["runtime_sec"]), error_code="", extra_metrics=extras,
        ))
    return rows


def export_boltz2_conf_from_aff_predictions(
    *,
    task_id: str,
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    aff_predictions_root: Path,
    output_bundle_dir: Path,
    conf_config: Mapping[str, Any],
    receptor_dir: Path | None = None,
    chain_sequences: Mapping[str, str] | None = None,
    write_bundle: bool = True,
) -> AdapterRunResult:
    """Build an independent boltz2_conf bundle from completed boltz2_aff predictions."""
    extra_kw: dict[str, Any] = {"chain_sequences": chain_sequences} if chain_sequences else {}
    seqs = _load_chain_sequences(receptor_dir, extra_kw)
    ordered_chains = sorted(seqs)
    pred_index = _index_prediction_dirs(aff_predictions_root)
    outcomes_by_stem: dict[str, dict[str, Any]] = {}
    for item in _collect_sorted_isomer_tasks(molecules, isomers_by_key):
        stem = str(item["stem"])
        idx = int(item["idx"])
        hit = pred_index.get(stem)
        if hit is None:
            outcomes_by_stem[stem] = {
                "status": "failed", "error_code": "cofolding_failed",
                "runtime_sec": 0.0, "isomer_index": idx,
            }
            continue
        pred_dir, elapsed = hit
        parsed = _parse_boltz_outputs(pred_dir, ordered_chains, False, elapsed)
        parsed["isomer_index"] = idx
        outcomes_by_stem[stem] = parsed
    poses_dir = output_bundle_dir / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    conf_adapter = Boltz2Adapter("boltz2_conf", conf_config)
    rows = _assemble_boltz_rows(
        conf_adapter, molecules, isomers_by_key, outcomes_by_stem, poses_dir
    )
    if write_bundle:
        write_tool_output_bundle(
            output_bundle_dir, task_id=task_id, tool_id="boltz2_conf", rows=rows,
            pose_format=conf_adapter.pose_format,
            require_primary_score=conf_adapter.require_primary_score,
            tool_version="boltz2",
        )
    return AdapterRunResult(
        task_id=task_id, tool_id="boltz2_conf", tool_version="boltz2", rows=rows,
        pose_format=conf_adapter.pose_format,
        require_primary_score=conf_adapter.require_primary_score,
        diagnostics={
            "shared_trunk_source": str(aff_predictions_root),
            "derived_from_aff_predictions": True,
            "incremental_gpu_runtime_sec": 0.0,
        },
    )


def _prepare_boltz_runtime(
    tool_id: str,
    config: Mapping[str, Any],
    output_bundle_dir: Path,
    receptor_dir: Path | None,
    work_dir: Path | None,
    kwargs: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, Path], Path, Path, Path, bool, int, float]:
    seqs = _load_chain_sequences(receptor_dir, kwargs)
    msa_dir = (receptor_dir / "msa") if receptor_dir else None
    has_msa = bool(msa_dir and msa_dir.is_dir())
    msa_map = resolve_chain_msa_paths(msa_dir, sorted(seqs)) if (has_msa and msa_dir) else {}
    poses_dir = output_bundle_dir / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)
    scratch = (work_dir or output_bundle_dir / "_scratch") / tool_id
    scratch.mkdir(parents=True, exist_ok=True)
    pred_aff = tool_id == "boltz2_aff"
    raw_bs = kwargs.get("batch_size") or config.get("batch_size", 5 if pred_aff else 10)
    batch_size = max(1, int(raw_bs))
    ckpt_override = kwargs.get("checkpoint_path")
    ckpt_path = Path(ckpt_override) if ckpt_override else (scratch / "checkpoint.json")
    runtime_cfg = kwargs.get("runtime_cfg") or {}
    timeout_sec = float(
        kwargs.get("timeout_sec") or runtime_cfg.get("cofolding_subprocess_timeout_sec", 600.0)
    )
    return seqs, msa_map, poses_dir, scratch, ckpt_path, pred_aff, batch_size, timeout_sec


def _run_chunk_with_oom_fallback(
    exe: str,
    scratch: Path,
    chunk_idx: int,
    chunk: Sequence[Mapping[str, Any]],
    *,
    chain_sequences: Mapping[str, str],
    ions: Mapping[str, int],
    msa_by_chain: Mapping[str, Path],
    predict_affinity: bool,
    seed: int,
    diffusion_samples: int,
    write_full_pae: bool,
    timeout_sec: float,
) -> dict[str, dict[str, Any]]:
    chunk_out = _run_boltz_batch_chunk(
        exe, scratch, chunk_idx, chunk,
        chain_sequences=chain_sequences, ions=ions, msa_by_chain=msa_by_chain,
        predict_affinity=predict_affinity, seed=seed,
        diffusion_samples=diffusion_samples, write_full_pae=write_full_pae,
        timeout_sec=timeout_sec,
    )
    has_oom = any(entry.get("error_code") == "cuda_oom" for entry in chunk_out.values())
    if len(chunk) <= 1 or not has_oom:
        return chunk_out
    retried: dict[str, dict[str, Any]] = {}
    for item in chunk:
        retried.update(
            _run_boltz_batch_chunk(
                exe, scratch, chunk_idx, [item],
                chain_sequences=chain_sequences, ions=ions, msa_by_chain=msa_by_chain,
                predict_affinity=predict_affinity, seed=seed,
                diffusion_samples=diffusion_samples, write_full_pae=write_full_pae,
                timeout_sec=timeout_sec,
            )
        )
    return retried


class Boltz2Adapter(ToolAdapter):
    """Adapter for Boltz-2 structure confidence (conf) and affinity head (aff)."""

    def _run_batched_with_checkpoint(
        self,
        exe: str,
        scratch: Path,
        checkpoint_path: Path,
        tasks: Sequence[Mapping[str, Any]],
        *,
        task_id: str,
        chain_sequences: Mapping[str, str],
        ions: Mapping[str, int],
        msa_by_chain: Mapping[str, Path],
        predict_affinity: bool,
        batch_size: int,
        seed: int,
        timeout_sec: float,
    ) -> tuple[dict[str, dict[str, Any]], int, int, str]:
        diffusion_samples = int(self.config.get("diffusion_samples", 1))
        write_full_pae = bool(self.config.get("write_full_pae", False))
        input_fp = compute_boltz_input_fingerprint(
            task_id=task_id, tool_id=self.tool_id, seed=seed,
            chain_sequences=chain_sequences, ions=ions, msa_by_chain=msa_by_chain,
            diffusion_samples=diffusion_samples, predict_affinity=predict_affinity,
        )
        completed = _load_completed_checkpoint(
            checkpoint_path, tool_id=self.tool_id, seed=seed, input_fingerprint=input_fp
        )
        outcomes: dict[str, dict[str, Any]] = dict(completed)
        pending = [item for item in tasks if str(item["stem"]) not in completed]
        resumed_count = len(tasks) - len(pending)
        for start in range(0, len(pending), batch_size):
            chunk_idx = start // batch_size
            chunk_out = _run_chunk_with_oom_fallback(
                exe, scratch, chunk_idx, pending[start:start + batch_size],
                chain_sequences=chain_sequences, ions=ions, msa_by_chain=msa_by_chain,
                predict_affinity=predict_affinity, seed=seed,
                diffusion_samples=diffusion_samples, write_full_pae=write_full_pae,
                timeout_sec=timeout_sec,
            )
            outcomes.update(chunk_out)
            for stem, entry in chunk_out.items():
                if entry.get("status") == "ok":
                    completed[stem] = entry
            _write_json_atomic(
                checkpoint_path,
                {
                    "task_id": task_id,
                    "tool_id": self.tool_id,
                    "seed": seed,
                    "input_fingerprint": input_fp,
                    "completed": completed,
                },
            )
        return outcomes, resumed_count, len(pending), input_fp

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
        shared_aff_dir = kwargs.get("shared_aff_predictions_dir")
        if self.tool_id == "boltz2_conf" and shared_aff_dir is not None:
            return export_boltz2_conf_from_aff_predictions(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                aff_predictions_root=Path(shared_aff_dir), output_bundle_dir=output_bundle_dir,
                conf_config=self.config, receptor_dir=receptor_dir,
                chain_sequences=kwargs.get("chain_sequences"), write_bundle=False,
            )
        ions = _resolve_required_ions(kwargs)
        exe = shutil.which("boltz")
        if exe is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", diagnostics={"binary": "boltz"},
            )
        seqs, msa_map, poses_dir, scratch, ckpt_path, pred_aff, batch_size, timeout_sec = (
            _prepare_boltz_runtime(
                self.tool_id, self.config, output_bundle_dir, receptor_dir, work_dir, kwargs
            )
        )
        tasks = _collect_sorted_isomer_tasks(molecules, isomers_by_key)
        outcomes, resumed, executed, input_fp = self._run_batched_with_checkpoint(
            exe, scratch, ckpt_path, tasks, task_id=task_id, chain_sequences=seqs,
            ions=ions, msa_by_chain=msa_map,
            predict_affinity=pred_aff, batch_size=batch_size, seed=seed,
            timeout_sec=timeout_sec,
        )
        rows = _assemble_boltz_rows(self, molecules, isomers_by_key, outcomes, poses_dir)
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="boltz2",
            rows=rows, pose_format=self.pose_format,
            require_primary_score=self.require_primary_score,
            diagnostics={
                "msa_chains_cached": sorted(msa_map), "batch_size": batch_size,
                "resumed_isomers": resumed, "executed_isomers": executed,
                "checkpoint_path": str(ckpt_path), "input_fingerprint": input_fp,
            },
        )
