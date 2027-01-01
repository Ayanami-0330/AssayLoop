"""Adapters for Uni-Dock (Vina), GNINA 1.3, Vina 1.2 (AD4/AD4Zn), and MetalProGNet.

All chemistry, docking, and ML imports stay inside functions so lightweight local Windows
environments import this module cleanly.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop.tools.adapters.base import AdapterRunResult, ToolAdapter
from assayloop.tools.sanitizer import strip_sdf_header
from assayloop.tools.schema import LabelFreeMolecule, ToolScoreRow
from assayloop.tools.stereo import aggregate_isomer_outcomes

_VINA_REMARK_RE = re.compile(r"REMARK VINA RESULT:\s+(-?\d+(?:\.\d+)?)")


def _load_box(receptor_dir: Path | None) -> dict[str, float]:
    if receptor_dir is None:
        raise ValueError("receptor_dir is required for rigid docking adapters.")
    box_path = receptor_dir / "docking_box.json"
    if not box_path.is_file():
        raise FileNotFoundError(f"Missing docking_box.json in {receptor_dir}")
    return dict(json.loads(box_path.read_text(encoding="utf-8")))


def _prepare_ligand_3d_sdf(smiles: str, out_sdf: Path, seed: int) -> bool:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        return False
    writer = Chem.SDWriter(str(out_sdf))
    writer.write(mol_h)
    writer.close()
    return out_sdf.is_file()


def _resolve_timeouts(kwargs: Mapping[str, Any]) -> tuple[float, float]:
    runtime_cfg = kwargs.get("runtime_cfg") or {}
    prep_timeout = float(
        kwargs.get("prep_timeout_sec") or runtime_cfg.get("prep_timeout_sec", 120.0)
    )
    fast_timeout = float(
        kwargs.get("timeout_sec") or runtime_cfg.get("fast_subprocess_timeout_sec", 180.0)
    )
    return prep_timeout, fast_timeout


def _convert_sdf_to_pdbqt(
    in_sdf: Path,
    out_pdbqt: Path,
    *,
    prep_timeout_sec: float = 120.0,
) -> bool:
    try:
        from meeko import MoleculePreparation
        from meeko import PDBQTWriterLegacy
        from rdkit import Chem

        mol = next((m for m in Chem.SDMolSupplier(str(in_sdf), removeHs=False) if m), None)
        if mol is None:
            return False
        setup = MoleculePreparation(rigid_macrocycles=True).prepare(mol)[0]
        pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setup)
        if not is_ok:
            return False
        out_pdbqt.write_text(pdbqt_str, encoding="utf-8")
        return True
    except ImportError:
        obabel = shutil.which("obabel")
        if obabel is None:
            return False
        try:
            subprocess.run(
                [obabel, "-isdf", str(in_sdf), "-opdbqt", "-O", str(out_pdbqt)],
                timeout=prep_timeout_sec, check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        return out_pdbqt.is_file()


def _parse_vina_pdbqt_score(pdbqt_path: Path) -> float | None:
    match = _VINA_REMARK_RE.search(pdbqt_path.read_text(encoding="utf-8", errors="replace"))
    return float(match.group(1)) if match else None


def _convert_pose_to_sanitized_sdf(
    src_pose: Path,
    dest_sdf: Path,
    inchikey_27: str,
    *,
    prep_timeout_sec: float = 120.0,
) -> bool:
    if not src_pose.is_file():
        return False
    if src_pose.suffix.lower() == ".sdf":
        dest_sdf.write_text(
            strip_sdf_header(src_pose.read_text(encoding="utf-8", errors="replace"), inchikey_27),
            encoding="utf-8",
        )
        return True
    obabel = shutil.which("obabel")
    if obabel is None:
        return False
    tmp_sdf = dest_sdf.with_suffix(".tmp.sdf")
    try:
        subprocess.run(
            [obabel, "-ipdbqt", str(src_pose), "-osdf", "-O", str(tmp_sdf), "-m"],
            capture_output=True, timeout=prep_timeout_sec, check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    first = next(iter(sorted(tmp_sdf.parent.glob(f"{tmp_sdf.stem}*.sdf"))), tmp_sdf)
    if not first.is_file():
        return False
    dest_sdf.write_text(
        strip_sdf_header(first.read_text(encoding="utf-8", errors="replace"), inchikey_27),
        encoding="utf-8",
    )
    for leftover in tmp_sdf.parent.glob(f"{tmp_sdf.stem}*.sdf"):
        leftover.unlink(missing_ok=True)
    return True


def _parse_gnina_sdf_props(sdf_path: Path) -> dict[str, float | None]:
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        return {"minimized_affinity": None, "cnn_score": None, "cnn_affinity": None}
    props = mol.GetPropsAsDict()
    return {
        "minimized_affinity": (
            float(props["minimizedAffinity"])
            if props.get("minimizedAffinity") is not None
            else None
        ),
        "cnn_score": float(props["CNNscore"]) if props.get("CNNscore") is not None else None,
        "cnn_affinity": (
            float(props["CNNaffinity"]) if props.get("CNNaffinity") is not None else None
        ),
    }


def _box_cli_args(box: Mapping[str, float]) -> list[str]:
    return [
        "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]),
        "--center_z", str(box["center_z"]), "--size_x", str(box["size_x"]),
        "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
    ]


def _fail_outcome(error_code: str, t0: float) -> dict[str, Any]:
    return {"status": "failed", "error_code": error_code, "runtime_sec": time.perf_counter() - t0}


def _build_unidock_vina_cmd(
    exe: str,
    receptor_pdbqt: Path,
    box: Mapping[str, float],
    lig_pdbqts: Sequence[Path],
    out_dir: Path,
    *,
    search_mode: str,
    exhaustiveness: int,
    num_modes: int,
    seed: int,
) -> list[str]:
    cmd = [
        exe, "--receptor", str(receptor_pdbqt),
        "--gpu_batch", *[str(p) for p in lig_pdbqts],
        *_box_cli_args(box), "--scoring", "vina",
    ]
    if search_mode:
        cmd.extend(["--search_mode", search_mode])
    else:
        cmd.extend(["--exhaustiveness", str(int(exhaustiveness))])
    cmd.extend(["--num_modes", str(int(num_modes)), "--seed", str(seed), "--dir", str(out_dir)])
    return cmd


def _prepare_unidock_isomers(
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    scratch: Path,
    *,
    seed: int,
    prep_timeout_sec: float,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    prepared: list[dict[str, Any]] = []
    outcomes: dict[str, list[dict[str, Any]]] = {}
    for mol in molecules:
        iso_entry = isomers_by_key.get(mol.inchikey_27, {})
        iso_smiles = list(iso_entry.get("isomer_smiles") or [mol.standardized_smiles])
        outcomes[mol.inchikey_27] = []
        for idx, smi in enumerate(iso_smiles):
            t0 = time.perf_counter()
            lig_sdf = scratch / f"{mol.inchikey_27}_{idx}.sdf"
            lig_pdbqt = scratch / f"{mol.inchikey_27}_{idx}.pdbqt"
            ok_sdf = _prepare_ligand_3d_sdf(smi, lig_sdf, seed + idx)
            ok_pqt = ok_sdf and _convert_sdf_to_pdbqt(
                lig_sdf, lig_pdbqt, prep_timeout_sec=prep_timeout_sec
            )
            dt = time.perf_counter() - t0
            if not ok_pqt:
                failed = _fail_outcome("prep_failed", t0)
                failed["runtime_sec"] = dt
                failed["isomer_index"] = idx
                outcomes[mol.inchikey_27].append(failed)
                continue
            prepared.append({
                "ikey": mol.inchikey_27,
                "idx": idx,
                "smi": smi,
                "pdbqt": lig_pdbqt,
                "prep_sec": dt,
            })
    return prepared, outcomes


def _record_unidock_chunk_result(
    chunk: Sequence[Mapping[str, Any]],
    returncode: int,
    scratch: Path,
    gpu_sec_per_item: float,
    outcomes: dict[str, list[dict[str, Any]]],
    positive_scores: list[dict[str, Any]],
) -> None:
    for item in chunk:
        ikey = str(item["ikey"])
        idx = int(item["idx"])
        total_sec = float(item["prep_sec"]) + gpu_sec_per_item
        out_pdbqt = scratch / f"{Path(item['pdbqt']).stem}_out.pdbqt"
        if returncode != 0 or not out_pdbqt.is_file():
            outcomes[ikey].append({
                "status": "failed", "error_code": "docking_failed",
                "runtime_sec": total_sec, "isomer_index": idx,
            })
            continue
        score = _parse_vina_pdbqt_score(out_pdbqt)
        if score is None or not math.isfinite(score):
            outcomes[ikey].append({
                "status": "failed", "error_code": "invalid_output",
                "runtime_sec": total_sec, "isomer_index": idx,
            })
            continue
        if score > 0.0:
            positive_scores.append({"inchikey_27": ikey, "isomer_index": idx, "score": score})
        outcomes[ikey].append({
            "status": "ok", "error_code": "", "score": score,
            "pose_path": str(out_pdbqt), "runtime_sec": total_sec, "isomer_index": idx,
        })


def _run_unidock_batch_chunk(
    exe: str,
    rec_pdbqt: Path,
    box: Mapping[str, float],
    chunk: Sequence[Mapping[str, Any]],
    scratch: Path,
    *,
    search_mode: str,
    exhaustiveness: int,
    num_modes: int,
    seed: int,
    fast_timeout_sec: float,
    outcomes: dict[str, list[dict[str, Any]]],
    positive_scores: list[dict[str, Any]],
) -> None:
    cmd = _build_unidock_vina_cmd(
        exe, rec_pdbqt, box, [Path(item["pdbqt"]) for item in chunk], scratch,
        search_mode=search_mode, exhaustiveness=exhaustiveness,
        num_modes=num_modes, seed=seed,
    )
    batch_timeout = fast_timeout_sec * max(1, math.ceil(len(chunk) / 10))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=batch_timeout, check=False
        )
    except subprocess.TimeoutExpired:
        per_item = (time.perf_counter() - t0) / max(1, len(chunk))
        for item in chunk:
            outcomes[str(item["ikey"])].append({
                "status": "failed", "error_code": "timeout",
                "runtime_sec": float(item["prep_sec"]) + per_item,
                "isomer_index": int(item["idx"]),
            })
        return
    per_item = (time.perf_counter() - t0) / max(1, len(chunk))
    _record_unidock_chunk_result(
        chunk, proc.returncode, scratch, per_item, outcomes, positive_scores
    )


def _assemble_unidock_rows(
    adapter: ToolAdapter,
    molecules: Sequence[LabelFreeMolecule],
    isomers_by_key: Mapping[str, Mapping[str, Any]],
    outcomes_by_key: Mapping[str, list[dict[str, Any]]],
    poses_dir: Path,
    prep_timeout_sec: float,
) -> list[ToolScoreRow]:
    rows: list[ToolScoreRow] = []
    for mol in molecules:
        iso_entry = isomers_by_key.get(mol.inchikey_27, {})
        iso_smiles = list(iso_entry.get("isomer_smiles") or [mol.standardized_smiles])
        n_enum = int(iso_entry.get("n_isomers_kept", len(iso_smiles)))
        is_trunc = bool(iso_entry.get("is_truncated", False))
        outcomes = outcomes_by_key.get(mol.inchikey_27, [])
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
        pose_ok = _convert_pose_to_sanitized_sdf(
            Path(str(agg["winning_pose_path"])), poses_dir / f"{mol.inchikey_27}.sdf",
            mol.inchikey_27, prep_timeout_sec=prep_timeout_sec,
        )
        if not pose_ok:
            rows.append(adapter.build_failed_row(
                mol, error_code="invalid_output", n_enumerated=n_enum,
                is_truncated=is_trunc, runtime_sec=float(agg["runtime_sec"]),
            ))
            continue
        score = agg["primary_score"]
        rows.append(ToolScoreRow(
            inchikey_27=mol.inchikey_27, status="ok", primary_score=score,
            mean_score=agg["mean_score"], n_isomers_enumerated=n_enum,
            n_isomers_succeeded=int(agg["n_isomers_succeeded"]), is_truncated=is_trunc,
            runtime_sec=float(agg["runtime_sec"]), error_code="",
            extra_metrics={"positive_energy_flag": bool(score is not None and score > 0.0)},
        ))
    return rows


class UniDockVinaAdapter(ToolAdapter):
    """GPU-batched AutoDock Vina scoring via Uni-Dock with rigid-macrocycle meeko PDBQT prep."""

    def run_molecules(
        self, *, task_id: str, molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]], output_bundle_dir: Path,
        receptor_dir: Path | None = None, seed: int = 42,
        work_dir: Path | None = None, **kwargs: Any,
    ) -> AdapterRunResult:
        exe = shutil.which("unidock")
        if exe is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", diagnostics={"binary": "unidock"},
            )
        rec_pdbqt = (receptor_dir / "receptor_clean.pdbqt") if receptor_dir else None
        if rec_pdbqt is None or not rec_pdbqt.is_file():
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="prep_failed", tool_version="unidock_vina",
            )
        prep_timeout, fast_timeout = _resolve_timeouts(kwargs)
        box = _load_box(receptor_dir)
        poses_dir = output_bundle_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        scratch = (work_dir or output_bundle_dir / "_scratch") / self.tool_id
        scratch.mkdir(parents=True, exist_ok=True)
        prepared, outcomes = _prepare_unidock_isomers(
            molecules, isomers_by_key, scratch, seed=seed, prep_timeout_sec=prep_timeout
        )
        search_mode = str(self.config.get("search_mode", "")).strip()
        chunk_size = max(1, int(self.config.get("gpu_batch_chunk_size", 150)))
        exhaustiveness = int(self.config.get("exhaustiveness", 8))
        num_modes = int(self.config.get("num_modes", 1))
        positive_scores: list[dict[str, Any]] = []
        for start in range(0, len(prepared), chunk_size):
            _run_unidock_batch_chunk(
                exe, rec_pdbqt, box, prepared[start:start + chunk_size], scratch,
                search_mode=search_mode, exhaustiveness=exhaustiveness,
                num_modes=num_modes, seed=seed, fast_timeout_sec=fast_timeout,
                outcomes=outcomes, positive_scores=positive_scores,
            )
        rows = _assemble_unidock_rows(
            self, molecules, isomers_by_key, outcomes, poses_dir, prep_timeout
        )
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="unidock_vina", rows=rows,
            pose_format=self.pose_format, require_primary_score=self.require_primary_score,
            diagnostics={
                "search_mode": search_mode or "explicit_exhaustiveness",
                "chunk_size": chunk_size,
                "positive_energy_count": len(positive_scores),
                "positive_energy_scores": positive_scores,
            },
        )


def _resolve_gnina_receptor(receptor_dir: Path | None) -> Path | None:
    if receptor_dir is None:
        return None
    prot_pdb = receptor_dir / "receptor_protonated.pdb"
    if prot_pdb.is_file():
        return prot_pdb
    pdbqt = receptor_dir / "receptor_clean.pdbqt"
    return pdbqt if pdbqt.is_file() else None


class GninaAdapter(ToolAdapter):
    """GNINA 1.3 running independent docking search plus 3D CNN affinity scoring."""

    def _run_one(
        self, exe: str, receptor_path: Path, box: Mapping[str, float],
        scratch: Path, ikey: str, smi: str, idx: int, seed: int,
        *, fast_timeout_sec: float = 180.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        lig_sdf, out_sdf = scratch / f"{ikey}_{idx}.sdf", scratch / f"{ikey}_{idx}_gnina.sdf"
        if not _prepare_ligand_3d_sdf(smi, lig_sdf, seed + idx):
            return _fail_outcome("prep_failed", t0)
        cmd = [
            exe, "--receptor", str(receptor_path), "--ligand", str(lig_sdf), "--out", str(out_sdf),
            *_box_cli_args(box),
            "--exhaustiveness", str(int(self.config.get("exhaustiveness", 8))),
            "--num_modes", str(int(self.config.get("num_modes", 1))), "--seed", str(seed),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=fast_timeout_sec, check=False
            )
        except subprocess.TimeoutExpired:
            return _fail_outcome("timeout", t0)
        if proc.returncode != 0 or not out_sdf.is_file():
            return _fail_outcome("docking_failed", t0)
        parsed = _parse_gnina_sdf_props(out_sdf)
        return {
            "status": "ok" if parsed["cnn_affinity"] is not None else "failed",
            "error_code": "" if parsed["cnn_affinity"] is not None else "invalid_output",
            "score": parsed["cnn_affinity"], "pose_path": str(out_sdf),
            "runtime_sec": time.perf_counter() - t0,
            "extra_metrics": {
                "cnn_score": parsed["cnn_score"], "cnn_affinity": parsed["cnn_affinity"],
                "vina_minimized_affinity": parsed["minimized_affinity"],
            },
        }

    def run_molecules(
        self, *, task_id: str, molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]], output_bundle_dir: Path,
        receptor_dir: Path | None = None, seed: int = 42,
        work_dir: Path | None = None, **kwargs: Any,
    ) -> AdapterRunResult:
        exe = shutil.which("gnina")
        if exe is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", diagnostics={"binary": "gnina"},
            )
        rec_path = _resolve_gnina_receptor(receptor_dir)
        if rec_path is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="prep_failed", tool_version="gnina_1_3",
            )
        prep_timeout, fast_timeout = _resolve_timeouts(kwargs)
        box = _load_box(receptor_dir)
        poses_dir = output_bundle_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        scratch = (work_dir or output_bundle_dir / "_scratch") / self.tool_id
        scratch.mkdir(parents=True, exist_ok=True)
        rows = [
            self.run_isomer_loop(
                mol=mol, iso_entry=isomers_by_key.get(mol.inchikey_27, {}),
                score_one_isomer=lambda s, i, m=mol: self._run_one(
                    exe, rec_path, box, scratch, m.inchikey_27, s, i, seed,
                    fast_timeout_sec=fast_timeout,
                ),
                finalize_winner=lambda w, _s, m=mol: (
                    _convert_pose_to_sanitized_sdf(
                        Path(str(w["pose_path"])), poses_dir / f"{m.inchikey_27}.sdf",
                        m.inchikey_27, prep_timeout_sec=prep_timeout,
                    ), dict(w.get("extra_metrics", {})),
                ),
            )
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="gnina_1_3", rows=rows,
            pose_format=self.pose_format, require_primary_score=self.require_primary_score,
        )


def _resolve_ad4_backend(preferred: str = "auto") -> tuple[str | None, str | None]:
    exe = shutil.which("vina")
    has_python = importlib.util.find_spec("vina") is not None
    if preferred == "cli":
        return ("cli", exe) if exe else (None, None)
    if preferred == "python_vina":
        return ("python_vina", "vina") if has_python else (None, None)
    if exe:
        return "cli", exe
    if has_python:
        return "python_vina", "vina"
    return None, None


def _dock_ad4_via_cli(
    exe: str,
    maps_prefix: Path,
    lig_pdbqt: Path,
    out_pdbqt: Path,
    *,
    exhaustiveness: int,
    num_modes: int,
    seed: int,
    fast_timeout_sec: float,
    t0: float,
) -> dict[str, Any]:
    cmd = [
        exe, "--ligand", str(lig_pdbqt), "--maps", str(maps_prefix),
        "--scoring", "ad4", "--out", str(out_pdbqt),
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes", str(num_modes), "--seed", str(seed),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=fast_timeout_sec, check=False
        )
    except subprocess.TimeoutExpired:
        return _fail_outcome("timeout", t0)
    if proc.returncode != 0 or not out_pdbqt.is_file():
        return _fail_outcome("docking_failed", t0)
    score = _parse_vina_pdbqt_score(out_pdbqt)
    valid = score is not None and math.isfinite(score)
    return {
        "status": "ok" if valid else "failed",
        "error_code": "" if valid else "invalid_output",
        "score": score if valid else None,
        "pose_path": str(out_pdbqt),
        "runtime_sec": time.perf_counter() - t0,
    }


def _dock_ad4_via_python(
    maps_prefix: Path,
    lig_pdbqt: Path,
    out_pdbqt: Path,
    *,
    exhaustiveness: int,
    num_modes: int,
    seed: int,
    t0: float,
) -> dict[str, Any]:
    try:
        from vina import Vina

        engine = Vina(sf_name="ad4", seed=seed, verbosity=0)
        engine.load_maps(str(maps_prefix))
        engine.set_ligand_from_file(str(lig_pdbqt))
        engine.dock(exhaustiveness=exhaustiveness, n_poses=num_modes)
        engine.write_poses(str(out_pdbqt), n_poses=num_modes, overwrite=True)
        score = _parse_vina_pdbqt_score(out_pdbqt) if out_pdbqt.is_file() else None
        if score is None:
            energies = engine.energies(n_poses=1)
            score = float(energies[0][0]) if len(energies) else None
    except Exception:
        return _fail_outcome("docking_failed", t0)
    if not out_pdbqt.is_file():
        return _fail_outcome("docking_failed", t0)
    valid = score is not None and math.isfinite(score)
    return {
        "status": "ok" if valid else "failed",
        "error_code": "" if valid else "invalid_output",
        "score": score if valid else None,
        "pose_path": str(out_pdbqt),
        "runtime_sec": time.perf_counter() - t0,
    }


class AutoDock4Adapter(ToolAdapter):
    """AutoDock Vina 1.2 (--scoring ad4 --maps) adapter via CLI or vina Python package."""

    def _run_one(
        self, backend_kind: str, backend_ref: str, maps_prefix: Path, scratch: Path,
        ikey: str, smi: str, idx: int, seed: int,
        *, prep_timeout_sec: float = 120.0, fast_timeout_sec: float = 180.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        lig_sdf, lig_pdbqt = scratch / f"{ikey}_{idx}.sdf", scratch / f"{ikey}_{idx}.pdbqt"
        out_pdbqt = scratch / f"{ikey}_{idx}_ad4.pdbqt"
        if not _prepare_ligand_3d_sdf(smi, lig_sdf, seed + idx):
            return _fail_outcome("prep_failed", t0)
        if not _convert_sdf_to_pdbqt(lig_sdf, lig_pdbqt, prep_timeout_sec=prep_timeout_sec):
            return _fail_outcome("prep_failed", t0)
        exhaustiveness = int(self.config.get("exhaustiveness", 8))
        num_modes = int(self.config.get("num_modes", 1))
        if backend_kind == "cli":
            return _dock_ad4_via_cli(
                backend_ref, maps_prefix, lig_pdbqt, out_pdbqt,
                exhaustiveness=exhaustiveness, num_modes=num_modes, seed=seed,
                fast_timeout_sec=fast_timeout_sec, t0=t0,
            )
        return _dock_ad4_via_python(
            maps_prefix, lig_pdbqt, out_pdbqt,
            exhaustiveness=exhaustiveness, num_modes=num_modes, seed=seed, t0=t0,
        )

    def run_molecules(
        self, *, task_id: str, molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]], output_bundle_dir: Path,
        receptor_dir: Path | None = None, seed: int = 42,
        work_dir: Path | None = None, **kwargs: Any,
    ) -> AdapterRunResult:
        preferred = str(kwargs.get("backend") or self.config.get("backend", "auto")).strip()
        backend_kind, backend_ref = _resolve_ad4_backend(preferred)
        if backend_kind is None or backend_ref is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency",
                diagnostics={"binary": "vina", "python_package": "vina", "backend": preferred},
            )
        maps_dir = (receptor_dir / f"{self.tool_id}_maps") if receptor_dir else None
        if maps_dir is None or not maps_dir.is_dir():
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="prep_failed", tool_version=f"vina12_{self.tool_id}",
                diagnostics={"backend": backend_kind},
            )
        prep_timeout, fast_timeout = _resolve_timeouts(kwargs)
        runtime_cfg = kwargs.get("runtime_cfg") or {}
        dock_timeout = float(
            kwargs.get("timeout_sec")
            or runtime_cfg.get("cpu_physics_subprocess_timeout_sec", fast_timeout)
        )
        prefix = maps_dir / ("receptor_tz" if self.tool_id == "autodock4zn" else "receptor")
        poses_dir = output_bundle_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        scratch = (work_dir or output_bundle_dir / "_scratch") / self.tool_id
        scratch.mkdir(parents=True, exist_ok=True)
        rows = [
            self.run_isomer_loop(
                mol=mol, iso_entry=isomers_by_key.get(mol.inchikey_27, {}),
                score_one_isomer=lambda s, i, m=mol: self._run_one(
                    backend_kind, backend_ref, prefix, scratch, m.inchikey_27, s, i, seed,
                    prep_timeout_sec=prep_timeout, fast_timeout_sec=dock_timeout,
                ),
                finalize_winner=lambda w, _s, m=mol: (
                    _convert_pose_to_sanitized_sdf(
                        Path(str(w["pose_path"])), poses_dir / f"{m.inchikey_27}.sdf",
                        m.inchikey_27, prep_timeout_sec=prep_timeout,
                    ), {},
                ),
            )
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version=f"vina12_{self.tool_id}",
            rows=rows, pose_format=self.pose_format,
            require_primary_score=self.require_primary_score,
            diagnostics={"backend": backend_kind},
        )


def inspect_metalprognet_weights(model_save_zip: Path) -> dict[str, Any]:
    """Check whether MetalProGNet model_save.zip contains docked-pose pretrained weights."""
    if not model_save_zip.is_file():
        return {"available": False, "has_docked_pose_weights": False, "entries": []}
    with zipfile.ZipFile(model_save_zip, "r") as zf:
        names = sorted(zf.namelist())
    docked_hits = [n for n in names if "dock" in n.lower() or "redock" in n.lower()]
    return {
        "available": True, "has_docked_pose_weights": bool(docked_hits),
        "docked_weight_entries": docked_hits, "total_entries": len(names),
    }


def _invoke_metalprognet_runner(
    py_exe: str,
    script: Path,
    payload_path: Path,
    result_path: Path,
    *,
    timeout_sec: float = 180.0,
) -> dict[str, float]:
    proc = subprocess.run(
        [py_exe, str(script), "--input", str(payload_path), "--output", str(result_path)],
        capture_output=True, text=True, timeout=timeout_sec, check=False,
    )
    if proc.returncode != 0 or not result_path.is_file():
        raise RuntimeError(f"MetalProGNet runner failed with code {proc.returncode}.")
    raw = json.loads(result_path.read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in raw.items()}


def _build_rescore_row(
    adapter: ToolAdapter,
    mol: LabelFreeMolecule,
    iso: Mapping[str, Any],
    up: ToolScoreRow | None,
    scores: Mapping[str, float],
    per_mol_sec: float,
    upstream_dir: Path,
    poses_dir: Path,
) -> ToolScoreRow:
    n_enum = int(iso.get("n_isomers_kept", 1))
    is_trunc = bool(iso.get("is_truncated", False))
    if up is None or up.status != "ok":
        return adapter.build_failed_row(
            mol, error_code="upstream_failed", n_enumerated=n_enum,
            is_truncated=is_trunc, runtime_sec=float(up.runtime_sec) if up else 0.0,
        )
    if mol.inchikey_27 not in scores:
        return adapter.build_failed_row(
            mol, error_code="prediction_failed", n_enumerated=n_enum,
            is_truncated=is_trunc, runtime_sec=float(up.runtime_sec) + per_mol_sec,
        )
    src = upstream_dir / "poses" / f"{mol.inchikey_27}.sdf"
    shutil.copy2(src, poses_dir / f"{mol.inchikey_27}.sdf")
    val = float(scores[mol.inchikey_27])
    return ToolScoreRow(
        inchikey_27=mol.inchikey_27, status="ok", primary_score=val, mean_score=val,
        n_isomers_enumerated=n_enum, n_isomers_succeeded=up.n_isomers_succeeded,
        is_truncated=is_trunc, runtime_sec=float(up.runtime_sec) + per_mol_sec, error_code="",
    )


class MetalProGNetAdapter(ToolAdapter):
    """Metal-specialized GNN rescorer consuming upstream Uni-Dock poses via Python 3.7 runner."""

    def run_molecules(
        self, *, task_id: str, molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]], output_bundle_dir: Path,
        receptor_dir: Path | None = None, seed: int = 42,
        work_dir: Path | None = None, **kwargs: Any,
    ) -> AdapterRunResult:
        weights_zip = Path(str(kwargs.get("weights_zip", "/opt/metalprognet/model_save.zip")))
        weight_info = inspect_metalprognet_weights(weights_zip)
        if not weight_info["available"]:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_weights", tool_version="metalprognet",
                diagnostics={"weight_check": weight_info},
            )
        upstream_dir = kwargs.get("upstream_bundle_dir")
        if upstream_dir is None or not (Path(upstream_dir) / "manifest.json").is_file():
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="upstream_failed", tool_version="metalprognet",
                diagnostics={"weight_check": weight_info},
            )
        py_env = str(self.config.get("runner_python_env", "METALPROGNET_PYTHON"))
        sc_env = str(self.config.get("runner_script_env", "METALPROGNET_SCRIPT"))
        py_exe, sc_path = os.environ.get(py_env, ""), os.environ.get(sc_env, "")
        if not py_exe or not sc_path or not Path(sc_path).is_file():
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", tool_version="metalprognet",
                diagnostics={"weight_check": weight_info},
            )
        _, fast_timeout = _resolve_timeouts(kwargs)
        return self._score_from_upstream(
            task_id, molecules, isomers_by_key, Path(upstream_dir),
            output_bundle_dir, receptor_dir, py_exe, Path(sc_path), weight_info,
            fast_timeout_sec=fast_timeout,
        )

    def _score_from_upstream(
        self, task_id: str, molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]], upstream_dir: Path,
        output_bundle_dir: Path, receptor_dir: Path | None, py_exe: str,
        script_path: Path, weight_info: Mapping[str, Any],
        *, fast_timeout_sec: float = 180.0,
    ) -> AdapterRunResult:
        from assayloop.tools.schema import read_tool_output_bundle

        upstream = read_tool_output_bundle(upstream_dir, verify_sha256=True)
        up_by_key = {r.inchikey_27: r for r in upstream.rows}
        ok_items = [
            {
                "inchikey_27": m.inchikey_27,
                "pose_sdf": str(upstream_dir / "poses" / f"{m.inchikey_27}.sdf"),
            }
            for m in molecules
            if m.inchikey_27 in up_by_key and up_by_key[m.inchikey_27].status == "ok"
        ]
        scratch = output_bundle_dir / "_scratch" / self.tool_id
        scratch.mkdir(parents=True, exist_ok=True)
        in_json, out_json = scratch / "input.json", scratch / "scores.json"
        rec_str = str(receptor_dir / "receptor_clean.pdb") if receptor_dir else ""
        in_json.write_text(
            json.dumps({"receptor_pdb": rec_str, "items": ok_items}), encoding="utf-8"
        )
        batch_timeout = fast_timeout_sec * max(1, math.ceil(len(ok_items) / 100))
        t0 = time.perf_counter()
        try:
            scores = _invoke_metalprognet_runner(
                py_exe, script_path, in_json, out_json, timeout_sec=batch_timeout
            )
        except subprocess.TimeoutExpired:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="timeout", tool_version="metalprognet",
                diagnostics={"weight_check": dict(weight_info), "timeout_sec": batch_timeout},
            )
        per_mol = (time.perf_counter() - t0) / max(1, len(ok_items))
        poses_dir = output_bundle_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            _build_rescore_row(
                self, mol, isomers_by_key.get(mol.inchikey_27, {}),
                up_by_key.get(mol.inchikey_27), scores, per_mol, upstream_dir, poses_dir,
            )
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="metalprognet",
            rows=rows, pose_format=self.pose_format,
            require_primary_score=self.require_primary_score,
            diagnostics={"weight_check": dict(weight_info)},
        )
