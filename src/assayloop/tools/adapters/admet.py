"""T5 ADMET, PKSmart, SMARTCyp, and deterministic physchem-ECCS-PFI proxy adapters.

External chemistry, ML, and Java subprocess dependencies stay inside methods so local
Windows environments import this module cleanly.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop.tools.adapters.base import AdapterRunResult, ToolAdapter
from assayloop.tools.schema import LabelFreeMolecule, ToolScoreRow


def _resolve_batch_timeout(n_molecules: int, kwargs: Mapping[str, Any]) -> float:
    explicit = kwargs.get("timeout_sec")
    if explicit is not None:
        return float(explicit)
    runtime_cfg = kwargs.get("runtime_cfg") or {}
    base = float(runtime_cfg.get("fast_subprocess_timeout_sec", 180.0))
    return base * max(1, math.ceil(max(1, n_molecules) / 100))


def _run_external_csv_predictor(
    cmd_template: str,
    molecules: Sequence[LabelFreeMolecule],
    work_dir: Path,
    *,
    timeout_sec: float = 180.0,
) -> tuple[dict[str, float], float]:
    """Run a configured external predictor CLI mapping inchikey_27,smiles -> score CSV."""
    work_dir.mkdir(parents=True, exist_ok=True)
    inp_csv = work_dir / "input.csv"
    out_csv = work_dir / "output.csv"
    with inp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["inchikey_27", "smiles"])
        writer.writeheader()
        for mol in molecules:
            writer.writerow({"inchikey_27": mol.inchikey_27, "smiles": mol.standardized_smiles})
    cmd_tokens = shlex.split(cmd_template.format(input=str(inp_csv), output=str(out_csv)))
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd_tokens, capture_output=True, text=True, timeout=timeout_sec, check=False
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0 or not out_csv.is_file():
        raise RuntimeError(f"External predictor failed with code {proc.returncode}.")
    scores: dict[str, float] = {}
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("inchikey_27") or "").strip()
            raw_val = (row.get("score") or row.get("prediction") or "").strip()
            if key and raw_val:
                scores[key] = float(raw_val)
    return scores, elapsed / max(1, len(molecules))


class _ConfiguredSubprocessAdmetAdapter(ToolAdapter):
    """Shared execution path for isolated CLI ADMET predictors (MapLight+GNN, PKSmart)."""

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
        env_key = str(self.config.get("runner_command_env", ""))
        cmd_template = str(kwargs.get("runner_cmd") or os.environ.get(env_key, "")).strip()
        if not cmd_template:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", diagnostics={"runner_command_env": env_key},
            )
        scratch = (work_dir or output_bundle_dir / "_scratch") / self.tool_id
        timeout_sec = _resolve_batch_timeout(len(molecules), kwargs)
        try:
            scores, per_mol = _run_external_csv_predictor(
                cmd_template, molecules, scratch, timeout_sec=timeout_sec
            )
        except subprocess.TimeoutExpired:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="timeout", tool_version=self.tool_id,
                diagnostics={"timeout_sec": timeout_sec},
            )
        rows = [
            ToolScoreRow(
                inchikey_27=mol.inchikey_27, status="ok", primary_score=scores[mol.inchikey_27],
                mean_score=scores[mol.inchikey_27], n_isomers_enumerated=1, n_isomers_succeeded=1,
                is_truncated=False, runtime_sec=per_mol, error_code="",
            )
            if mol.inchikey_27 in scores
            else self.build_failed_row(mol, error_code="prediction_failed", runtime_sec=per_mol)
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version=self.tool_id,
            rows=rows, pose_format="none", require_primary_score=self.require_primary_score,
        )


class MapLightGnnAdapter(_ConfiguredSubprocessAdmetAdapter):
    """TDC Audit-verified MapLight(+GNN) ADMET predictor via configured isolated CLI."""


class PkSmartAdapter(_ConfiguredSubprocessAdmetAdapter):
    """Non-TDC human in vivo clearance predictor (PKSmart) via configured isolated CLI."""


class AdmetAiAdapter(ToolAdapter):
    """Public zero-shot D-MPNN predictor via admet-ai (OpenADMET 2026 Section 4.4)."""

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
        if os.environ.get("MPLBACKEND", "").startswith("module://"):
            os.environ["MPLBACKEND"] = "Agg"
        try:
            from admet_ai import ADMETModel
        except ImportError:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency",
            )
        model = ADMETModel()
        t0 = time.perf_counter()
        preds = model.predict(smiles=[m.standardized_smiles for m in molecules])
        per_mol = (time.perf_counter() - t0) / max(1, len(molecules))
        rows = [
            _admet_ai_row(self, mol, preds, idx, per_mol)
            for idx, mol in enumerate(molecules)
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="admet_ai",
            rows=rows, pose_format="none", require_primary_score=self.require_primary_score,
        )


def _admet_ai_row(
    adapter: ToolAdapter,
    mol: LabelFreeMolecule,
    preds: Any,
    idx: int,
    per_mol_sec: float,
) -> ToolScoreRow:
    try:
        score = float(preds.iloc[idx]["Clearance_Microsome_AZ"])
        return ToolScoreRow(
            inchikey_27=mol.inchikey_27, status="ok", primary_score=score, mean_score=score,
            n_isomers_enumerated=1, n_isomers_succeeded=1, is_truncated=False,
            runtime_sec=per_mol_sec, error_code="",
        )
    except Exception:  # noqa: BLE001
        return adapter.build_failed_row(
            mol, error_code="prediction_failed", runtime_sec=per_mol_sec
        )


def _execute_smartcyp_cli(
    java_exe: str,
    jar_path: Path,
    molecules: Sequence[LabelFreeMolecule],
    scratch: Path,
    *,
    timeout_sec: float = 180.0,
) -> tuple[dict[str, list[dict[str, str]]] | None, float]:
    scratch.mkdir(parents=True, exist_ok=True)
    smi_file = scratch / "input.smi"
    smi_file.write_text(
        "\n".join(f"{m.standardized_smiles} {m.inchikey_27}" for m in molecules) + "\n",
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            java_exe, "-jar", str(jar_path), "-nohtml",
            "-outputdir", str(scratch), str(smi_file),
        ],
        capture_output=True, text=True, timeout=timeout_sec, check=False,
    )
    per_mol = (time.perf_counter() - t0) / max(1, len(molecules))
    csv_hits = sorted(scratch.glob("*.csv"))
    if proc.returncode != 0 or not csv_hits:
        return None, per_mol
    index_to_key = {str(idx): mol.inchikey_27 for idx, mol in enumerate(molecules, start=1)}
    return _parse_smartcyp_csv(csv_hits[0], index_to_key=index_to_key), per_mol


class SmartCypAdapter(ToolAdapter):
    """SMARTCyp metabolic soft-spot diagnostic adapter invoking java -jar smartcyp.jar."""

    def run_molecules(
        self, *, task_id: str, molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]], output_bundle_dir: Path,
        receptor_dir: Path | None = None, seed: int = 42,
        work_dir: Path | None = None, **kwargs: Any,
    ) -> AdapterRunResult:
        env_key = str(self.config.get("jar_path_env", "SMARTCYP_JAR"))
        jar_path = Path(
            str(kwargs.get("smartcyp_jar") or os.environ.get(env_key, "/opt/smartcyp/smartcyp.jar"))
        )
        java_exe = shutil.which("java")
        if java_exe is None or not jar_path.is_file():
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency", tool_version="smartcyp",
                diagnostics={"java_found": java_exe is not None, "jar_found": jar_path.is_file()},
            )
        scratch = (work_dir or output_bundle_dir / "_scratch") / self.tool_id
        timeout_sec = _resolve_batch_timeout(len(molecules), kwargs)
        try:
            details, per_mol = _execute_smartcyp_cli(
                java_exe, jar_path, molecules, scratch, timeout_sec=timeout_sec
            )
        except subprocess.TimeoutExpired:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="timeout", tool_version="smartcyp",
                diagnostics={"timeout_sec": timeout_sec},
            )
        if details is None:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="prediction_failed", tool_version="smartcyp",
            )
        output_bundle_dir.mkdir(parents=True, exist_ok=True)
        (output_bundle_dir / "details.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
        rows = [
            ToolScoreRow(
                inchikey_27=mol.inchikey_27, status="ok", primary_score=None, mean_score=None,
                n_isomers_enumerated=1, n_isomers_succeeded=1, is_truncated=False,
                runtime_sec=per_mol, error_code="",
                extra_metrics={"cyp_sites_logged": len(details.get(mol.inchikey_27, []))},
            )
            if mol.inchikey_27 in details
            else self.build_failed_row(mol, error_code="prediction_failed", runtime_sec=per_mol)
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="smartcyp",
            rows=rows, pose_format="none", require_primary_score=False,
        )


def _parse_smartcyp_csv(
    csv_path: Path,
    index_to_key: Mapping[str, str] | None = None,
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_key = (row.get("Molecule") or row.get("Name") or "").strip()
            if not raw_key:
                continue
            key = index_to_key.get(raw_key, raw_key) if index_to_key is not None else raw_key
            grouped.setdefault(key, []).append(
                {
                    "atom": (row.get("Atom") or "").strip(),
                    "cyp3a4_rank": (row.get("Ranking") or row.get("3A4_rank") or "").strip(),
                    "cyp2d6_rank": (row.get("2D6ranking") or row.get("2D6_rank") or "").strip(),
                    "cyp2c9_rank": (row.get("2Cranking") or row.get("2C9_rank") or "").strip(),
                }
            )
    return grouped


def classify_varma_eccs_proxy(
    *,
    mw: float,
    ionization_class: str,
    tpsa: float,
    hbd: int,
) -> str:
    """Classify a molecule into Varma (2015) ECCS classes using deterministic physchem proxies."""
    if ionization_class not in {"acid", "base", "neutral", "zwitterion"}:
        raise ValueError(f"Unsupported ionization_class '{ionization_class}'.")
    high_perm = tpsa <= 90.0 and hbd <= 2
    acid_or_zwit = ionization_class in {"acid", "zwitterion"}
    if high_perm:
        if acid_or_zwit:
            return "ECCS_1A_proxy" if mw <= 400.0 else "ECCS_1B_proxy"
        return "ECCS_2_proxy"
    if acid_or_zwit:
        return "ECCS_3A_proxy" if mw <= 400.0 else "ECCS_3B_proxy"
    return "ECCS_4_proxy"


def _infer_ph74_ionization(
    smiles: str,
    chem_mod: Any,
    protonate_fn: Any,
) -> tuple[str, int]:
    variants = protonate_fn(smiles, ph_min=7.4, ph_max=7.4, max_variants=16)
    candidate = variants[0] if variants else smiles
    rd_mol = chem_mod.MolFromSmiles(candidate)
    if rd_mol is None:
        rd_mol = chem_mod.MolFromSmiles(smiles)
    if rd_mol is None:
        raise ValueError("Unable to parse protonated SMILES.")
    charges = [int(atom.GetFormalCharge()) for atom in rd_mol.GetAtoms()]
    has_pos = any(charge > 0 for charge in charges)
    has_neg = any(charge < 0 for charge in charges)
    net_charge = sum(charges)
    if has_pos and has_neg:
        return "zwitterion", net_charge
    if has_neg:
        return "acid", net_charge
    if has_pos:
        return "base", net_charge
    return "neutral", net_charge


class PhyschemEccsPfiAdapter(ToolAdapter):
    """Deterministic zero-label physchem, PFI, Dimorphite-DL ionization, and ECCS proxy."""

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
        try:
            from dimorphite_dl import protonate_smiles
            from rdkit import Chem
            from rdkit.Chem import Crippen
            from rdkit.Chem import Descriptors
            from rdkit.Chem import Lipinski
        except ImportError:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency",
            )
        rows = [
            _physchem_row(self, mol, Chem, Crippen, Descriptors, Lipinski, protonate_smiles)
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="rdkit_dimorphite_eccs_proxy",
            rows=rows, pose_format="none", require_primary_score=False,
        )


def _physchem_row(
    adapter: ToolAdapter,
    mol: LabelFreeMolecule,
    chem_mod: Any,
    crippen_mod: Any,
    desc_mod: Any,
    lipinski_mod: Any,
    protonate_fn: Any,
) -> ToolScoreRow:
    t0 = time.perf_counter()
    rd_mol = chem_mod.MolFromSmiles(mol.standardized_smiles)
    if rd_mol is None:
        return adapter.build_failed_row(
            mol, error_code="prep_failed", runtime_sec=time.perf_counter() - t0
        )
    mw = float(desc_mod.MolWt(rd_mol))
    clogp = float(crippen_mod.MolLogP(rd_mol))
    tpsa = float(desc_mod.TPSA(rd_mol))
    hbd = int(lipinski_mod.NumHDonors(rd_mol))
    arom = int(lipinski_mod.NumAromaticRings(rd_mol))
    try:
        ionization_class, net_charge = _infer_ph74_ionization(
            mol.standardized_smiles, chem_mod, protonate_fn
        )
    except Exception:  # noqa: BLE001
        return adapter.build_failed_row(
            mol, error_code="prep_failed", runtime_sec=time.perf_counter() - t0
        )
    eccs_proxy = classify_varma_eccs_proxy(
        mw=mw, ionization_class=ionization_class, tpsa=tpsa, hbd=hbd
    )
    return ToolScoreRow(
        inchikey_27=mol.inchikey_27, status="ok", primary_score=None, mean_score=None,
        n_isomers_enumerated=1, n_isomers_succeeded=1, is_truncated=False,
        runtime_sec=time.perf_counter() - t0, error_code="",
        extra_metrics={
            "mw": mw,
            "clogp": clogp,
            "tpsa": tpsa,
            "hbd": hbd,
            "aromatic_rings": arom,
            "net_charge_ph74": net_charge,
            "ionization_class_ph74": ionization_class,
            "pfi_clogp_proxy": clogp + arom,
            "in_silico_eccs_proxy": eccs_proxy,
        },
    )
