"""Optional T5 in-domain historical LightGBM baseline trained strictly on dev_train_3759.

Uses log1p target transform, ECFP4 + RDKit 2D descriptors, deterministic single-thread
LightGBM settings, and 5-fold Murcko scaffold CV ensemble predictions. Training time is
tracked separately in diagnostics['train_time_sec'] so runtime_sec measures inference only.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from assayloop.tools.adapters.base import AdapterRunResult, ToolAdapter
from assayloop.tools.schema import LabelFreeMolecule, ToolScoreRow


def _load_dev_train_smiles_and_targets(private_gt_dir: Path) -> tuple[list[str], list[float]]:
    dev_path = private_gt_dir / "t5_openadmet_hlm" / "dev_train_3759.csv"
    if not dev_path.is_file():
        raise FileNotFoundError(f"Missing isolated dev_train_3759.csv at {dev_path}")
    smiles: list[str] = []
    targets: list[float] = []
    with dev_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            smi = (row.get("standardized_smiles") or "").strip()
            raw_y = (row.get("target_numeric") or "").strip()
            if smi and raw_y != "":
                smiles.append(smi)
                targets.append(float(raw_y))
    return smiles, targets


def _featurize_ecfp4_and_2d(smiles_list: Sequence[str]) -> tuple[Any, list[int]]:
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import Crippen
    from rdkit.Chem import Descriptors
    from rdkit.Chem import Lipinski
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    feats: list[np.ndarray] = []
    valid_idx: list[int] = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = np.asarray(gen.GetFingerprint(mol), dtype=np.float32)
        desc = np.asarray(
            [
                float(Descriptors.MolWt(mol)), float(Crippen.MolLogP(mol)),
                float(Descriptors.TPSA(mol)), float(Lipinski.NumHDonors(mol)),
                float(Lipinski.NumHAcceptors(mol)), float(Lipinski.NumRotatableBonds(mol)),
                float(Lipinski.NumAromaticRings(mol)),
            ],
            dtype=np.float32,
        )
        feats.append(np.concatenate([fp, desc]))
        valid_idx.append(idx)
    return (np.vstack(feats) if feats else np.zeros((0, 2055), dtype=np.float32)), valid_idx


def _train_murcko_ensemble(
    x_tr: Any,
    y_tr_log: Any,
    valid_smiles: Sequence[str],
    model_out_dir: Path,
    seed: int,
) -> tuple[list[Any], float, float]:
    import numpy as np
    import lightgbm as lgb
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from sklearn.model_selection import GroupKFold

    groups = [
        MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if (mol := Chem.MolFromSmiles(s)) else ""
        for s in valid_smiles
    ]
    model_out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    models: list[Any] = []
    oof = np.zeros_like(y_tr_log, dtype=np.float64)
    for fold, (fit_i, val_i) in enumerate(GroupKFold(n_splits=5).split(x_tr, y_tr_log, groups)):
        reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            deterministic=True, force_col_wise=True, n_jobs=1,
            random_state=seed + fold, verbose=-1,
        )
        reg.fit(x_tr[fit_i], y_tr_log[fit_i])
        oof[val_i] = reg.predict(x_tr[val_i])
        reg.booster_.save_model(str(model_out_dir / f"t5_hist_hlm_lgbm_fold{fold}.txt"))
        models.append(reg)
    train_sec = time.perf_counter() - t0
    cv_rmse = float(np.sqrt(np.mean((oof - y_tr_log) ** 2)))
    return models, cv_rmse, train_sec


def _predict_query_scores(
    models: Sequence[Any],
    molecules: Sequence[LabelFreeMolecule],
) -> tuple[dict[int, float], float]:
    import numpy as np

    t_inf = time.perf_counter()
    x_q, q_valid = _featurize_ecfp4_and_2d([m.standardized_smiles for m in molecules])
    pred_map: dict[int, float] = {}
    if q_valid:
        fold_preds = np.vstack([m.predict(x_q) for m in models])
        inv = np.expm1(np.mean(fold_preds, axis=0))
        pred_map = {orig_i: float(max(0.0, inv[pos])) for pos, orig_i in enumerate(q_valid)}
    return pred_map, (time.perf_counter() - t_inf) / max(1, len(molecules))


class T5HistHlmLgbmAdapter(ToolAdapter):
    """5-fold Murcko scaffold CV LightGBM contingency baseline on dev_train_3759.csv."""

    def run_molecules(
        self,
        *,
        task_id: str,
        molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]],
        output_bundle_dir: Path,
        receptor_dir: Path | None = None,
        seed: int = 2025,
        work_dir: Path | None = None,
        **kwargs: Any,
    ) -> AdapterRunResult:
        try:
            import lightgbm  # noqa: F401
            import numpy as np
            import sklearn  # noqa: F401
        except ImportError:
            return self.build_failed_result(
                task_id=task_id, molecules=molecules, isomers_by_key=isomers_by_key,
                error_code="missing_dependency",
            )
        private_gt_dir = kwargs.get("private_gt_dir")
        if private_gt_dir is None:
            raise ValueError("T5HistHlmLgbmAdapter requires private_gt_dir for dev_train_3759.")
        model_out_dir = Path(
            kwargs.get("model_output_dir", (work_dir or output_bundle_dir) / "evaluator_models")
        )
        train_smiles, train_targets = _load_dev_train_smiles_and_targets(Path(private_gt_dir))
        x_tr, tr_idx = _featurize_ecfp4_and_2d(train_smiles)
        y_tr_log = np.log1p(np.maximum(np.asarray([train_targets[i] for i in tr_idx]), 0.0))
        models, cv_rmse, train_sec = _train_murcko_ensemble(
            x_tr, y_tr_log, [train_smiles[i] for i in tr_idx], model_out_dir, seed
        )
        pred_map, per_mol_inf = _predict_query_scores(models, molecules)
        rows = [
            ToolScoreRow(
                inchikey_27=mol.inchikey_27, status="ok", primary_score=pred_map[idx],
                mean_score=pred_map[idx], n_isomers_enumerated=1, n_isomers_succeeded=1,
                is_truncated=False, runtime_sec=per_mol_inf, error_code="",
            )
            if idx in pred_map
            else self.build_failed_row(mol, error_code="prep_failed", runtime_sec=per_mol_inf)
            for idx, mol in enumerate(molecules)
        ]
        return AdapterRunResult(
            task_id=task_id, tool_id=self.tool_id, tool_version="lgbm_murcko_5fold_log1p",
            rows=rows, pose_format="none", require_primary_score=self.require_primary_score,
            diagnostics={
                "cv_rmse_log1p_dev_train": cv_rmse, "train_time_sec": train_sec,
                "inference_sec_per_mol": per_mol_inf, "n_dev_train_valid": len(tr_idx),
                "models_saved_in": str(model_out_dir),
            },
        )
