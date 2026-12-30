"""Base adapter contracts, shared failure builders, isomer loop, and stratified sampling.

Uses strictly Python standard library plus assayloop pure-Python modules at top level.
"""

from __future__ import annotations

import abc
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from assayloop.tools.schema import LabelFreeMolecule, ToolScoreRow
from assayloop.tools.stereo import aggregate_isomer_outcomes


@dataclass(frozen=True)
class AdapterRunResult:
    """Standardized return object produced by every Stage 2 tool adapter."""

    task_id: str
    tool_id: str
    tool_version: str
    rows: list[ToolScoreRow]
    pose_format: str
    require_primary_score: bool = True
    diagnostics: dict[str, Any] = field(default_factory=dict)


def select_stratified_smoke_subset(
    molecules: Sequence[LabelFreeMolecule],
    *,
    sample_size: int,
    seed: int,
) -> list[LabelFreeMolecule]:
    """Select a deterministic subset stratified by cluster_key and stereo flag."""
    ordered = sorted(molecules, key=lambda m: m.inchikey_27)
    if sample_size >= len(ordered):
        return ordered
    if sample_size <= 0:
        return []

    rng = random.Random(seed)
    strata: dict[tuple[str, bool], list[LabelFreeMolecule]] = {}
    for mol in ordered:
        key = (mol.cluster_key or "unclustered", mol.needs_3d_stereo_enumeration)
        strata.setdefault(key, []).append(mol)
    bucket_keys = sorted(strata)
    for key in bucket_keys:
        rng.shuffle(strata[key])

    selected: list[LabelFreeMolecule] = []
    idx = 0
    while len(selected) < sample_size:
        before = len(selected)
        for key in bucket_keys:
            if idx < len(strata[key]) and len(selected) < sample_size:
                selected.append(strata[key][idx])
        if len(selected) == before:
            break
        idx += 1
    return sorted(selected, key=lambda m: m.inchikey_27)


class ToolAdapter(abc.ABC):
    """Abstract runtime contract implemented by every Layer 2 tool adapter."""

    def __init__(self, tool_id: str, config: Mapping[str, Any]) -> None:
        self.tool_id = tool_id
        self.config = dict(config)

    @property
    def score_direction(self) -> str:
        return str(self.config.get("score_direction", "higher"))

    @property
    def pose_format(self) -> str:
        return str(self.config.get("pose_format", "none"))

    @property
    def require_primary_score(self) -> bool:
        return bool(self.config.get("is_ranking_tool", True))

    def build_failed_row(
        self,
        mol: LabelFreeMolecule,
        *,
        error_code: str,
        n_enumerated: int = 1,
        is_truncated: bool = False,
        runtime_sec: float = 0.0,
    ) -> ToolScoreRow:
        """Construct a controlled failed ToolScoreRow with zero fabricated score values."""
        return ToolScoreRow(
            inchikey_27=mol.inchikey_27,
            status="failed",
            primary_score=None,
            mean_score=None,
            n_isomers_enumerated=n_enumerated,
            n_isomers_succeeded=0,
            is_truncated=is_truncated,
            runtime_sec=runtime_sec,
            error_code=error_code,
        )

    def build_failed_result(
        self,
        *,
        task_id: str,
        molecules: Sequence[LabelFreeMolecule],
        isomers_by_key: Mapping[str, Mapping[str, Any]],
        error_code: str,
        tool_version: str = "missing",
        diagnostics: Mapping[str, Any] | None = None,
    ) -> AdapterRunResult:
        """Return a uniform failure bundle preserving one explicit row per unique molecule."""
        rows = [
            self.build_failed_row(
                mol,
                error_code=error_code,
                n_enumerated=int(isomers_by_key.get(mol.inchikey_27, {}).get("n_isomers_kept", 1)),
                is_truncated=bool(
                    isomers_by_key.get(mol.inchikey_27, {}).get("is_truncated", False)
                ),
            )
            for mol in molecules
        ]
        return AdapterRunResult(
            task_id=task_id,
            tool_id=self.tool_id,
            tool_version=tool_version,
            rows=rows,
            pose_format=self.pose_format,
            require_primary_score=self.require_primary_score,
            diagnostics=dict(diagnostics or {}),
        )

    def run_isomer_loop(
        self,
        *,
        mol: LabelFreeMolecule,
        iso_entry: Mapping[str, Any],
        score_one_isomer: Callable[[str, int], dict[str, Any]],
        finalize_winner: Callable[[dict[str, Any], str], tuple[bool, dict[str, Any]]],
    ) -> ToolScoreRow:
        """Execute per-isomer scoring, aggregate best score, and persist winning pose."""
        isomer_smiles = list(iso_entry.get("isomer_smiles") or [mol.standardized_smiles])
        n_enum = int(iso_entry.get("n_isomers_kept", len(isomer_smiles)))
        is_trunc = bool(iso_entry.get("is_truncated", False))
        outcomes: list[dict[str, Any]] = []
        for idx, smi in enumerate(isomer_smiles):
            t0 = time.perf_counter()
            out = score_one_isomer(smi, idx)
            out.setdefault("runtime_sec", time.perf_counter() - t0)
            out.setdefault("isomer_index", idx)
            outcomes.append(out)

        agg = aggregate_isomer_outcomes(
            outcomes,
            score_direction=self.score_direction,
            n_isomers_enumerated=n_enum,
            is_truncated=is_trunc,
        )
        if agg["status"] != "ok":
            return self.build_failed_row(
                mol,
                error_code=str(agg["error_code"]),
                n_enumerated=n_enum,
                is_truncated=is_trunc,
                runtime_sec=float(agg["runtime_sec"]),
            )
        win_idx = int(agg["winning_isomer_index"] or 0)
        winner_outcome = outcomes[win_idx]
        ok_pose, extras = finalize_winner(winner_outcome, isomer_smiles[win_idx])
        if not ok_pose:
            return self.build_failed_row(
                mol,
                error_code="invalid_output",
                n_enumerated=n_enum,
                is_truncated=is_trunc,
                runtime_sec=float(agg["runtime_sec"]),
            )
        return ToolScoreRow(
            inchikey_27=mol.inchikey_27,
            status="ok",
            primary_score=agg["primary_score"],
            mean_score=agg["mean_score"],
            n_isomers_enumerated=n_enum,
            n_isomers_succeeded=int(agg["n_isomers_succeeded"]),
            is_truncated=is_trunc,
            runtime_sec=float(agg["runtime_sec"]),
            error_code="",
            extra_metrics=extras,
        )

    @abc.abstractmethod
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
        """Execute the tool for the given molecules and persist sanitized poses to disk."""
