"""Configuration and path isolation utilities for AssayLoop."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_DATA_ROOT = "ASSAYLOOP_DATA_ROOT"


def get_repo_root() -> Path:
    """Return the repository root directory (parent of src/assayloop)."""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a UTF-8 YAML file and return a dictionary."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {file_path}, got {type(data).__name__}")
    return data


@dataclass(frozen=True)
class DataPaths:
    """Resolved directory layout under ASSAYLOOP_DATA_ROOT with isolation metadata."""

    root: Path
    raw: Path
    receptors: Path
    processed: Path
    private_gt: Path
    tool_outputs: Path
    runs: Path
    reports: Path
    agent_visible_keys: frozenset[str]
    evaluator_only_keys: frozenset[str]

    def all_dirs(self) -> dict[str, Path]:
        return {
            "raw": self.raw,
            "receptors": self.receptors,
            "processed": self.processed,
            "private_gt": self.private_gt,
            "tool_outputs": self.tool_outputs,
            "runs": self.runs,
            "reports": self.reports,
        }

    def ensure_dirs(self) -> None:
        """Create the canonical data directory hierarchy if it does not exist."""
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in self.all_dirs().values():
            directory.mkdir(parents=True, exist_ok=True)

    def is_evaluator_only(self, key: str) -> bool:
        """Return True if a logical directory is strictly hidden from agents."""
        return key in self.evaluator_only_keys


def load_data_paths(
    data_root: Path | str | None = None,
    config_path: Path | str | None = None,
) -> DataPaths:
    """Resolve DataPaths from configs/paths.yaml and ASSAYLOOP_DATA_ROOT."""
    repo_root = get_repo_root()
    cfg_file = Path(config_path) if config_path else repo_root / "configs" / "paths.yaml"
    cfg = load_yaml(cfg_file)

    if data_root is not None:
        resolved_root = Path(data_root).expanduser().resolve()
    elif os.environ.get(ENV_DATA_ROOT):
        resolved_root = Path(os.environ[ENV_DATA_ROOT]).expanduser().resolve()
    else:
        resolved_root = Path(cfg["default_colab_data_root"])

    dirs = cfg["directories"]
    visibility = cfg["visibility"]
    agent_visible = frozenset(visibility["agent_visible"])
    evaluator_only = frozenset(visibility["evaluator_only"])

    overlap = agent_visible & evaluator_only
    if overlap:
        raise ValueError(f"Visibility conflict in {cfg_file}: {sorted(overlap)}")
    if "private_gt" not in evaluator_only or "private_gt" in agent_visible:
        raise ValueError("private_gt must be strictly classified as evaluator_only")

    return DataPaths(
        root=resolved_root,
        raw=resolved_root / dirs["raw"],
        receptors=resolved_root / dirs["receptors"],
        processed=resolved_root / dirs["processed"],
        private_gt=resolved_root / dirs["private_gt"],
        tool_outputs=resolved_root / dirs["tool_outputs"],
        runs=resolved_root / dirs["runs"],
        reports=resolved_root / dirs["reports"],
        agent_visible_keys=agent_visible,
        evaluator_only_keys=evaluator_only,
    )


def load_pilot_tasks(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the declarative pilot task definitions (T1, T2, T5)."""
    repo_root = get_repo_root()
    cfg_file = (
        Path(config_path) if config_path else repo_root / "configs" / "tasks" / "pilot_tasks.yaml"
    )
    return load_yaml(cfg_file)
