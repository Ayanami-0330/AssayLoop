"""Configuration and path isolation utilities for AssayLoop."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_DATA_ROOT = "ASSAYLOOP_DATA_ROOT"

CANONICAL_DIR_KEYS: frozenset[str] = frozenset(
    {
        "raw",
        "receptors",
        "processed",
        "private_gt",
        "tool_outputs",
        "runs",
        "reports",
    }
)

MANDATORY_EVALUATOR_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "raw",
        "receptors",
        "private_gt",
    }
)


def get_repo_root() -> Path:
    """Return the repository root directory containing pyproject.toml and configs/."""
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


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    """Return True if two paths refer to the same directory or one nests inside the other."""
    resolved_a = path_a.resolve()
    resolved_b = path_b.resolve()
    return (
        resolved_a == resolved_b
        or resolved_a.is_relative_to(resolved_b)
        or resolved_b.is_relative_to(resolved_a)
    )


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
        """Create any missing directories in the canonical data hierarchy."""
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in self.all_dirs().values():
            directory.mkdir(parents=True, exist_ok=True)

    def _validate_dir_key(self, key: str) -> None:
        if key not in CANONICAL_DIR_KEYS:
            raise KeyError(
                f"Unknown data directory key '{key}'. Expected one of: {sorted(CANONICAL_DIR_KEYS)}"
            )

    def is_evaluator_only(self, key: str) -> bool:
        """Return True if a canonical directory belongs exclusively to the evaluator."""
        self._validate_dir_key(key)
        return key in self.evaluator_only_keys

    def is_agent_visible(self, key: str) -> bool:
        """Return True if a canonical directory is accessible inside the agent sandbox."""
        self._validate_dir_key(key)
        return key in self.agent_visible_keys

    def visibility_label(self, key: str) -> str:
        """Return the canonical visibility label ('EVALUATOR_ONLY' or 'AGENT_VISIBLE')."""
        return "EVALUATOR_ONLY" if self.is_evaluator_only(key) else "AGENT_VISIBLE"


def load_data_paths(
    data_root: Path | str | None = None,
    config_path: Path | str | None = None,
) -> DataPaths:
    """Resolve DataPaths from configs/paths.yaml and ASSAYLOOP_DATA_ROOT."""
    repo_root = get_repo_root()
    cfg_file = Path(config_path) if config_path else repo_root / "configs" / "paths.yaml"
    cfg = load_yaml(cfg_file)

    if data_root is not None:
        if not str(data_root).strip():
            raise ValueError("data_root must be a non-empty path.")
        resolved_root = Path(data_root).expanduser().resolve()
    else:
        env_root = os.environ.get(ENV_DATA_ROOT, "").strip()
        if env_root:
            resolved_root = Path(env_root).expanduser().resolve()
        else:
            resolved_root = Path(cfg["default_colab_data_root"])

    dirs = cfg["directories"]
    configured_keys = frozenset(dirs.keys())
    if configured_keys != CANONICAL_DIR_KEYS:
        missing = sorted(CANONICAL_DIR_KEYS - configured_keys)
        extra = sorted(configured_keys - CANONICAL_DIR_KEYS)
        raise ValueError(
            f"Directory keys in {cfg_file} must match canonical layout "
            f"(missing={missing}, extra={extra})."
        )

    visibility = cfg["visibility"]
    agent_visible = frozenset(visibility["agent_visible"])
    evaluator_only = frozenset(visibility["evaluator_only"])

    overlap = agent_visible & evaluator_only
    if overlap:
        raise ValueError(f"Visibility conflict in {cfg_file}: {sorted(overlap)}")

    classified = agent_visible | evaluator_only
    unclassified = CANONICAL_DIR_KEYS - classified
    if unclassified:
        raise ValueError(f"Unclassified directories in {cfg_file}: {sorted(unclassified)}")

    unknown = classified - CANONICAL_DIR_KEYS
    if unknown:
        raise ValueError(f"Unknown visibility entries in {cfg_file}: {sorted(unknown)}")

    missing_mandatory = MANDATORY_EVALUATOR_ONLY_KEYS - evaluator_only
    if missing_mandatory:
        raise ValueError(
            f"Mandatory protected directories must belong exclusively to evaluator_only: "
            f"{sorted(missing_mandatory)}"
        )

    dir_paths = {key: resolved_root / dirs[key] for key in CANONICAL_DIR_KEYS}

    for eval_key in sorted(evaluator_only):
        for visible_key in sorted(agent_visible):
            if _paths_overlap(dir_paths[eval_key], dir_paths[visible_key]):
                raise ValueError(
                    f"Physical isolation violation in {cfg_file}: evaluator_only '{eval_key}' "
                    f"({dir_paths[eval_key]}) overlaps agent_visible '{visible_key}' "
                    f"({dir_paths[visible_key]})."
                )

    return DataPaths(
        root=resolved_root,
        raw=dir_paths["raw"],
        receptors=dir_paths["receptors"],
        processed=dir_paths["processed"],
        private_gt=dir_paths["private_gt"],
        tool_outputs=dir_paths["tool_outputs"],
        runs=dir_paths["runs"],
        reports=dir_paths["reports"],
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
