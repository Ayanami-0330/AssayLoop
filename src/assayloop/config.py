"""Configuration and three-tier path isolation utilities for AssayLoop."""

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
        "tool_outputs_smoke",
        "runs",
        "reports",
    }
)

MANDATORY_EVALUATOR_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "raw",
        "receptors",
        "private_gt",
        "tool_outputs_smoke",
    }
)

MANDATORY_API_SERVED_KEYS: frozenset[str] = frozenset(
    {
        "tool_outputs",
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
    """Resolved directory layout under ASSAYLOOP_DATA_ROOT with three-tier isolation."""

    root: Path
    raw: Path
    receptors: Path
    processed: Path
    private_gt: Path
    tool_outputs: Path
    tool_outputs_smoke: Path
    runs: Path
    reports: Path
    agent_visible_keys: frozenset[str]
    api_served_cache_keys: frozenset[str]
    evaluator_only_keys: frozenset[str]

    def all_dirs(self) -> dict[str, Path]:
        return {
            "raw": self.raw,
            "receptors": self.receptors,
            "processed": self.processed,
            "private_gt": self.private_gt,
            "tool_outputs": self.tool_outputs,
            "tool_outputs_smoke": self.tool_outputs_smoke,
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

    def is_api_served_cache(self, key: str) -> bool:
        """Return True if a directory is hosted by the evaluator and served per cand_id."""
        self._validate_dir_key(key)
        return key in self.api_served_cache_keys

    def is_agent_visible(self, key: str) -> bool:
        """Return True if a canonical directory is mounted directly into the agent sandbox."""
        self._validate_dir_key(key)
        return key in self.agent_visible_keys

    def visibility_label(self, key: str) -> str:
        """Return 'EVALUATOR_ONLY', 'API_SERVED_CACHE', or 'AGENT_VISIBLE'."""
        if self.is_evaluator_only(key):
            return "EVALUATOR_ONLY"
        if self.is_api_served_cache(key):
            return "API_SERVED_CACHE"
        return "AGENT_VISIBLE"


def _validate_visibility_tiers(
    cfg_file: Path,
    visibility: dict[str, Any],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    if "api_served_cache" not in visibility:
        raise ValueError(f"Missing required 'api_served_cache' visibility tier in {cfg_file}.")
    agent_visible = frozenset(visibility["agent_visible"])
    api_served = frozenset(visibility["api_served_cache"])
    evaluator_only = frozenset(visibility["evaluator_only"])

    tier_pairs = (
        ("agent_visible", agent_visible, "api_served_cache", api_served),
        ("agent_visible", agent_visible, "evaluator_only", evaluator_only),
        ("api_served_cache", api_served, "evaluator_only", evaluator_only),
    )
    for name_a, set_a, name_b, set_b in tier_pairs:
        overlap = set_a & set_b
        if overlap:
            raise ValueError(
                f"Visibility conflict in {cfg_file} between {name_a} and {name_b}: "
                f"{sorted(overlap)}"
            )

    classified = agent_visible | api_served | evaluator_only
    unclassified = CANONICAL_DIR_KEYS - classified
    if unclassified:
        raise ValueError(f"Unclassified directories in {cfg_file}: {sorted(unclassified)}")

    unknown = classified - CANONICAL_DIR_KEYS
    if unknown:
        raise ValueError(f"Unknown visibility entries in {cfg_file}: {sorted(unknown)}")

    missing_eval = MANDATORY_EVALUATOR_ONLY_KEYS - evaluator_only
    if missing_eval:
        raise ValueError(
            "Mandatory protected directories must belong exclusively to evaluator_only: "
            f"{sorted(missing_eval)}"
        )

    missing_api = MANDATORY_API_SERVED_KEYS - api_served
    if missing_api:
        raise ValueError(
            "Mandatory API-served cache directories must belong exclusively to api_served_cache: "
            f"{sorted(missing_api)}"
        )

    return agent_visible, api_served, evaluator_only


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

    agent_visible, api_served, evaluator_only = _validate_visibility_tiers(
        cfg_file, cfg["visibility"]
    )
    dir_paths = {key: resolved_root / dirs[key] for key in CANONICAL_DIR_KEYS}

    tiers = (
        ("evaluator_only", evaluator_only),
        ("api_served_cache", api_served),
        ("agent_visible", agent_visible),
    )
    for idx, (tier_a, keys_a) in enumerate(tiers):
        for tier_b, keys_b in tiers[idx + 1:]:
            for key_a in sorted(keys_a):
                for key_b in sorted(keys_b):
                    if _paths_overlap(dir_paths[key_a], dir_paths[key_b]):
                        raise ValueError(
                            f"Physical isolation violation in {cfg_file}: "
                            f"{tier_a} '{key_a}' ({dir_paths[key_a]}) overlaps "
                            f"{tier_b} '{key_b}' ({dir_paths[key_b]})."
                        )

    return DataPaths(
        root=resolved_root,
        raw=dir_paths["raw"],
        receptors=dir_paths["receptors"],
        processed=dir_paths["processed"],
        private_gt=dir_paths["private_gt"],
        tool_outputs=dir_paths["tool_outputs"],
        tool_outputs_smoke=dir_paths["tool_outputs_smoke"],
        runs=dir_paths["runs"],
        reports=dir_paths["reports"],
        agent_visible_keys=agent_visible,
        api_served_cache_keys=api_served,
        evaluator_only_keys=evaluator_only,
    )


def load_pilot_tasks(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the declarative pilot task definitions (T1, T2, T5)."""
    repo_root = get_repo_root()
    cfg_file = (
        Path(config_path) if config_path else repo_root / "configs" / "tasks" / "pilot_tasks.yaml"
    )
    return load_yaml(cfg_file)


def _validate_budget_gpu_tier(cfg: dict[str, Any], cfg_file: Path) -> None:
    budget_cfg = cfg.get("budget_and_checkpoint1")
    if not isinstance(budget_cfg, dict):
        raise ValueError(f"Expected 'budget_and_checkpoint1' mapping in {cfg_file}.")
    ref_tier = str(budget_cfg.get("reference_gpu_tier", "")).strip()
    rates = budget_cfg.get("gpu_hourly_cu_rates")
    if not ref_tier:
        raise ValueError(
            f"budget_and_checkpoint1 in {cfg_file} must declare 'reference_gpu_tier'."
        )
    if not isinstance(rates, dict) or ref_tier not in rates:
        available = sorted(rates) if isinstance(rates, dict) else []
        raise ValueError(
            f"reference_gpu_tier '{ref_tier}' in {cfg_file} must exist in "
            f"gpu_hourly_cu_rates ({available})."
        )


def _validate_runtime_timeouts(cfg: dict[str, Any], cfg_file: Path) -> None:
    gates_cfg = cfg.get("gates")
    runtime_cfg = gates_cfg.get("runtime") if isinstance(gates_cfg, dict) else None
    if not isinstance(runtime_cfg, dict):
        raise ValueError(f"Expected 'gates.runtime' mapping in {cfg_file}.")
    for key in (
        "prep_timeout_sec",
        "fast_subprocess_timeout_sec",
        "cofolding_subprocess_timeout_sec",
    ):
        raw_val = runtime_cfg.get(key)
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool) or raw_val <= 0:
            raise ValueError(
                f"gates.runtime.{key} in {cfg_file} must be a positive number."
            )


def load_pilot_tools(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate Stage 2 tool, receptor, gate, and budget specifications."""
    repo_root = get_repo_root()
    cfg_file = (
        Path(config_path) if config_path else repo_root / "configs" / "tools" / "pilot_tools.yaml"
    )
    cfg = load_yaml(cfg_file)
    tools = cfg.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise ValueError(f"Expected non-empty 'tools' mapping in {cfg_file}.")
    for tool_id, spec in tools.items():
        if not isinstance(spec, dict) or not spec.get("env_recipe"):
            raise ValueError(f"Tool '{tool_id}' in {cfg_file} must declare 'env_recipe'.")
        recipe_path = repo_root / str(spec["env_recipe"])
        if not recipe_path.is_file():
            raise FileNotFoundError(
                f"Missing env_recipe '{spec['env_recipe']}' for tool '{tool_id}' "
                f"(resolved to {recipe_path})."
            )
    _validate_budget_gpu_tier(cfg, cfg_file)
    _validate_runtime_timeouts(cfg, cfg_file)
    return cfg
