"""Stage 0 tests for config, three-tier isolation, manifest hashing, and CLI scripts."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

import pytest

from assayloop import (
    __version__,
    get_repo_root,
    load_data_paths,
    load_pilot_tasks,
    load_pilot_tools,
)
from assayloop.config import load_yaml
from assayloop.utils.hashing import sha256_file, verify_data_manifest


def _load_script_module(script_name: str) -> ModuleType:
    script_path = get_repo_root() / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(
        f"assayloop_script_{script_path.stem}", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_version_and_repo_root() -> None:
    assert __version__ == "0.1.0"
    root = get_repo_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "configs" / "paths.yaml").is_file()


def test_data_paths_and_three_tier_isolation(tmp_path: Path) -> None:
    paths = load_data_paths(data_root=tmp_path / "AssayLoop_Data")
    paths.ensure_dirs()

    assert paths.is_evaluator_only("private_gt")
    assert paths.is_evaluator_only("raw")
    assert paths.is_evaluator_only("receptors")
    assert paths.is_evaluator_only("tool_outputs_smoke")
    assert paths.is_evaluator_only("runs")
    assert paths.is_evaluator_only("reports")
    assert paths.is_api_served_cache("tool_outputs")
    assert not paths.is_agent_visible("tool_outputs")
    assert paths.is_agent_visible("processed")
    assert paths.visibility_label("private_gt") == "EVALUATOR_ONLY"
    assert paths.visibility_label("tool_outputs_smoke") == "EVALUATOR_ONLY"
    assert paths.visibility_label("tool_outputs") == "API_SERVED_CACHE"
    assert paths.visibility_label("processed") == "AGENT_VISIBLE"
    assert paths.private_gt != paths.processed
    assert paths.tool_outputs != paths.tool_outputs_smoke

    with pytest.raises(KeyError):
        paths.is_evaluator_only("unknown_dir")

    all_dirs = paths.all_dirs()
    assert len(all_dirs) == 8
    for directory in all_dirs.values():
        assert directory.is_dir()


def test_load_data_paths_rejects_broken_isolation_configs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        load_data_paths(data_root="   ")

    unclassified_cfg = tmp_path / "unclassified.yaml"
    unclassified_cfg.write_text(
        """
default_colab_data_root: /content/drive/MyDrive/AssayLoop_Data
directories:
  raw: raw
  receptors: receptors
  processed: processed
  private_gt: private_gt
  tool_outputs: tool_outputs
  tool_outputs_smoke: tool_outputs_smoke
  runs: runs
  reports: reports
visibility:
  agent_visible: [processed]
  api_served_cache: [tool_outputs]
  evaluator_only: [raw, private_gt, receptors, tool_outputs_smoke, runs]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unclassified"):
        load_data_paths(data_root=tmp_path / "data", config_path=unclassified_cfg)

    nested_cfg = tmp_path / "nested.yaml"
    nested_cfg.write_text(
        """
default_colab_data_root: /content/drive/MyDrive/AssayLoop_Data
directories:
  raw: raw
  receptors: receptors
  processed: processed
  private_gt: processed/hidden_gt
  tool_outputs: tool_outputs
  tool_outputs_smoke: tool_outputs_smoke
  runs: runs
  reports: reports
visibility:
  agent_visible: [processed]
  api_served_cache: [tool_outputs]
  evaluator_only: [raw, private_gt, receptors, tool_outputs_smoke, runs, reports]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Physical isolation violation"):
        load_data_paths(data_root=tmp_path / "data", config_path=nested_cfg)

    direct_mount_cfg = tmp_path / "direct_mount_tool_outputs.yaml"
    direct_mount_cfg.write_text(
        """
default_colab_data_root: /content/drive/MyDrive/AssayLoop_Data
directories:
  raw: raw
  receptors: receptors
  processed: processed
  private_gt: private_gt
  tool_outputs: tool_outputs
  tool_outputs_smoke: tool_outputs_smoke
  runs: runs
  reports: reports
visibility:
  agent_visible: [processed, tool_outputs]
  api_served_cache: []
  evaluator_only: [raw, private_gt, receptors, tool_outputs_smoke, runs, reports]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="api_served_cache"):
        load_data_paths(data_root=tmp_path / "data", config_path=direct_mount_cfg)

    nested_cache_cfg = tmp_path / "nested_cache.yaml"
    nested_cache_cfg.write_text(
        """
default_colab_data_root: /content/drive/MyDrive/AssayLoop_Data
directories:
  raw: raw
  receptors: receptors
  processed: processed
  private_gt: private_gt
  tool_outputs: processed/tool_outputs
  tool_outputs_smoke: tool_outputs_smoke
  runs: runs
  reports: reports
visibility:
  agent_visible: [processed]
  api_served_cache: [tool_outputs]
  evaluator_only: [raw, private_gt, receptors, tool_outputs_smoke, runs, reports]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Physical isolation violation"):
        load_data_paths(data_root=tmp_path / "data", config_path=nested_cache_cfg)


def test_pilot_tasks_config_matches_protocol() -> None:
    cfg = load_pilot_tasks()
    proto = cfg["protocol"]
    assert proto["rounds"] == 5
    assert proto["batch_size"] == 8
    assert proto["total_budget"] == 40
    assert set(proto["feedback_conditions"]) == {"round_by_round", "first_only", "no_feedback"}
    assert [spec["seed"] for spec in proto["repeat_seeds"]] == [101, 202, 303]
    assert [spec["repeat_id"] for spec in proto["repeat_seeds"]] == [1, 2, 3]

    tasks = cfg["tasks"]
    assert set(tasks.keys()) == {"t1_mmp8", "t2_fxa", "t5_openadmet_hlm"}
    assert tasks["t1_mmp8"]["optimization"]["direction"] == "higher"
    assert tasks["t1_mmp8"]["optimization"]["hit_threshold"] == 8.5
    assert tasks["t1_mmp8"]["optimization"]["threshold_locked"] is True
    assert tasks["t1_mmp8"]["expected_pool_size"] == 430
    assert tasks["t2_fxa"]["optimization"]["direction"] == "higher"
    assert tasks["t2_fxa"]["optimization"]["hit_threshold"] == 8.5
    assert tasks["t2_fxa"]["optimization"]["threshold_locked"] is True
    assert tasks["t2_fxa"]["expected_pool_size"] == 1015
    t5 = tasks["t5_openadmet_hlm"]
    assert t5["optimization"]["direction"] == "lower"
    assert t5["optimization"]["unit"] == "mL/min/kg"
    assert t5["optimization"]["hit_threshold"] == 4.5
    assert t5["optimization"]["threshold_locked"] is True
    assert t5["expected_pool_size"] == 1010
    assert t5["pool_scope"] == "test_full_1010"
    fixed_vals = [float(x["value"]) for x in t5["optimization"]["fixed_sensitivity_thresholds"]]
    q_levels = [float(x["quantile"]) for x in t5["optimization"]["quantile_sensitivity_levels"]]
    assert fixed_vals == [4.5, 8.6, 18.9]
    assert q_levels == [0.40, 0.50]
    assert "sensitivity_thresholds" not in t5["optimization"]
    cl_cfg = cfg["clustering"]
    assert cl_cfg["primary_family"] == "agg_avg_"
    assert cl_cfg["agglom_cutoffs"] == [0.55, 0.60, 0.65, 0.70, 0.75]
    assert cl_cfg["guardrails"]["min_size_ge_15_cluster_count"] == 5


def test_pilot_tools_config_loads_cleanly(tmp_path: Path) -> None:
    cfg = load_pilot_tools()
    assert cfg["schema_version"] == 1
    stereo = cfg["stereo_enumeration"]
    assert stereo["max_isomers_kept"] == 8
    assert stereo["probe_max_isomers"] == 9
    assert set(stereo["tasks_enabled"]) == {"t1_mmp8", "t2_fxa"}
    assert stereo["tasks_disabled"] == ["t5_openadmet_hlm"]
    gates = cfg["gates"]
    assert gates["redundancy"]["positive_spearman_threshold"] == 0.85
    assert gates["failure_rate"]["cofolding_max"] == 0.15
    assert gates["failure_rate"]["classical_or_admet_max"] == 0.10
    assert cfg["smoke_test"]["redundancy_sample_size"] == 100
    assert cfg["budget_and_checkpoint1"]["total_cu_warning_limit"] == 120.0
    assert cfg["budget_and_checkpoint1"]["reference_gpu_tier"] == "L4"
    assert gates["runtime"]["prep_timeout_sec"] > 0
    assert gates["runtime"]["fast_subprocess_timeout_sec"] > 0
    assert gates["runtime"]["cofolding_subprocess_timeout_sec"] > 0
    assert len(cfg["receptors"]["t1_mmp8"]["candidates"]) == 5
    assert len(cfg["receptors"]["t2_fxa"]["candidates"]) == 3
    assert len(cfg["receptors"]["t2_fxa"]["excluded_pdb_ids"]) == 22
    assert "t5_hist_hlm_lgbm" in cfg["tools"]
    assert cfg["tools"]["t5_hist_hlm_lgbm"]["training_regime"] == "in_domain_historical"
    root = get_repo_root()
    for tool_spec in cfg["tools"].values():
        assert (root / tool_spec["env_recipe"]).is_file()

    broken_cfg = tmp_path / "broken_pilot_tools.yaml"
    broken_cfg.write_text(
        "tools:\n  dummy:\n    env_recipe: configs/envs/tools/does_not_exist.yaml\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="env_recipe"):
        load_pilot_tools(config_path=broken_cfg)

    bad_tier_cfg = tmp_path / "bad_gpu_tier.yaml"
    bad_tier_cfg.write_text(
        "tools:\n"
        "  dummy:\n"
        "    env_recipe: configs/envs/tools/admet_cpu.yaml\n"
        "budget_and_checkpoint1:\n"
        "  reference_gpu_tier: H100\n"
        "  gpu_hourly_cu_rates:\n"
        "    cpu: 0.07\n"
        "    L4: 2.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reference_gpu_tier"):
        load_pilot_tools(config_path=bad_tier_cfg)


def test_data_manifest_schema_and_all_statuses(tmp_path: Path) -> None:
    manifest_path = get_repo_root() / "registry" / "data_manifest.yaml"
    manifest = load_yaml(manifest_path)
    entries = manifest["pilot_files"]
    assert len(entries) == 5

    hex64 = re.compile(r"^[0-9a-f]{64}$")
    for entry in entries:
        assert hex64.match(entry["sha256"])
        assert int(entry["bytes"]) > 0

    raw_dir = tmp_path / "raw"
    sample = raw_dir / "t1" / "sample.csv"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"SMILES,pIC50\nCCO,5.0\n")
    expected_sha = sha256_file(sample)
    actual_size = sample.stat().st_size

    custom_manifest = tmp_path / "manifest.yaml"
    custom_manifest.write_text(
        f"""
pilot_files:
  - id: ok_file
    rel_path: "t1/sample.csv"
    bytes: {actual_size}
    sha256: "{expected_sha}"
  - id: missing_file
    rel_path: "t1/missing.csv"
    bytes: 10
    sha256: "{'0' * 64}"
  - id: wrong_size_file
    rel_path: "t1/sample.csv"
    bytes: {actual_size + 5}
    sha256: "{'e' * 64}"
  - id: bad_hash_file
    rel_path: "t1/sample.csv"
    bytes: {actual_size}
    sha256: "{'f' * 64}"
""".strip(),
        encoding="utf-8",
    )

    results = {r.file_id: r for r in verify_data_manifest(raw_dir, manifest_path=custom_manifest)}
    assert results["ok_file"].status == "OK"
    assert results["missing_file"].status == "MISSING"
    assert results["wrong_size_file"].status == "SIZE_MISMATCH"
    assert results["bad_hash_file"].status == "HASH_MISMATCH"

    empty_manifest = tmp_path / "empty_manifest.yaml"
    empty_manifest.write_text("pilot_files: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        verify_data_manifest(raw_dir, manifest_path=empty_manifest)


def test_verify_setup_cli_flags_and_corruption_guard(tmp_path: Path) -> None:
    verify_setup = _load_script_module("verify_setup.py")
    data_root = tmp_path / "AssayLoop_Data"

    # --no-create-dirs keeps directories absent and fails verification.
    rc_missing_dirs = verify_setup.main(
        ["--data-root", str(data_root), "--no-create-dirs", "--allow-missing-raw"]
    )
    assert rc_missing_dirs == 1
    assert not data_root.exists()

    # Creating directories with --allow-missing-raw passes while raw files await upload.
    rc_pending = verify_setup.main(["--data-root", str(data_root), "--allow-missing-raw"])
    assert rc_pending == 0
    assert (data_root / "private_gt").is_dir()
    assert (data_root / "tool_outputs_smoke").is_dir()

    # A corrupted raw file fails even when --allow-missing-raw is set.
    corrupt_target = data_root / "raw" / "t1_mmp8" / "data.csv"
    corrupt_target.parent.mkdir(parents=True, exist_ok=True)
    corrupt_target.write_bytes(b"corrupted content")
    rc_corrupt = verify_setup.main(["--data-root", str(data_root), "--allow-missing-raw"])
    assert rc_corrupt == 1


def test_stage_drive_bundle_requires_source_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage_script = _load_script_module("stage_drive_bundle.py")
    monkeypatch.delenv("ASSAYLOOP_RAW_SOURCE_ROOT", raising=False)
    rc = stage_script.main(["--output-root", str(tmp_path / "out")])
    assert rc == 1


def test_colab_bootstrap_notebook_uses_safe_env_auth() -> None:
    nb_path = get_repo_root() / "notebooks" / "00_colab_bootstrap.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4

    repo_cell = next(c for c in nb["cells"] if c.get("id") == "cell-repo")
    source = "".join(repo_cell["source"])
    assert "GIT_CONFIG_COUNT" in source
    assert "https://x-access-token:" not in source
    assert "sys.executable" in source


def test_repository_hygiene_passes_and_catches_violations(tmp_path: Path) -> None:
    hygiene = _load_script_module("check_repo_hygiene.py")
    assert hygiene.check_repository(get_repo_root(), use_git_index=False) == []

    # Verify fallback scan (without .git metadata, as on Colab) catches all violation classes.
    bad_src = tmp_path / "src" / "bad.py"
    bad_src.parent.mkdir(parents=True)
    bad_src.write_text(
        "import os, sys\n"
        "def f(x: int) -> int: return x  # type: ignore\n"
        'LABEL = "\u4e2d\u6587" + "' + ("a" * 95) + '"\n',
        encoding="utf-8",
    )
    for rel in (
        "src/cache.a3m",
        "src/weights.npz",
        "src/smartcyp.jar",
    ):
        (tmp_path / rel).write_bytes(b"placeholder")
    smoke_dir = tmp_path / "tool_outputs_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    (smoke_dir / "scores.csv").write_text("a\n1\n", encoding="utf-8")

    # Verify prefix blocking directly via fallback scan on src/ and synthetic path rules.
    assert "tool_outputs_smoke/" in hygiene.FORBIDDEN_PREFIXES
    assert ".a3m" in hygiene.FORBIDDEN_SUFFIXES
    assert ".npz" in hygiene.FORBIDDEN_SUFFIXES
    assert ".jar" in hygiene.FORBIDDEN_SUFFIXES

    errs = hygiene.check_repository(tmp_path, use_git_index=False)
    joined = "\n".join(errs)
    expected_tags = (
        "[english-only]",
        "[no-type-ignore]",
        "[line-length]",
        "[pep8-def]",
        "[pep8-import]",
        "[blocked-artifact]",
    )
    for tag in expected_tags:
        assert tag in joined
    for blocked in ("src/cache.a3m", "src/weights.npz", "src/smartcyp.jar"):
        assert blocked in joined
