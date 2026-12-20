"""Stage 0 smoke tests for AssayLoop configuration, ground-truth isolation, and manifest hashing."""

from __future__ import annotations

import json
import re
from pathlib import Path

from assayloop import __version__, get_repo_root, load_data_paths, load_pilot_tasks
from assayloop.config import load_yaml
from assayloop.utils.hashing import sha256_file, verify_data_manifest


def test_package_version_and_repo_root() -> None:
    assert __version__ == "0.1.0"
    root = get_repo_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "configs" / "paths.yaml").is_file()


def test_data_paths_and_ground_truth_isolation(tmp_path: Path) -> None:
    paths = load_data_paths(data_root=tmp_path / "AssayLoop_Data")
    paths.ensure_dirs()

    assert paths.is_evaluator_only("private_gt")
    assert paths.is_evaluator_only("raw")
    assert not paths.is_evaluator_only("processed")
    assert not paths.is_evaluator_only("tool_outputs")
    assert paths.private_gt != paths.processed

    for directory in paths.all_dirs().values():
        assert directory.is_dir()


def test_pilot_tasks_config_matches_protocol() -> None:
    cfg = load_pilot_tasks()
    proto = cfg["protocol"]
    assert proto["rounds"] == 5
    assert proto["batch_size"] == 8
    assert proto["total_budget"] == 40
    assert set(proto["feedback_conditions"]) == {"round_by_round", "first_only", "no_feedback"}

    tasks = cfg["tasks"]
    assert set(tasks.keys()) == {"t1_mmp8", "t2_fxa", "t5_openadmet_hlm"}
    assert tasks["t1_mmp8"]["optimization"]["direction"] == "higher"
    assert tasks["t2_fxa"]["optimization"]["direction"] == "higher"
    assert tasks["t5_openadmet_hlm"]["optimization"]["direction"] == "lower"
    assert tasks["t5_openadmet_hlm"]["optimization"]["unit"] == "mL/min/kg"


def test_data_manifest_schema_and_verification(tmp_path: Path) -> None:
    manifest_path = get_repo_root() / "registry" / "data_manifest.yaml"
    manifest = load_yaml(manifest_path)
    entries = manifest["pilot_files"]
    assert len(entries) == 5

    hex64 = re.compile(r"^[0-9a-f]{64}$")
    for entry in entries:
        assert hex64.match(entry["sha256"])
        assert int(entry["bytes"]) > 0

    # Synthetic manifest verification check (OK / MISSING / HASH_MISMATCH)
    raw_dir = tmp_path / "raw"
    sample = raw_dir / "t1" / "sample.csv"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"SMILES,pIC50\nCCO,5.0\n")
    expected_sha = sha256_file(sample)

    custom_manifest = tmp_path / "manifest.yaml"
    custom_manifest.write_text(
        f"""
pilot_files:
  - id: ok_file
    rel_path: "t1/sample.csv"
    bytes: {sample.stat().st_size}
    sha256: "{expected_sha}"
  - id: missing_file
    rel_path: "t1/missing.csv"
    bytes: 10
    sha256: "{'0' * 64}"
  - id: bad_hash_file
    rel_path: "t1/sample.csv"
    bytes: {sample.stat().st_size}
    sha256: "{'f' * 64}"
""".strip(),
        encoding="utf-8",
    )

    results = {r.file_id: r for r in verify_data_manifest(raw_dir, manifest_path=custom_manifest)}
    assert results["ok_file"].status == "OK"
    assert results["missing_file"].status == "MISSING"
    assert results["bad_hash_file"].status == "HASH_MISMATCH"


def test_colab_bootstrap_notebook_is_valid_json() -> None:
    nb_path = get_repo_root() / "notebooks" / "00_colab_bootstrap.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4
