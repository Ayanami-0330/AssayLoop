"""End-to-end Stage 0 verification for AssayLoop (works both locally and in Google Colab).

Checks:
1. Package import, Python version, and optional GPU availability.
2. Config parsing (configs/paths.yaml, configs/tasks/pilot_tasks.yaml) & ground-truth isolation.
3. Canonical data directory tree creation/verification under ASSAYLOOP_DATA_ROOT.
4. SHA-256 integrity verification of all 5 pilot raw dataset files.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from assayloop import __version__, get_repo_root, load_data_paths, load_pilot_tasks
from assayloop.utils.hashing import verify_data_manifest


def _detect_gpu() -> str:
    if shutil.which("nvidia-smi") is None:
        return "None (CPU runtime — ideal for Stage 0 & Stage 1 to save Colab compute units)"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "Detected (nvidia-smi returned empty)"
    except Exception:
        return "None (CPU runtime)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AssayLoop Stage 0 setup and data manifest.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override ASSAYLOOP_DATA_ROOT (default: env var or Colab Drive path).",
    )
    parser.add_argument(
        "--create-dirs",
        action="store_true",
        default=True,
        help="Ensure canonical subdirectories exist under data root (default: True).",
    )
    parser.add_argument(
        "--allow-missing-raw",
        action="store_true",
        help="Exit 0 even if raw CSV files have not been uploaded yet.",
    )
    args = parser.parse_args()

    print("=" * 68)
    print(f"AssayLoop v{__version__} — Stage 0 Setup Verification")
    print("=" * 68)
    print(f"Repo root : {get_repo_root()}")
    print(f"Python    : {platform.python_version()} ({sys.executable})")
    print(f"GPU       : {_detect_gpu()}")

    paths = load_data_paths(data_root=args.data_root)
    print(f"Data root : {paths.root}")

    if args.create_dirs:
        paths.ensure_dirs()

    print("\n[1/3] Directory layout & ground-truth visibility boundary:")
    for key, directory in paths.all_dirs().items():
        scope = "EVALUATOR_ONLY" if paths.is_evaluator_only(key) else "AGENT_VISIBLE "
        exists = "OK" if directory.is_dir() else "MISSING"
        print(f"  [{exists:7s}] [{scope}] {key:14s} -> {directory}")

    tasks_cfg = load_pilot_tasks()
    protocol = tasks_cfg["protocol"]
    tasks = tasks_cfg["tasks"]
    print(
        f"\n[2/3] Pilot task config: {len(tasks)} tasks "
        f"(budget={protocol['rounds']} rounds x {protocol['batch_size']} = {protocol['total_budget']}): "
        f"{', '.join(tasks.keys())}"
    )

    print("\n[3/3] Raw pilot dataset SHA-256 verification:")
    results = verify_data_manifest(paths.raw)
    passed = 0
    for res in results:
        tag = "OK" if res.ok else res.status
        sha_short = (res.actual_sha256 or "n/a")[:12]
        print(f"  [{tag:13s}] {res.file_id:22s} sha256={sha_short}...  ({res.rel_path})")
        if res.ok:
            passed += 1

    print("=" * 68)
    if passed == len(results):
        print(f"ALL CHECKS PASSED ({passed}/{len(results)} raw files verified).")
        return 0

    msg = f"INCOMPLETE ({passed}/{len(results)} raw files verified)."
    if args.allow_missing_raw:
        print(f"{msg} (--allow-missing-raw set)")
        return 0
    print(f"FAILED: {msg}", file=sys.stderr)
    print(
        f"Hint: upload AssayLoop_Data/raw/... to {paths.raw} and re-run this script.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
