"""End-to-end Stage 0 verification for AssayLoop (works both locally and in Google Colab).

Checks:
1. Package import, Python version, and optional GPU availability.
2. Config parsing (configs/paths.yaml, configs/tasks/pilot_tasks.yaml) and ground-truth isolation.
3. Canonical data directory tree creation/verification under ASSAYLOOP_DATA_ROOT.
4. SHA-256 and byte-size integrity verification of all 5 pilot raw dataset files.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from assayloop import (
    __version__,
    get_repo_root,
    load_data_paths,
    load_pilot_tasks,
    load_pilot_tools,
)
from assayloop.utils.hashing import verify_data_manifest


def _detect_gpu() -> str:
    if shutil.which("nvidia-smi") is None:
        return "None (CPU runtime — recommended for Stage 0 and Stage 1)"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "Detected (nvidia-smi returned empty output)"
    except (subprocess.SubprocessError, OSError):
        return "None (CPU runtime)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify AssayLoop Stage 0 setup and data manifest."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override ASSAYLOOP_DATA_ROOT (defaults to env var or Colab Drive path).",
    )
    parser.add_argument(
        "--create-dirs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Create missing canonical subdirectories under data root "
            "(use --no-create-dirs to check only)."
        ),
    )
    parser.add_argument(
        "--allow-missing-raw",
        action="store_true",
        help=(
            "Exit 0 when raw CSV files are awaiting upload; "
            "corrupted files and missing directories still fail."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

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
    missing_dirs: list[str] = []
    for key, directory in paths.all_dirs().items():
        scope = paths.visibility_label(key)
        if directory.is_dir():
            exists = "OK"
        else:
            exists = "MISSING"
            missing_dirs.append(key)
        print(f"  [{exists:7s}] [{scope:16s}] {key:18s} -> {directory}")

    tasks_cfg = load_pilot_tasks()
    protocol = tasks_cfg["protocol"]
    tasks = tasks_cfg["tasks"]
    tools_cfg = load_pilot_tools()
    candidate_tools = tools_cfg.get("tools", {})
    print(
        f"\n[2/3] Pilot task config: {len(tasks)} tasks "
        f"(budget={protocol['rounds']}x{protocol['batch_size']}={protocol['total_budget']}): "
        f"{', '.join(tasks.keys())} | Stage 2 candidate tools: {len(candidate_tools)}"
    )

    print("\n[3/3] Raw pilot dataset SHA-256 verification:")
    results = verify_data_manifest(paths.raw)
    ok_results = [res for res in results if res.status == "OK"]
    missing_results = [res for res in results if res.status == "MISSING"]
    corrupted_results = [res for res in results if res.status in {"SIZE_MISMATCH", "HASH_MISMATCH"}]

    for res in results:
        sha_short = (res.actual_sha256 or "n/a")[:12]
        print(f"  [{res.status:13s}] {res.file_id:22s} sha256={sha_short}...  ({res.rel_path})")

    print("=" * 68)
    if missing_dirs:
        print(
            f"FAILED: Missing canonical directories: {', '.join(missing_dirs)}.",
            file=sys.stderr,
        )
        return 1

    if corrupted_results:
        bad_ids = ", ".join(f"{r.file_id} ({r.status})" for r in corrupted_results)
        print(f"FAILED: Corrupted raw dataset files detected: {bad_ids}.", file=sys.stderr)
        return 1

    if missing_results:
        summary = (
            f"{len(ok_results)}/{len(results)} raw files verified, "
            f"{len(missing_results)} awaiting upload."
        )
        if args.allow_missing_raw:
            print(f"PASSED WITH PENDING RAW FILES ({summary})")
            return 0
        print(f"FAILED: INCOMPLETE ({summary})", file=sys.stderr)
        print(
            f"Hint: upload AssayLoop_Data/raw/... to {paths.raw} and re-run this script.",
            file=sys.stderr,
        )
        return 1

    print(f"ALL CHECKS PASSED ({len(ok_results)}/{len(results)} raw files verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
