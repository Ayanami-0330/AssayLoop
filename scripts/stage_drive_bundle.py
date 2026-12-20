"""Stage the 5 read-only pilot raw CSV files into a clean folder tree for Google Drive upload.

Usage (run locally on Windows):
    python scripts/stage_drive_bundle.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from assayloop.config import get_repo_root, load_data_paths, load_yaml
from assayloop.utils.hashing import verify_data_manifest

DEFAULT_SOURCE_ROOT = Path(r"D:\Agentic DD\Benchmark构建\01_主力拆数据包")


def main() -> int:
    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(
        description="Copy pilot raw CSVs into a gitignored staging folder matching Google Drive layout."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Read-only source directory containing RetroDMTA and OpenADMET–ExpansionRx.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "local_staging" / "AssayLoop_Data",
        help="Local gitignored output directory to upload directly to Google Drive My Drive/.",
    )
    args = parser.parse_args()

    manifest = load_yaml(repo_root / "registry" / "data_manifest.yaml")
    paths = load_data_paths(data_root=args.output_root)
    paths.ensure_dirs()

    print(f"[stage] Source root : {args.source_root}")
    print(f"[stage] Staging root: {paths.root}")

    for entry in manifest["pilot_files"]:
        src = args.source_root / entry["local_source_rel"]
        dst = paths.raw / entry["rel_path"]
        if not src.is_file():
            print(f"[ERROR] Missing source file: {src}", file=sys.stderr)
            return 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  copied -> raw/{entry['rel_path']}")

    print("\n[stage] Verifying staged SHA-256 checksums...")
    results = verify_data_manifest(paths.raw)
    all_ok = True
    for res in results:
        tag = "OK" if res.ok else res.status
        print(f"  [{tag:13s}] {res.file_id:22s} ({res.rel_path})")
        if not res.ok:
            all_ok = False

    if not all_ok:
        print("\n[ERROR] Checksum verification failed!", file=sys.stderr)
        return 1

    print(f"\n[DONE] Ready to upload folder '{paths.root}' directly into Google Drive 'My Drive/'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
