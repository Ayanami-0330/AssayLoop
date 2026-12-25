"""Stage the 5 read-only pilot raw CSV files into a clean folder tree for Google Drive upload.

Usage:
    python scripts/stage_drive_bundle.py --source-root /path/to/raw_bundle
    # Or set ASSAYLOOP_RAW_SOURCE_ROOT in your environment first.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from assayloop.config import get_repo_root, load_data_paths, load_yaml
from assayloop.utils.hashing import verify_data_manifest

ENV_RAW_SOURCE_ROOT = "ASSAYLOOP_RAW_SOURCE_ROOT"


def build_parser(repo_root: Path) -> argparse.ArgumentParser:
    env_source = os.environ.get(ENV_RAW_SOURCE_ROOT, "").strip()
    parser = argparse.ArgumentParser(
        description=(
            "Copy pilot raw CSVs into a gitignored staging folder matching Google Drive layout."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(env_source) if env_source else None,
        help=(
            "Read-only source directory containing RetroDMTA and OpenADMET-ExpansionRx "
            f"(defaults to ${ENV_RAW_SOURCE_ROOT})."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_root / "local_staging" / "AssayLoop_Data",
        help="Local gitignored output directory ready for Google Drive MyDrive/ upload.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    repo_root = get_repo_root()
    args = build_parser(repo_root).parse_args(argv)

    if args.source_root is None:
        print(
            f"[ERROR] Provide --source-root or set {ENV_RAW_SOURCE_ROOT} "
            "to the read-only dataset folder.",
            file=sys.stderr,
        )
        return 1

    manifest_path = repo_root / "registry" / "data_manifest.yaml"
    manifest = load_yaml(manifest_path)
    entries = manifest.get("pilot_files")
    if not isinstance(entries, list) or not entries:
        print(
            f"[ERROR] Manifest {manifest_path} must define a non-empty 'pilot_files' list.",
            file=sys.stderr,
        )
        return 1

    missing_sources = [
        args.source_root / entry["local_source_rel"]
        for entry in entries
        if not (args.source_root / entry["local_source_rel"]).is_file()
    ]
    if missing_sources:
        print("[ERROR] Missing required source files:", file=sys.stderr)
        for missing in missing_sources:
            print(f"  - {missing}", file=sys.stderr)
        return 1

    paths = load_data_paths(data_root=args.output_root)
    paths.ensure_dirs()

    print(f"[stage] Source root : {args.source_root}")
    print(f"[stage] Staging root: {paths.root}")

    for entry in entries:
        src = args.source_root / entry["local_source_rel"]
        dst = paths.raw / entry["rel_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  copied -> raw/{entry['rel_path']}")

    print("\n[stage] Verifying staged SHA-256 checksums...")
    results = verify_data_manifest(paths.raw, manifest_path=manifest_path)
    for res in results:
        print(f"  [{res.status:13s}] {res.file_id:22s} ({res.rel_path})")

    if not all(res.ok for res in results):
        print("\n[ERROR] Checksum verification failed!", file=sys.stderr)
        return 1

    print(f"\n[DONE] Ready to upload folder '{paths.root}' directly into Google Drive 'My Drive/'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
