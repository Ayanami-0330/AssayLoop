"""Deterministic SHA-256 hashing and raw dataset manifest verification."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from assayloop.config import get_repo_root, load_yaml

ManifestStatus = Literal["OK", "MISSING", "SIZE_MISMATCH", "HASH_MISMATCH"]


def sha256_file(path: Path | str, chunk_size: int = 65536) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ManifestCheckResult:
    file_id: str
    rel_path: str
    expected_sha256: str
    actual_sha256: str | None
    expected_bytes: int
    actual_bytes: int | None
    status: ManifestStatus

    @property
    def ok(self) -> bool:
        return self.status == "OK"


def verify_data_manifest(
    raw_dir: Path | str,
    manifest_path: Path | str | None = None,
) -> list[ManifestCheckResult]:
    """Verify every pilot raw dataset file under raw_dir against registry/data_manifest.yaml."""
    raw_root = Path(raw_dir)
    mf_path = (
        Path(manifest_path)
        if manifest_path
        else get_repo_root() / "registry" / "data_manifest.yaml"
    )
    manifest = load_yaml(mf_path)
    entries = manifest.get("pilot_files")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest {mf_path} must define a non-empty 'pilot_files' list.")

    results: list[ManifestCheckResult] = []

    for entry in entries:
        rel_path = entry["rel_path"]
        target = raw_root / rel_path
        expected_sha = entry["sha256"].lower()
        expected_bytes = int(entry["bytes"])

        if not target.is_file():
            results.append(
                ManifestCheckResult(
                    file_id=entry["id"],
                    rel_path=rel_path,
                    expected_sha256=expected_sha,
                    actual_sha256=None,
                    expected_bytes=expected_bytes,
                    actual_bytes=None,
                    status="MISSING",
                )
            )
            continue

        actual_bytes = target.stat().st_size
        actual_sha = sha256_file(target)

        if actual_bytes != expected_bytes:
            status: ManifestStatus = "SIZE_MISMATCH"
        elif actual_sha != expected_sha:
            status = "HASH_MISMATCH"
        else:
            status = "OK"

        results.append(
            ManifestCheckResult(
                file_id=entry["id"],
                rel_path=rel_path,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
                expected_bytes=expected_bytes,
                actual_bytes=actual_bytes,
                status=status,
            )
        )

    return results
