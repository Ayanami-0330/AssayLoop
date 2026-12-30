"""Sanitization, header stripping, whitelist PDB cleaning, and bundle audit checks.

Uses strictly Python standard library plus assayloop schema helpers so every security
and integrity check executes cleanly on lightweight local Windows environments.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from assayloop.tools.schema import (
    ToolOutputBundle,
    expected_pose_filenames,
    load_dev_train_inchikeys,
    load_sanitizer_blacklist_tokens,
    read_tool_output_bundle,
)

_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
_TRACEBACK_RE = re.compile(r"traceback \(most recent call last\)|file \"[^\"]+\.py\"", re.I)
_UNIX_PATH_RE = re.compile(r"/(?:content|opt|usr|home|tmp)/[A-Za-z0-9_./-]+")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[A-Za-z0-9_\\./-]+")
_CIF_METADATA_PREFIXES = (
    "_entry.id",
    "_struct.",
    "_struct_keywords.",
    "_entity.",
    "_entity_poly.",
    "_entity_src",
    "_citation",
    "_audit_author",
    "_database_2",
    "_cell.",
    "_symmetry.",
    "_exptl.",
    "_refine.",
)
_MIN_RAW_TOKEN_LEN = 4


def _is_cif_metadata_tag(line: str) -> bool:
    lower = line.strip().lower()
    return any(lower.startswith(prefix) for prefix in _CIF_METADATA_PREFIXES)


def _alnum_boundary_hit(token: str, text: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])"
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def build_forbidden_token_set(
    *,
    private_gt_dir: Path | str | None,
    task_id: str,
    static_terms: Sequence[str] = (),
    pdb_ids: Sequence[str] = (),
    censor_tokens: Sequence[str] = (),
) -> dict[str, list[str]]:
    """Build categorized forbidden strings strictly for sanitization scanning."""
    provenance_tokens: set[str] = set()
    if private_gt_dir is not None:
        raw_map = load_sanitizer_blacklist_tokens(private_gt_dir, task_id)
        for values in raw_map.values():
            for val in values:
                cleaned = val.strip()
                if len(cleaned) >= _MIN_RAW_TOKEN_LEN:
                    provenance_tokens.add(cleaned)
    return {
        "provenance": sorted(provenance_tokens),
        "static_terms": sorted({t.strip().lower() for t in static_terms if t.strip()}),
        "pdb_ids": sorted({p.strip().upper() for p in pdb_ids if len(p.strip()) == 4}),
        "censor_tokens": sorted({c.strip().lower() for c in censor_tokens if c.strip()}),
    }


def _strip_single_sdf_block(block: Sequence[str], molecule_id: str) -> list[str]:
    if len(block) < 4:
        return list(block)
    cleaned = [molecule_id, "", "", block[3]]
    for line in block[4:]:
        cleaned.append(line)
        if line.strip() == "M  END":
            break
    if any(line.strip() == "$$$$" for line in block):
        cleaned.append("$$$$")
    return cleaned


def strip_sdf_header(sdf_text: str, molecule_id: str) -> str:
    """Replace SDF title/metadata headers and remove third-party property blocks after M  END."""
    lines = sdf_text.splitlines()
    if len(lines) < 4:
        raise ValueError("SDF content has fewer than 4 header lines.")
    out_blocks: list[str] = []
    block: list[str] = []
    for line in lines:
        block.append(line)
        if line.strip() == "$$$$":
            out_blocks.extend(_strip_single_sdf_block(block, molecule_id))
            block = []
    if block:
        out_blocks.extend(_strip_single_sdf_block(block, molecule_id))
    return "\n".join(out_blocks) + "\n"


def _consume_cif_loop(lines: Sequence[str], start_idx: int) -> tuple[list[str], bool, int]:
    """Read one mmCIF loop block, stopping on '#', 'loop_', or a new non-loop tag."""
    headers: list[str] = []
    idx = start_idx + 1
    while idx < len(lines) and lines[idx].strip().startswith("_"):
        headers.append(lines[idx])
        idx += 1
    is_meta = any(_is_cif_metadata_tag(h) for h in headers)
    body: list[str] = []
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped == "#":
            body.append(lines[idx])
            idx += 1
            break
        if stripped == "loop_" or stripped.startswith("data_"):
            break
        if stripped.startswith("_") and not _is_cif_metadata_tag(stripped):
            break
        body.append(lines[idx])
        idx += 1
    return ["loop_", *headers, *body], is_meta, idx


def _consume_cif_semicolon_block(lines: Sequence[str], start_idx: int) -> tuple[list[str], int]:
    block = [lines[start_idx]]
    idx = start_idx + 1
    while idx < len(lines):
        block.append(lines[idx])
        is_end = lines[idx].startswith(";")
        idx += 1
        if is_end:
            break
    return block, idx


def _consume_cif_single_tag(
    lines: Sequence[str],
    start_idx: int,
) -> tuple[list[str], int]:
    """Read a single mmCIF metadata tag plus any next-line value or semicolon text block."""
    head = lines[start_idx]
    if len(head.strip().split(None, 1)) > 1 or start_idx + 1 >= len(lines):
        return [head], start_idx + 1
    nxt_idx = start_idx + 1
    nxt = lines[nxt_idx]
    if nxt.startswith(";"):
        semicolon_block, end_idx = _consume_cif_semicolon_block(lines, nxt_idx)
        return [head, *semicolon_block], end_idx
    nxt_stripped = nxt.strip()
    if nxt_stripped in {"", "#", "loop_"} or nxt_stripped.startswith(("data_", "_")):
        return [head], nxt_idx
    return [head, nxt], nxt_idx + 1


def strip_cif_headers(cif_text: str, molecule_id: str) -> str:
    """Remove identifying mmCIF metadata while keeping coordinates even without '#' dividers."""
    lines = cif_text.splitlines()
    out_lines: list[str] = [f"data_{molecule_id}"]
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.startswith("data_"):
            idx += 1
            continue
        if stripped == "loop_":
            block, is_meta, idx = _consume_cif_loop(lines, idx)
            if not is_meta:
                out_lines.extend(block)
            continue
        if _is_cif_metadata_tag(stripped):
            _, idx = _consume_cif_single_tag(lines, idx)
            continue
        out_lines.append(lines[idx])
        idx += 1
    return "\n".join(out_lines) + "\n"


def _pdb_occupancy(line: str) -> float:
    if len(line) < 60:
        return 1.0
    raw = line[54:60].strip()
    return float(raw) if raw else 1.0


def _altloc_priority(altloc: str) -> int:
    if altloc == " ":
        return 0
    if altloc == "A":
        return 1
    return 2 + ord(altloc)


def select_highest_occupancy_pdb_lines(atom_lines: Sequence[str]) -> list[str]:
    """Deduplicate alternate-conformation PDB lines by keeping the highest-occupancy record."""
    winners: dict[tuple[str, str, str, str, str, str], tuple[float, int, int, str]] = {}
    for order, line in enumerate(atom_lines):
        rec = line[:6].strip()
        alt = line[16:17] if len(line) >= 17 else " "
        key = (
            rec,
            line[21:22] if len(line) >= 22 else " ",
            line[22:26] if len(line) >= 26 else "",
            line[26:27] if len(line) >= 27 else " ",
            line[17:20] if len(line) >= 20 else "",
            line[12:16] if len(line) >= 16 else "",
        )
        rank = (_pdb_occupancy(line), -_altloc_priority(alt), -order)
        prev = winners.get(key)
        if prev is None or rank > (prev[0], prev[1], prev[2]):
            cleared = (line[:16] + " " + line[17:]) if len(line) >= 17 else line
            winners[key] = (rank[0], rank[1], rank[2], cleared)
    ordered = sorted(winners.values(), key=lambda item: -item[2])
    return [item[3] for item in ordered]


def _pdb_chain_allowed(line: str, allowed_ch: set[str] | None) -> bool:
    if allowed_ch is None:
        return True
    chain = line[21:22].strip() if len(line) >= 22 else ""
    return chain in allowed_ch


def _classify_pdb_record(
    line: str,
    allowed_het: set[str],
    allowed_ch: set[str] | None,
) -> str:
    rec = line[:6].strip()
    if rec == "END":
        return "end"
    if rec == "TER":
        return "ter"
    if not _pdb_chain_allowed(line, allowed_ch):
        return "drop"
    if rec == "ATOM":
        return "atom"
    if rec == "HETATM":
        resname = line[17:20].strip().upper() if len(line) >= 20 else ""
        return "hetatm" if resname in allowed_het else "drop"
    return "drop"


def _record_ter_line(
    line: str,
    atoms_by_chain: Mapping[str, list[str]],
    ter_by_chain: dict[str, str],
    current_chain: str | None,
) -> None:
    ch = line[21:22].strip() if len(line) >= 22 else ""
    target_ch = ch if ch in atoms_by_chain else (current_chain if not ch else None)
    if target_ch is not None and target_ch in atoms_by_chain and target_ch not in ter_by_chain:
        ter_by_chain[target_ch] = line


def _group_pdb_records(
    pdb_text: str,
    allowed_het: set[str],
    allowed_ch: set[str] | None,
) -> tuple[list[str], dict[str, list[str]], dict[str, str], list[str]]:
    chain_order: list[str] = []
    atoms_by_chain: dict[str, list[str]] = {}
    ter_by_chain: dict[str, str] = {}
    hetatm_lines: list[str] = []
    current_chain: str | None = None
    for line in pdb_text.splitlines():
        kind = _classify_pdb_record(line, allowed_het, allowed_ch)
        if kind == "end":
            break
        if kind == "atom":
            ch = line[21:22].strip() if len(line) >= 22 else ""
            if ch not in atoms_by_chain:
                chain_order.append(ch)
                atoms_by_chain[ch] = []
            atoms_by_chain[ch].append(line)
            current_chain = ch
        elif kind == "ter":
            _record_ter_line(line, atoms_by_chain, ter_by_chain, current_chain)
        elif kind == "hetatm":
            hetatm_lines.append(line)
        elif line[:6].strip() == "ATOM":
            current_chain = None
    return chain_order, atoms_by_chain, ter_by_chain, hetatm_lines


def sanitize_pdb_whitelist(
    pdb_text: str,
    *,
    allowed_het_resnames: Collection[str],
    allowed_chains: Collection[str] | None = None,
) -> str:
    """Retain strictly ATOM, whitelisted metal HETATM, chain-aligned TER, and END records."""
    allowed_het = {name.strip().upper() for name in allowed_het_resnames}
    allowed_ch = {ch.strip() for ch in allowed_chains} if allowed_chains is not None else None
    chain_order, atoms_by_chain, ter_by_chain, hetatm_lines = _group_pdb_records(
        pdb_text, allowed_het, allowed_ch
    )
    cleaned: list[str] = []
    for ch in chain_order:
        cleaned.extend(select_highest_occupancy_pdb_lines(atoms_by_chain[ch]))
        cleaned.append(ter_by_chain.get(ch, "TER"))
    cleaned.extend(select_highest_occupancy_pdb_lines(hetatm_lines))
    cleaned.append("END")
    return "\n".join(cleaned) + "\n"


def _strip_exempt_json_keys(obj: Any, exempt_keys: Collection[str]) -> Any:
    exempt = set(exempt_keys)
    if isinstance(obj, dict):
        return {
            key: _strip_exempt_json_keys(val, exempt)
            for key, val in obj.items()
            if key not in exempt
        }
    if isinstance(obj, list):
        return [_strip_exempt_json_keys(item, exempt) for item in obj]
    return obj


def _scan_static_and_censor_terms(
    text: str,
    lower: str,
    forbidden: Mapping[str, Sequence[str]],
    source_label: str,
) -> list[str]:
    hits: list[str] = []
    for term in forbidden.get("static_terms", ()):
        # Alphanumeric tokens use boundaries so InChIKeys like '-FXAWDEMLSA-' stay clean.
        matched = _alnum_boundary_hit(term, text) if term.isalnum() else (term in lower)
        if matched:
            hits.append(f"{source_label}: forbidden static term '{term}'")
    for token in forbidden.get("censor_tokens", ()):
        if token in lower:
            hits.append(f"{source_label}: forbidden censor token '{token}'")
    return hits


def _scan_patterns(text: str, source_label: str, *, check_paths: bool) -> list[str]:
    hits: list[str] = []
    date_match = _ISO_DATE_RE.search(text)
    if date_match:
        hits.append(f"{source_label}: leaked ISO date '{date_match.group(0)}'")
    if _TRACEBACK_RE.search(text):
        hits.append(f"{source_label}: leaked Python traceback or source filename")
    if check_paths:
        unix_match = _UNIX_PATH_RE.search(text)
        if unix_match:
            hits.append(f"{source_label}: leaked Unix path '{unix_match.group(0)}'")
        win_match = _WIN_PATH_RE.search(text)
        if win_match:
            hits.append(f"{source_label}: leaked Windows path '{win_match.group(0)}'")
    return hits


def scan_text_for_leaks(
    text: str,
    forbidden: Mapping[str, Sequence[str]],
    *,
    source_label: str,
    check_paths: bool = True,
) -> list[str]:
    """Scan serialized text for provenance IDs, PDB IDs, dates, paths, or tracebacks."""
    lower = text.lower()
    findings = _scan_static_and_censor_terms(text, lower, forbidden, source_label)
    for raw_tok in forbidden.get("provenance", ()):
        if raw_tok.lower() in lower:
            findings.append(f"{source_label}: leaked provenance identifier '{raw_tok}'")
    for pdb_id in forbidden.get("pdb_ids", ()):
        if _alnum_boundary_hit(pdb_id, text):
            findings.append(f"{source_label}: leaked PDB identifier '{pdb_id}'")
    findings.extend(_scan_patterns(text, source_label, check_paths=check_paths))
    return findings


def _extract_sdf_scannable_text(sdf_text: str) -> str:
    """Extract SDF header lines (0-2) plus all property lines after M  END."""
    extracted: list[str] = []
    line_in_block = 0
    in_props = False
    for line in sdf_text.splitlines():
        if line.strip() == "$$$$":
            line_in_block = 0
            in_props = False
            continue
        if line_in_block < 3 or in_props:
            extracted.append(line)
        if line.strip() == "M  END":
            in_props = True
        line_in_block += 1
    return "\n".join(extracted)


def _extract_cif_scannable_text(cif_text: str) -> str:
    """Extract data_ headers, single-tag metadata (including multiline), and metadata loops."""
    lines = cif_text.splitlines()
    extracted: list[str] = []
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.startswith("data_"):
            extracted.append(lines[idx])
            idx += 1
            continue
        if _is_cif_metadata_tag(stripped):
            block, idx = _consume_cif_single_tag(lines, idx)
            extracted.extend(block)
            continue
        if stripped == "loop_":
            block, is_meta, idx = _consume_cif_loop(lines, idx)
            if is_meta:
                extracted.extend(block)
            continue
        idx += 1
    return "\n".join(extracted)


def _check_single_row_poses(
    poses_dir: Path,
    inchikey_27: str,
    status: str,
    pose_format: str,
    expected_all: set[str],
) -> list[str]:
    issues: list[str] = []
    for fname in expected_pose_filenames(inchikey_27, pose_format):
        target = poses_dir / fname
        if status == "ok":
            expected_all.add(fname)
            if not target.is_file():
                issues.append(f"Missing pose file for ok row {inchikey_27}: {fname}")
            elif target.stat().st_size == 0:
                issues.append(f"Empty pose file for ok row {inchikey_27}: {fname}")
        elif target.exists():
            issues.append(f"Leftover pose file for failed row {inchikey_27}: {fname}")
    return issues


def _check_pose_consistency(bundle: ToolOutputBundle) -> list[str]:
    poses_dir = bundle.bundle_dir / "poses"
    if bundle.pose_format == "none":
        if poses_dir.is_dir():
            extras = sorted(p.name for p in poses_dir.iterdir() if p.is_file())
            return [f"Unexpected pose files for non-3D tool: {extras[:5]}"] if extras else []
        return []

    issues: list[str] = []
    expected_all: set[str] = set()
    for row in bundle.rows:
        issues.extend(
            _check_single_row_poses(
                poses_dir, row.inchikey_27, row.status, bundle.pose_format, expected_all
            )
        )
    if poses_dir.is_dir():
        orphans = sorted({p.name for p in poses_dir.iterdir() if p.is_file()} - expected_all)
        if orphans:
            issues.append(f"Orphan pose files detected in poses/: {orphans[:10]}")
    return issues


def _check_row_membership(
    actual_keys: Sequence[str],
    expected_inchikeys: Collection[str],
    *,
    formal_mode: bool,
    expected_formal_count: int | None,
) -> list[str]:
    issues: list[str] = []
    actual_set = set(actual_keys)
    expected_set = set(expected_inchikeys)
    if len(actual_keys) != len(actual_set):
        issues.append("Duplicate inchikey_27 entries detected in scores.csv.")
    missing = expected_set - actual_set
    extra = actual_set - expected_set
    if missing:
        issues.append(f"Missing {len(missing)} expected inchikey_27 rows.")
    if extra:
        issues.append(f"Found {len(extra)} unexpected inchikey_27 rows.")
    if (
        formal_mode
        and expected_formal_count is not None
        and len(actual_keys) != expected_formal_count
    ):
        issues.append(
            f"Formal row count mismatch: expected={expected_formal_count}, "
            f"actual={len(actual_keys)}."
        )
    return issues


def _scan_pose_directory(
    poses_dir: Path,
    forbidden_tokens: Mapping[str, Sequence[str]],
) -> list[str]:
    if not poses_dir.is_dir():
        return []
    issues: list[str] = []
    for pose_file in sorted(p for p in poses_dir.iterdir() if p.is_file()):
        raw = pose_file.read_text(encoding="utf-8", errors="replace")
        suffix = pose_file.suffix.lower()
        if suffix == ".sdf":
            payload = _extract_sdf_scannable_text(raw)
        elif suffix == ".cif":
            payload = _extract_cif_scannable_text(raw)
        else:
            continue
        issues.extend(
            scan_text_for_leaks(payload, forbidden_tokens, source_label=f"poses/{pose_file.name}")
        )
    return issues


def _scan_optional_details(
    root: Path,
    forbidden_tokens: Mapping[str, Sequence[str]],
) -> list[str]:
    details_path = root / "details.json"
    if not details_path.is_file():
        return []
    return scan_text_for_leaks(
        details_path.read_text(encoding="utf-8", errors="replace"),
        forbidden_tokens,
        source_label="details.json",
        check_paths=True,
    )


def audit_tool_output_bundle(
    bundle_dir: Path | str,
    *,
    expected_inchikeys: Collection[str],
    forbidden_tokens: Mapping[str, Sequence[str]],
    manifest_exempt_keys: Sequence[str] = (),
    formal_mode: bool = False,
    expected_formal_count: int | None = None,
    private_gt_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full integrity, row-count, pose-consistency, and leak scans on a tool bundle."""
    root = Path(bundle_dir)
    bundle = read_tool_output_bundle(root, verify_sha256=True)
    actual_keys = [row.inchikey_27 for row in bundle.rows]
    issues = _check_row_membership(
        actual_keys,
        expected_inchikeys,
        formal_mode=formal_mode,
        expected_formal_count=expected_formal_count,
    )

    dev_overlap: list[str] = []
    if bundle.task_id == "t5_openadmet_hlm" and private_gt_dir is not None:
        dev_overlap = sorted(set(actual_keys) & load_dev_train_inchikeys(private_gt_dir))
        if dev_overlap:
            issues.append(
                f"Detected {len(dev_overlap)} dev_train_3759 keys mixed into T5 tool outputs."
            )

    issues.extend(_check_pose_consistency(bundle))
    scores_text = (root / "scores.csv").read_text(encoding="utf-8")
    issues.extend(scan_text_for_leaks(scores_text, forbidden_tokens, source_label="scores.csv"))
    scrubbed_manifest = _strip_exempt_json_keys(bundle.manifest, manifest_exempt_keys)
    issues.extend(
        scan_text_for_leaks(
            json.dumps(scrubbed_manifest, ensure_ascii=False),
            forbidden_tokens,
            source_label="manifest.json",
            check_paths=True,
        )
    )
    issues.extend(_scan_optional_details(root, forbidden_tokens))
    issues.extend(_scan_pose_directory(root / "poses", forbidden_tokens))
    return {
        "passed": len(issues) == 0,
        "task_id": bundle.task_id,
        "tool_id": bundle.tool_id,
        "row_count": len(bundle.rows),
        "n_ok": sum(1 for r in bundle.rows if r.status == "ok"),
        "n_failed": sum(1 for r in bundle.rows if r.status == "failed"),
        "formal_mode": formal_mode,
        "dev_train_overlap_count": len(dev_overlap),
        "issues": issues,
    }
