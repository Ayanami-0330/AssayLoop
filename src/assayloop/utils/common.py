"""Shared formatting, identifier parsing, and package version helpers."""

from __future__ import annotations

import importlib.metadata
import re

_NUMERIC_ID_RE = re.compile(r"(\d+)$")


def parse_numeric_id(record_id: str) -> int:
    """Extract the trailing integer suffix from a sequential compound identifier."""
    match = _NUMERIC_ID_RE.search(record_id.strip())
    if match is None:
        raise ValueError(f"Expected numeric suffix in identifier '{record_id}'.")
    return int(match.group(1))


def package_version(dist_name: str) -> str:
    """Return installed distribution version or 'not_installed' when absent."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def fmt_float(val: float | None, digits: int = 2) -> str:
    """Format an optional floating-point metric cleanly for Markdown tables."""
    return "n/a" if val is None else f"{val:.{digits}f}"


def fmt_pct(ratio: float) -> str:
    """Format a [0, 1] ratio as a percentage with one decimal place."""
    return f"{ratio * 100:.1f}%"
