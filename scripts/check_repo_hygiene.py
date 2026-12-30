"""Version-controlled repository hygiene checker for AssayLoop.

Runs both as a standalone CLI / Git pre-commit hook and via pytest (including
Colab bundle runs where .git metadata is absent).
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

from assayloop.config import get_repo_root

FORBIDDEN_EXACT = {"AGENTS.md", "GEMINI.md"}
FORBIDDEN_PREFIXES = (
    ".local_docs/",
    "local_staging/",
    "private_gt/",
    "raw/",
    "processed/",
    "receptors/",
    "reports/",
    "runs/",
    "tool_outputs/",
    "tool_outputs_smoke/",
)
FORBIDDEN_SUFFIXES = (
    ".csv",
    ".tsv",
    ".parquet",
    ".feather",
    ".sdf",
    ".mol",
    ".mol2",
    ".pdb",
    ".cif",
    ".mmcif",
    ".pdbqt",
    ".a3m",
    ".npz",
    ".jar",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".pkl",
    ".joblib",
)
TEXT_CHECK_SUFFIXES = (".py", ".yaml", ".yml", ".toml", ".md", ".ipynb")
FALLBACK_SCAN_DIRS = ("src", "scripts", "tests", "configs", "registry", "notebooks")
FALLBACK_SCAN_FILES = ("README.md", "pyproject.toml")
MAX_PY_LINE_LENGTH = 100
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
TYPE_IGNORE_COMMENT_RE = re.compile(r"#\s*type:\s*ignore\b")


def _run_git(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_root), *args],
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _list_repo_files(repo_root: Path, *, use_git_index: bool) -> tuple[list[str], bool]:
    """Return relative POSIX paths to check and whether content comes from Git index."""
    if (repo_root / ".git").exists():
        tracked = [
            p.strip()
            for p in _run_git(repo_root, "ls-files").splitlines()
            if p.strip()
        ]
        if use_git_index:
            staged = [
                p.strip()
                for p in _run_git(
                    repo_root, "diff", "--cached", "--name-only", "--diff-filter=ACM"
                ).splitlines()
                if p.strip()
            ]
            deleted = {
                p.strip()
                for p in _run_git(
                    repo_root, "diff", "--cached", "--name-only", "--diff-filter=D"
                ).splitlines()
                if p.strip()
            }
            return sorted((set(tracked) | set(staged)) - deleted), True
        return sorted(tracked), False

    # Fallback for tarball/Colab environments without .git metadata.
    rel_paths: list[str] = []
    for name in FALLBACK_SCAN_FILES:
        if (repo_root / name).is_file():
            rel_paths.append(name)
    for folder in FALLBACK_SCAN_DIRS:
        base = repo_root / folder
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                rel_paths.append(path.relative_to(repo_root).as_posix())
    return sorted(rel_paths), False


def check_repository(
    repo_root: Path | None = None,
    *,
    use_git_index: bool = False,
) -> list[str]:
    """Validate English-only text, PEP 8 constraints, and artifact isolation across repo."""
    root = (repo_root or get_repo_root()).resolve()
    rel_files, from_index = _list_repo_files(root, use_git_index=use_git_index)
    errors: list[str] = []

    for rel in rel_files:
        norm = rel.replace("\\", "/")
        lower = norm.lower()
        if (
            norm in FORBIDDEN_EXACT
            or norm.startswith(FORBIDDEN_PREFIXES)
            or lower.endswith(FORBIDDEN_SUFFIXES)
        ):
            errors.append(f"[blocked-artifact] '{norm}' must stay local and out of Git.")
            continue

        if not lower.endswith(TEXT_CHECK_SUFFIXES):
            continue

        if from_index:
            content = _run_git(root, "show", f":{norm}")
        else:
            target = root / norm
            if not target.is_file():
                continue
            content = target.read_text(encoding="utf-8", errors="replace")

        lines = content.splitlines()
        for lineno, text in enumerate(lines, start=1):
            if CJK_RE.search(text):
                errors.append(
                    f"[english-only] {norm}:{lineno} contains Chinese text; "
                    "keep all Git-tracked repository assets in English."
                )
                break

        if lower.endswith(".py"):
            for lineno, text in enumerate(lines, start=1):
                if len(text) > MAX_PY_LINE_LENGTH:
                    errors.append(
                        f"[line-length] {norm}:{lineno} has {len(text)} chars "
                        f"(limit {MAX_PY_LINE_LENGTH})."
                    )
            try:
                tokens = tokenize.generate_tokens(io.StringIO(content).readline)
                for tok in tokens:
                    if tok.type == tokenize.COMMENT and TYPE_IGNORE_COMMENT_RE.search(tok.string):
                        errors.append(
                            f"[no-type-ignore] {norm}:{tok.start[0]} uses a type-ignore comment."
                        )
                tree = ast.parse(content, filename=norm)
            except (SyntaxError, tokenize.TokenError) as exc:
                errors.append(f"[syntax-error] {norm}: {exc}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.lineno == node.end_lineno:
                        errors.append(
                            f"[pep8-def] {norm}:{node.lineno} single-line def '{node.name}'."
                        )
                elif isinstance(node, ast.Import) and len(node.names) > 1:
                    errors.append(f"[pep8-import] {norm}:{node.lineno} comma-separated import.")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify AssayLoop repository hygiene rules.")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Read file contents from the Git staging index (for pre-commit hooks).",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    errors = check_repository(repo_root=args.repo_root, use_git_index=args.staged)
    if errors:
        print("AssayLoop repository hygiene check failed:", file=sys.stderr)
        for msg in errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
