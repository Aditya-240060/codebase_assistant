"""Read-only repository exploration tools with strict path and sensitivity guards."""

import os
import re
from pathlib import Path
from typing import Iterator

from app.models import FileLineMatch, FileSnippet

SKIP_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules", ".sandbox_tmp"})

SENSITIVE_DIR_NAMES = frozenset({".git", ".ssh", ".aws"})
SENSITIVE_EXACT_NAMES = frozenset(
    {
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_xmss",
        "private_key",
        "privkey",
        ".pypirc",
        ".npmrc",
        ".netrc",
        ".htpasswd",
        ".envrc",
    }
)
SENSITIVE_EXTENSIONS = frozenset(
    {".pem", ".key", ".p12", ".pfx", ".ppk", ".jks", ".keystore", ".kdbx"}
)
PRIVATE_KEY_PREFIXES = ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "id_xmss")

_BINARY_PROBE_BYTES = 8192


class PathGuardError(PermissionError, ValueError):
    """Raised when a path escapes the repository root or targets a sensitive file."""


def is_sensitive_relative_path(rel_path: Path) -> bool:
    """Return True if a repository-relative path refers to a blocked sensitive file or dir."""
    parts = rel_path.parts
    for part in parts:
        part_lower = part.lower()
        if part_lower in SENSITIVE_DIR_NAMES:
            return True
        if part_lower == ".env" or part_lower.startswith(".env.") or part_lower == ".envrc":
            return True

    if parts:
        name_lower = rel_path.name.lower()
        if name_lower in SENSITIVE_EXACT_NAMES:
            return True
        if any(name_lower.endswith(ext) for ext in SENSITIVE_EXTENSIONS):
            return True
        if (
            any(name_lower.startswith(prefix) for prefix in PRIVATE_KEY_PREFIXES)
            and not name_lower.endswith(".pub")
        ):
            return True

    return False


def resolve_repo_path(repo_root: str | Path, rel_path: str | Path) -> Path:
    """Resolve a path strictly inside repo_root and block traversal or sensitive targets."""
    if rel_path is None:
        raise ValueError("rel_path must not be None")

    rel_str = os.fspath(rel_path)
    if "\x00" in rel_str:
        raise PathGuardError("Null byte detected in repository path")
    rel_str = rel_str.replace("\\", "/")

    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {root}")

    raw_path = Path(rel_str)
    if not raw_path.is_absolute() and is_sensitive_relative_path(raw_path):
        raise PathGuardError(f"Access to sensitive path blocked: {rel_str}")

    resolved = (root / raw_path).resolve()
    if not resolved.is_relative_to(root):
        raise PathGuardError(f"Path traversal outside repository root blocked: {rel_str}")

    resolved_rel = resolved.relative_to(root)
    if is_sensitive_relative_path(resolved_rel):
        raise PathGuardError(f"Access to sensitive path blocked: {resolved_rel.as_posix()}")

    return resolved


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample[:_BINARY_PROBE_BYTES]


def _iter_repo_files(repo_root: str | Path) -> Iterator[tuple[str, Path]]:
    """Yield (relative_posix_path, resolved_path) for safe, non-ignored repository files."""
    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {root}")

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in SKIP_DIRS and not is_sensitive_relative_path(Path(d))
        )
        for fname in sorted(filenames):
            full_path = Path(dirpath) / fname
            rel_path = full_path.relative_to(root)
            if is_sensitive_relative_path(rel_path):
                continue
            resolved = full_path.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                continue
            resolved_rel = resolved.relative_to(root)
            if is_sensitive_relative_path(resolved_rel):
                continue
            yield rel_path.as_posix(), resolved


def list_files(repo_root: str | Path, max_files: int = 200) -> list[str]:
    """List repository-relative file paths while skipping ignored and sensitive entries."""
    if max_files <= 0:
        return []
    files = sorted(rel_posix for rel_posix, _ in _iter_repo_files(repo_root))
    return files[:max_files]


def search_code(
    repo_root: str | Path,
    pattern: str,
    max_matches: int = 30,
) -> list[FileLineMatch]:
    """Search non-binary repository files for pattern and return exact 1-based line matches."""
    if not pattern or max_matches <= 0:
        return []

    try:
        regex = re.compile(pattern)
    except re.error:
        regex = re.compile(re.escape(pattern))

    matches: list[FileLineMatch] = []
    for rel_posix, resolved in _iter_repo_files(repo_root):
        try:
            with resolved.open("rb") as fb:
                probe = fb.read(_BINARY_PROBE_BYTES)
                if _is_binary_bytes(probe):
                    continue
        except OSError:
            continue

        try:
            with resolved.open("r", encoding="utf-8", errors="replace") as ft:
                for line_no, raw_line in enumerate(ft, start=1):
                    line_text = raw_line.rstrip("\r\n")
                    if regex.search(line_text):
                        matches.append(
                            FileLineMatch(
                                path=rel_posix,
                                line_number=line_no,
                                line_text=line_text,
                            )
                        )
                        if len(matches) >= max_matches:
                            return matches
        except OSError:
            continue

    return matches


def read_file(
    repo_root: str | Path,
    rel_path: str | Path,
    start_line: int = 1,
    end_line: int = 120,
    max_chars: int = 6000,
) -> FileSnippet:
    """Read a line-numbered snippet (`L42: ...`) from a guarded repository file."""
    target = resolve_repo_path(repo_root, rel_path)
    root = Path(repo_root).resolve()
    rel_posix = target.relative_to(root).as_posix()

    if not target.exists():
        raise FileNotFoundError(f"File not found: {rel_posix}")
    if not target.is_file():
        raise IsADirectoryError(f"Path is not a regular file: {rel_posix}")

    if start_line < 1:
        start_line = 1
    if end_line < start_line:
        raise ValueError(f"end_line ({end_line}) must be >= start_line ({start_line})")

    raw_bytes = target.read_bytes()
    if _is_binary_bytes(raw_bytes):
        raise ValueError(f"Cannot read binary file: {rel_posix}")

    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    total_lines = len(lines)

    if total_lines == 0:
        return FileSnippet(
            path=rel_posix,
            start_line=0,
            end_line=0,
            numbered_content="",
            truncated=False,
        )

    if start_line > total_lines:
        return FileSnippet(
            path=rel_posix,
            start_line=start_line,
            end_line=start_line - 1,
            numbered_content="",
            truncated=False,
        )

    if max_chars <= 0:
        return FileSnippet(
            path=rel_posix,
            start_line=start_line,
            end_line=start_line - 1,
            numbered_content="",
            truncated=True,
        )

    window_end = min(end_line, total_lines)
    collected: list[str] = []
    current_len = 0
    actual_end = start_line - 1
    hit_max_chars = False

    for line_no in range(start_line, window_end + 1):
        formatted = f"L{line_no}: {lines[line_no - 1]}"
        sep = 1 if collected else 0
        if current_len + sep + len(formatted) > max_chars:
            if not collected:
                collected.append(formatted[:max_chars])
                actual_end = line_no
            hit_max_chars = True
            break
        collected.append(formatted)
        current_len += sep + len(formatted)
        actual_end = line_no

    truncated = hit_max_chars or (actual_end < total_lines)
    return FileSnippet(
        path=rel_posix,
        start_line=start_line,
        end_line=actual_end,
        numbered_content="\n".join(collected),
        truncated=truncated,
    )
