"""Isolated Docker sandbox execution and gated repository edit helpers."""

import difflib
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional, Sequence

from app.budget import trim_tool_output
from app.models import ProposedEdit, SandboxResult
from app.repo_tools import is_sensitive_relative_path, resolve_repo_path

DEFAULT_SANDBOX_IMAGE = "codebase-sandbox:latest"
_DEFAULT_DOCKERFILE = Path(__file__).resolve().parent.parent / "Dockerfile.sandbox"
_COPY_SKIP_DIRS = frozenset(
    {".venv", "__pycache__", "node_modules", ".sandbox_tmp", ".pytest_cache", ".mypy_cache", ".ssh", ".aws"}
)


def _copy_ignore(_dirpath: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name in _COPY_SKIP_DIRS
        or (name != ".git" and is_sensitive_relative_path(Path(name)))
    }


def _on_rm_error(func, target_path: str, exc: BaseException) -> None:
    if isinstance(exc, PermissionError):
        os.chmod(target_path, 0o700)
        func(target_path)
    else:
        raise exc


def _cleanup_temp_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onexc=_on_rm_error)


def _decode_stream(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _stage_and_apply_edits(
    target_root: Path,
    edits: Optional[Sequence[ProposedEdit]],
    write: bool = True,
) -> tuple[str, list[str]]:
    """Validate and apply ProposedEdits atomically, returning unified diff and modified paths."""
    edit_list = [
        e if isinstance(e, ProposedEdit) else ProposedEdit.model_validate(e)
        for e in (edits or ())
    ]
    if not edit_list:
        return "", []

    root_resolved = target_root.resolve()
    original_texts: dict[Path, str] = {}
    current_texts: dict[Path, str] = {}
    rel_paths: dict[Path, str] = {}
    ordered_targets: list[Path] = []

    for edit in edit_list:
        target = resolve_repo_path(root_resolved, edit.path)
        rel_posix = target.relative_to(root_resolved).as_posix()

        if target in current_texts:
            content = current_texts[target]
        else:
            if target.exists():
                if not target.is_file():
                    raise IsADirectoryError(f"Edit target is not a file: {rel_posix}")
                content = target.read_text(encoding="utf-8")
            else:
                if edit.original_snippet != "":
                    raise FileNotFoundError(f"Target file does not exist for edit: {rel_posix}")
                content = ""
            original_texts[target] = content
            current_texts[target] = content
            rel_paths[target] = rel_posix
            ordered_targets.append(target)

        if edit.original_snippet == "":
            if content != "":
                raise ValueError(
                    f"Empty original_snippet is only allowed for empty or new files: {rel_posix}"
                )
            updated = edit.replacement_snippet
        else:
            occurrences = content.count(edit.original_snippet)
            if occurrences == 0:
                raise ValueError(f"original_snippet not found in {rel_posix}")
            if occurrences > 1:
                raise ValueError(
                    f"original_snippet matched {occurrences} times in {rel_posix}; must be unique"
                )
            updated = content.replace(edit.original_snippet, edit.replacement_snippet, 1)

        current_texts[target] = updated

    diffs: list[str] = []
    modified_paths: list[str] = []
    for target in ordered_targets:
        rel_posix = rel_paths[target]
        modified_paths.append(rel_posix)
        diff_lines = difflib.unified_diff(
            original_texts[target].splitlines(keepends=True),
            current_texts[target].splitlines(keepends=True),
            fromfile=f"a/{rel_posix}",
            tofile=f"b/{rel_posix}",
        )
        diff_text = "".join(diff_lines)
        if diff_text:
            diffs.append(diff_text)

    if write:
        for target in ordered_targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(current_texts[target], encoding="utf-8")

    return "".join(diffs), modified_paths


def ensure_sandbox_image(
    image_name: str = DEFAULT_SANDBOX_IMAGE,
    dockerfile_path: Optional[str | Path] = None,
) -> str:
    """Check whether the sandbox Docker image exists locally, building it if missing."""
    inspect_proc = subprocess.run(
        ["docker", "image", "inspect", image_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if inspect_proc.returncode == 0:
        return image_name

    df_path = Path(dockerfile_path).resolve() if dockerfile_path is not None else _DEFAULT_DOCKERFILE
    if not df_path.exists():
        raise FileNotFoundError(f"Dockerfile.sandbox not found at {df_path}")

    build_proc = subprocess.run(
        ["docker", "build", "-t", image_name, "-f", str(df_path), str(df_path.parent)],
        capture_output=True,
        text=True,
        check=False,
    )
    if build_proc.returncode != 0:
        detail = (build_proc.stderr or build_proc.stdout or "").strip()
        raise RuntimeError(f"Failed to build Docker image '{image_name}': {detail}")

    return image_name


def apply_edits_to_copy(
    repo_root: str | Path,
    edits: Optional[Sequence[ProposedEdit]] = None,
) -> tuple[Path, str]:
    """Copy repo_root into a temporary directory, apply edits there, and return (temp_path, unified_diff)."""
    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {root}")

    temp_dir = Path(tempfile.mkdtemp(prefix="codebase_sandbox_"))
    try:
        shutil.copytree(root, temp_dir, dirs_exist_ok=True, symlinks=True, ignore=_copy_ignore)
        unified_diff, _ = _stage_and_apply_edits(temp_dir, edits, write=True)
        return temp_dir, unified_diff
    except Exception:
        _cleanup_temp_dir(temp_dir)
        raise


def preview_unified_diff(
    repo_root: str | Path,
    edits: Optional[Sequence[ProposedEdit]] = None,
) -> str:
    """Validate edits against repo_root and compute unified diff without modifying any files."""
    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {root}")

    unified_diff, _ = _stage_and_apply_edits(root, edits, write=False)
    return unified_diff


def run_tests_in_sandbox(
    repo_root: str | Path,
    edits: Optional[Sequence[ProposedEdit]] = None,
    test_cmd: str = "pytest -q",
    timeout_sec: int = 30,
    image_name: str = DEFAULT_SANDBOX_IMAGE,
) -> SandboxResult:
    """Run tests against a temporary copy of repo_root inside an offline Docker container."""
    temp_dir, _ = apply_edits_to_copy(repo_root, edits)
    container_name = f"codebase-sandbox-{uuid.uuid4().hex[:12]}"

    docker_cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--memory=256m",
        "--cpus=1",
    ]
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        docker_cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
    docker_cmd.extend(
        [
            "-e",
            "HOME=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONPATH=/workspace/src:/workspace",
            "-v",
            f"{temp_dir}:/workspace",
            "-w",
            "/workspace",
            image_name,
            "sh",
            "-c",
            test_cmd,
        ]
    )
    cmd_str = shlex.join(docker_cmd)
    start = time.monotonic()

    try:
        proc = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 125 and "unable to find image" in (proc.stderr or "").lower():
            ensure_sandbox_image(image_name)
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )

        duration = round(time.monotonic() - start, 4)
        stdout = trim_tool_output(proc.stdout or "", max_chars=4000)
        stderr = trim_tool_output(proc.stderr or "", max_chars=4000)
        return SandboxResult(
            passed=(proc.returncode == 0),
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=False,
            duration_seconds=duration,
            command=cmd_str,
        )
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - start, 4)
        try:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except Exception:
            pass

        raw_out = _decode_stream(exc.stdout)
        raw_err = _decode_stream(exc.stderr)
        if not raw_err:
            raw_err = f"Sandbox command timed out after {timeout_sec}s"
        return SandboxResult(
            passed=False,
            exit_code=-1,
            stdout=trim_tool_output(raw_out, max_chars=4000),
            stderr=trim_tool_output(raw_err, max_chars=4000),
            timed_out=True,
            duration_seconds=duration,
            command=cmd_str,
        )
    finally:
        _cleanup_temp_dir(temp_dir)


def apply_approved_edits(
    repo_root: str | Path,
    edits: Sequence[ProposedEdit],
    approved: bool,
) -> list[str]:
    """Apply ProposedEdits directly to repo_root only when approved is strictly True."""
    if approved is not True:
        raise PermissionError("Edits require explicit human approval (approved=True).")

    root = Path(repo_root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {root}")

    _, modified_paths = _stage_and_apply_edits(root, edits, write=True)
    return modified_paths
