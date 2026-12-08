"""Prepare 20+ verified real open-source bug-fix issues for Docker sandbox benchmarking."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.sandbox import DEFAULT_SANDBOX_IMAGE, ensure_sandbox_image, run_tests_in_sandbox  # noqa: E402

DEFAULT_REPOS: list[tuple[str, str]] = [
    ("pallets/itsdangerous", "https://github.com/pallets/itsdangerous.git"),
    ("pallets/click", "https://github.com/pallets/click.git"),
    ("pypa/packaging", "https://github.com/pypa/packaging.git"),
    ("pytest-dev/pluggy", "https://github.com/pytest-dev/pluggy.git"),
    ("more-itertools/more-itertools", "https://github.com/more-itertools/more-itertools.git"),
]

DEFAULT_OUTPUT_PATH = _PROJECT_ROOT / "data" / "benchmark_issues.json"
DEFAULT_REPOS_DIR = _PROJECT_ROOT / "repos"

_BUG_KEYWORDS = (
    "fix",
    "bug",
    "error",
    "fail",
    "issue",
    "prevent",
    "avoid",
    "correct",
    "handle",
    "wrong",
    "regression",
    "invalid",
    "missing",
    "preserve",
    "escape",
    "empty",
    "edge",
    "broken",
    "crash",
    "raise",
    "don't",
    "do not",
)

_SKIP_SUBJECT_PREFIXES = (
    "bump ",
    "release ",
    "chore:",
    "docs:",
    "ci:",
    "style:",
    "typing:",
    "mypy",
    "ruff",
    "pre-commit",
    "update pre-commit",
    "merge pull request",
    "merge branch",
)

_DEPENDENCY_FILES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "poetry.lock",
        "pipfile",
        "pipfile.lock",
        "tox.ini",
    }
)


def _run_git(repo_dir: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def clone_or_open_repo(repo_name: str, repo_url: str, repos_dir: Path, depth: int = 300) -> Path:
    """Clone repo into repos_dir if not already present and return its path."""
    repos_dir.mkdir(parents=True, exist_ok=True)
    short_name = repo_name.split("/")[-1]
    target_dir = repos_dir / short_name
    if (target_dir / ".git").exists():
        return target_dir

    if target_dir.exists():
        shutil.rmtree(target_dir)

    subprocess.run(
        ["git", "clone", "--depth", str(depth), repo_url, str(target_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    return target_dir


def _is_test_py(rel_path: str) -> bool:
    p = Path(rel_path)
    if p.suffix != ".py":
        return False
    name = p.name
    if name == "conftest.py":
        return False
    parts = {part.lower() for part in p.parts}
    return ("tests" in parts or "test" in parts or "testing" in parts) and (
        name.startswith("test_") or name.endswith("_test.py")
    )


def _is_source_py(rel_path: str) -> bool:
    p = Path(rel_path)
    if p.suffix != ".py":
        return False
    parts = {part.lower() for part in p.parts}
    if parts & {"tests", "test", "testing", "docs", "doc", "examples", "scripts", "bench", ".github"}:
        return False
    if p.name in {"setup.py", "conftest.py"}:
        return False
    return True


def _is_dependency_or_infra_file(rel_path: str) -> bool:
    p = Path(rel_path)
    name_lower = p.name.lower()
    if name_lower in _DEPENDENCY_FILES or name_lower.startswith("requirements"):
        return True
    return ".github" in p.parts


def _file_exists_in_commit(repo_dir: Path, commit_sha: str, rel_path: str) -> bool:
    proc = _run_git(repo_dir, ["cat-file", "-e", f"{commit_sha}:{rel_path}"], check=False)
    return proc.returncode == 0


def find_candidate_commits(
    repo_dir: Path,
    repo_name: str,
    repo_url: str,
    max_commits: int = 300,
    max_candidates: int = 35,
) -> list[dict[str, Any]]:
    """Scan git history for focused pure-Python bug-fix commits touching source + pytest tests."""
    log_proc = _run_git(
        repo_dir,
        ["log", "--no-merges", f"--max-count={max_commits}", "--pretty=format:%H"],
    )
    shas = [line.strip() for line in log_proc.stdout.splitlines() if line.strip()]

    prioritized: list[dict[str, Any]] = []
    secondary: list[dict[str, Any]] = []

    for fix_sha in shas:
        parents_proc = _run_git(repo_dir, ["rev-list", "--parents", "-n", "1", fix_sha], check=False)
        parts = parents_proc.stdout.strip().split()
        if len(parts) != 2:
            continue
        parent_sha = parts[1]

        msg_proc = _run_git(repo_dir, ["show", "-s", "--format=%s%n%b", fix_sha], check=False)
        raw_msg = msg_proc.stdout.strip()
        if not raw_msg:
            continue
        lines = raw_msg.splitlines()
        subject = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        subj_lower = subject.lower()
        if any(subj_lower.startswith(prefix) for prefix in _SKIP_SUBJECT_PREFIXES):
            continue

        numstat_proc = _run_git(repo_dir, ["diff", "--numstat", parent_sha, fix_sha], check=False)
        if numstat_proc.returncode != 0:
            continue

        src_files: list[str] = []
        test_files: list[str] = []
        src_churn = 0
        test_churn = 0
        skip_commit = False

        for row in numstat_proc.stdout.splitlines():
            cols = row.split("\t")
            if len(cols) != 3:
                continue
            ins_s, del_s, rel_path = cols
            if ins_s == "-" or del_s == "-":
                skip_commit = True
                break
            if _is_dependency_or_infra_file(rel_path):
                skip_commit = True
                break

            churn = int(ins_s) + int(del_s)
            if _is_test_py(rel_path):
                test_files.append(rel_path)
                test_churn += churn
            elif _is_source_py(rel_path):
                src_files.append(rel_path)
                src_churn += churn

        if skip_commit:
            continue
        if not (1 <= len(src_files) <= 2) or len(test_files) != 1:
            continue
        if not (2 <= src_churn <= 80) or test_churn > 120:
            continue

        test_file = test_files[0]
        if not all(_file_exists_in_commit(repo_dir, parent_sha, sf) for sf in src_files):
            continue
        if not _file_exists_in_commit(repo_dir, fix_sha, test_file):
            continue

        desc = subject if not body else f"{subject}\n\n{body[:800]}"
        short_repo = repo_name.split("/")[-1]
        candidate = {
            "issue_id": f"{short_repo}__{fix_sha[:10]}",
            "repo_name": repo_name,
            "repo_url": repo_url,
            "buggy_commit": parent_sha,
            "fix_commit": fix_sha,
            "issue_title": subject,
            "issue_description": desc,
            "test_file": test_file,
            "test_cmd": f"pytest -q {test_file}",
        }

        msg_lower = raw_msg.lower()
        if any(kw in msg_lower for kw in _BUG_KEYWORDS):
            prioritized.append(candidate)
        else:
            secondary.append(candidate)

        if len(prioritized) >= max_candidates:
            break

    combined = prioritized + secondary
    return combined[:max_candidates]


def verify_candidate_in_sandbox(
    repo_dir: Path,
    candidate: dict[str, Any],
    timeout_sec: int = 30,
    image_name: str = DEFAULT_SANDBOX_IMAGE,
) -> tuple[bool, str]:
    """Verify parent+test fails (exit_code=1) and full fix_commit passes inside Docker."""
    wt_parent = Path(tempfile.mkdtemp(prefix="bench_verify_"))
    wt_repo = wt_parent / "wt"

    try:
        add_proc = _run_git(
            repo_dir,
            ["worktree", "add", "--detach", str(wt_repo), candidate["buggy_commit"]],
            check=False,
        )
        if add_proc.returncode != 0:
            return False, f"worktree add failed: {add_proc.stderr.strip()}"

        # Overlay fix_commit's test file onto the buggy parent commit
        test_show = subprocess.run(
            ["git", "-C", str(repo_dir), "show", f"{candidate['fix_commit']}:{candidate['test_file']}"],
            capture_output=True,
            check=False,
        )
        if test_show.returncode != 0:
            return False, "could not read test_file from fix_commit"

        target_test_path = wt_repo / candidate["test_file"]
        target_test_path.parent.mkdir(parents=True, exist_ok=True)
        target_test_path.write_bytes(test_show.stdout)

        buggy_res = run_tests_in_sandbox(
            wt_repo,
            edits=None,
            test_cmd=candidate["test_cmd"],
            timeout_sec=timeout_sec,
            image_name=image_name,
        )
        if buggy_res.timed_out or buggy_res.exit_code != 1:
            return (
                False,
                f"buggy check expected exit_code=1, got exit_code={buggy_res.exit_code} "
                f"timed_out={buggy_res.timed_out}",
            )

        # Now checkout the full fix commit and verify tests pass
        co_proc = _run_git(wt_repo, ["checkout", "--force", candidate["fix_commit"]], check=False)
        if co_proc.returncode != 0:
            return False, f"checkout fix_commit failed: {co_proc.stderr.strip()}"

        fix_res = run_tests_in_sandbox(
            wt_repo,
            edits=None,
            test_cmd=candidate["test_cmd"],
            timeout_sec=timeout_sec,
            image_name=image_name,
        )
        if not fix_res.passed:
            return False, f"fix check failed with exit_code={fix_res.exit_code}"

        return True, "verified"
    finally:
        if wt_repo.exists():
            _run_git(repo_dir, ["worktree", "remove", "--force", str(wt_repo)], check=False)
        shutil.rmtree(wt_parent, ignore_errors=True)


def prepare_benchmark(
    target_count: int = 24,
    per_repo_cap: int = 8,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    repos_dir: Path = DEFAULT_REPOS_DIR,
    image_name: str = DEFAULT_SANDBOX_IMAGE,
) -> list[dict[str, Any]]:
    """Clone repos, scan commits, verify inside Docker, and write benchmark_issues.json."""
    ensure_sandbox_image(image_name)

    verified: list[dict[str, Any]] = []
    for repo_name, repo_url in DEFAULT_REPOS:
        if len(verified) >= target_count:
            break

        print(f"Preparing repository {repo_name}...", flush=True)
        repo_dir = clone_or_open_repo(repo_name, repo_url, repos_dir)
        candidates = find_candidate_commits(repo_dir, repo_name, repo_url)
        print(f"  Found {len(candidates)} candidate commits in {repo_name}", flush=True)

        repo_verified = 0
        for cand in candidates:
            if len(verified) >= target_count or repo_verified >= per_repo_cap:
                break
            ok, reason = verify_candidate_in_sandbox(repo_dir, cand, image_name=image_name)
            if ok:
                verified.append(cand)
                repo_verified += 1
                print(
                    f"  [VERIFIED {len(verified)}/{target_count}] {cand['issue_id']}: {cand['issue_title']}",
                    flush=True,
                )
            else:
                print(f"  [skip] {cand['issue_id']}: {reason}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(verified)} verified issues to {output_path}", flush=True)
    return verified


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare verified open-source benchmark issues.")
    parser.add_argument("--target-count", type=int, default=24, help="Number of verified issues to collect.")
    parser.add_argument("--per-repo-cap", type=int, default=8, help="Max issues per repository.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON file path.")
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR, help="Directory for cloned repos.")
    args = parser.parse_args(argv)

    issues = prepare_benchmark(
        target_count=args.target_count,
        per_repo_cap=args.per_repo_cap,
        output_path=args.output,
        repos_dir=args.repos_dir,
    )
    return 0 if len(issues) >= 20 else 1


if __name__ == "__main__":
    raise SystemExit(main())
