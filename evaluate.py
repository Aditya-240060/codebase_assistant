"""Benchmark evaluation runner and baseline-vs-enhanced harness comparison tool."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from app.agent import run_agent
from app.models import AgentRunResult, SandboxResult
from app.sandbox import run_tests_in_sandbox

_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ISSUES_PATH = _PROJECT_ROOT / "data" / "benchmark_issues.json"
DEFAULT_REPOS_DIR = _PROJECT_ROOT / "repos"
DEFAULT_OUTPUT_PATH = Path("eval_results.json")


def _run_git(
    repo_dir: Path,
    args: list[str],
    *,
    check: bool = True,
    text: bool = True,
) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=text,
        check=check,
    )


def ensure_repo_cloned(repo_name: str, repo_url: str, repos_dir: Path) -> Path:
    """Return local clone path under repos_dir, cloning repo_url if not already present."""
    repos_dir.mkdir(parents=True, exist_ok=True)
    short_name = repo_name.split("/")[-1]
    repo_dir = repos_dir / short_name
    if (repo_dir / ".git").exists():
        return repo_dir

    if repo_dir.exists():
        shutil.rmtree(repo_dir)

    subprocess.run(
        ["git", "clone", "--depth", "350", repo_url, str(repo_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    return repo_dir


def prepare_issue_workspace(issue: dict[str, Any], repos_dir: Path) -> tuple[Path, Path, Path]:
    """Create an isolated worktree at buggy_commit with the regression test overlaid."""
    repo_dir = ensure_repo_cloned(issue["repo_name"], issue["repo_url"], repos_dir)
    wt_parent = Path(tempfile.mkdtemp(prefix=f"eval_{issue['issue_id']}_"))
    wt_repo = wt_parent / "repo"

    try:
        _run_git(
            repo_dir,
            ["worktree", "add", "--detach", str(wt_repo), issue["buggy_commit"]],
            check=True,
        )
        test_blob = _run_git(
            repo_dir,
            ["show", f"{issue['fix_commit']}:{issue['test_file']}"],
            check=True,
            text=False,
        )
        test_target = wt_repo / issue["test_file"]
        test_target.parent.mkdir(parents=True, exist_ok=True)
        test_target.write_bytes(test_blob.stdout)
        return repo_dir, wt_parent, wt_repo
    except Exception:
        cleanup_issue_workspace(repo_dir, wt_parent, wt_repo)
        raise


def cleanup_issue_workspace(repo_dir: Path, wt_parent: Path, wt_repo: Path) -> None:
    """Remove temporary worktree and directory without modifying the base repository."""
    if wt_repo.exists():
        _run_git(repo_dir, ["worktree", "remove", "--force", str(wt_repo)], check=False)
    if wt_parent.exists():
        shutil.rmtree(wt_parent, ignore_errors=True)


def build_issue_prompt(issue: dict[str, Any]) -> str:
    """Build a fix-mode prompt from issue metadata without revealing the fix commit."""
    return (
        f"Fix the bug in this repository.\n"
        f"Issue Title: {issue['issue_title']}\n"
        f"Description:\n{issue['issue_description']}\n\n"
        f"Failing regression test file: {issue['test_file']}\n"
        f"Verification command: {issue['test_cmd']}\n\n"
        "Inspect the relevant source and test files, propose minimal ProposedEdit changes, "
        f"and verify that `{issue['test_cmd']}` passes."
    )


def compute_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate evaluation metrics over a list of issue result records."""
    total = len(results)
    if total == 0:
        return {
            "total_issues": 0,
            "passed_count": 0,
            "sandbox_verified_pass_count": 0,
            "success_rate": 0.0,
            "avg_steps": 0.0,
            "avg_cost_usd": 0.0,
            "avg_duration_seconds": 0.0,
            "total_cost_usd": 0.0,
        }

    passed_count = sum(1 for r in results if r.get("passed"))
    sb_pass_count = sum(1 for r in results if r.get("sandbox_passed"))
    total_steps = sum(int(r.get("steps_used", 0)) for r in results)
    total_cost = sum(float(r.get("estimated_cost_usd", 0.0)) for r in results)
    total_dur = sum(float(r.get("duration_seconds", 0.0)) for r in results)

    return {
        "total_issues": total,
        "passed_count": passed_count,
        "sandbox_verified_pass_count": sb_pass_count,
        "success_rate": round(passed_count / total, 4),
        "avg_steps": round(total_steps / total, 2),
        "avg_cost_usd": round(total_cost / total, 6),
        "avg_duration_seconds": round(total_dur / total, 2),
        "total_cost_usd": round(total_cost, 6),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def format_summary_table(summary: dict[str, Any], harness_mode: str) -> str:
    """Format a Markdown summary table for a single evaluation run."""
    total = summary["total_issues"]
    passed = summary["passed_count"]
    sb_passed = summary["sandbox_verified_pass_count"]
    rate_pct = summary["success_rate"] * 100.0
    lines = [
        f"### Evaluation Summary (`{harness_mode}`)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Issues Evaluated | {total} |",
        f"| Success Rate | {rate_pct:.1f}% ({passed}/{total}) |",
        f"| Sandbox-Verified Passes | {sb_passed}/{total} |",
        f"| Avg Steps | {summary['avg_steps']:.2f} |",
        f"| Avg Cost ($) | ${summary['avg_cost_usd']:.4f} |",
        f"| Avg Time (s) | {summary['avg_duration_seconds']:.2f}s |",
        f"| Total Cost ($) | ${summary['total_cost_usd']:.4f} |",
    ]
    return "\n".join(lines)


def _load_summary_from_file(path: Path) -> tuple[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results") or []
    summary = compute_summary(results) if results else (data.get("summary") or compute_summary([]))
    harness = str(data.get("harness_mode") or path.stem)
    return harness, summary


def format_comparison_table(baseline_path: Path, enhanced_path: Path) -> str:
    """Load baseline and enhanced JSON outputs and format a side-by-side Markdown table."""
    _, base = _load_summary_from_file(baseline_path)
    _, enh = _load_summary_from_file(enhanced_path)

    base_rate = base["success_rate"] * 100.0
    enh_rate = enh["success_rate"] * 100.0
    rate_delta = enh_rate - base_rate
    pass_delta = enh["sandbox_verified_pass_count"] - base["sandbox_verified_pass_count"]
    step_delta = enh["avg_steps"] - base["avg_steps"]
    cost_delta = enh["avg_cost_usd"] - base["avg_cost_usd"]
    time_delta = enh["avg_duration_seconds"] - base["avg_duration_seconds"]

    lines = [
        "### Harness Comparison: Baseline vs Enhanced",
        "",
        "| Metric | Baseline | Enhanced | Delta |",
        "| --- | --- | --- | --- |",
        f"| Issues Evaluated | {base['total_issues']} | {enh['total_issues']} | {enh['total_issues'] - base['total_issues']:+d} |",
        f"| Success Rate | {base_rate:.1f}% | {enh_rate:.1f}% | {rate_delta:+.1f} pp |",
        f"| Sandbox-Verified Passes | {base['sandbox_verified_pass_count']}/{base['total_issues']} | {enh['sandbox_verified_pass_count']}/{enh['total_issues']} | {pass_delta:+d} |",
        f"| Avg Steps | {base['avg_steps']:.2f} | {enh['avg_steps']:.2f} | {step_delta:+.2f} |",
        f"| Avg Cost ($) | ${base['avg_cost_usd']:.4f} | ${enh['avg_cost_usd']:.4f} | ${cost_delta:+.4f} |",
        f"| Avg Time (s) | {base['avg_duration_seconds']:.2f}s | {enh['avg_duration_seconds']:.2f}s | {time_delta:+.2f}s |",
    ]
    return "\n".join(lines)


def evaluate_issues(
    *,
    issues_path: Path = DEFAULT_ISSUES_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    repos_dir: Path = DEFAULT_REPOS_DIR,
    harness: str = "enhanced",
    limit: Optional[int] = None,
    resume: bool = False,
    delay: float = 0.0,
    agent_fn: Optional[Callable[..., AgentRunResult]] = None,
    sandbox_fn: Optional[Callable[..., SandboxResult]] = None,
    workspace_preparer: Optional[Callable[[dict[str, Any], Path], tuple[Path, Path, Path]]] = None,
    workspace_cleaner: Optional[Callable[[Path, Path, Path], None]] = None,
) -> dict[str, Any]:
    """Evaluate benchmark issues with incremental save, optional resume, and summary output."""
    issues: list[dict[str, Any]] = json.loads(issues_path.read_text(encoding="utf-8"))
    if limit is not None and limit >= 0:
        issues = issues[:limit]

    results: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if resume and output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        results = list(existing.get("results") or [])
        completed_ids = {str(r["issue_id"]) for r in results if "issue_id" in r}

    active_agent = agent_fn or run_agent
    active_sandbox = sandbox_fn or run_tests_in_sandbox
    prep_ws = workspace_preparer or prepare_issue_workspace
    clean_ws = workspace_cleaner or cleanup_issue_workspace

    total = len(issues)
    ran_any = False

    for idx, issue in enumerate(issues, start=1):
        issue_id = str(issue["issue_id"])
        if issue_id in completed_ids:
            print(f"[{idx}/{total}] SKIP (resumed) | {issue_id}", flush=True)
            continue

        if ran_any and delay > 0:
            time.sleep(delay)

        t0 = time.monotonic()
        repo_dir: Optional[Path] = None
        wt_parent: Optional[Path] = None
        wt_repo: Optional[Path] = None

        record: dict[str, Any]
        try:
            repo_dir, wt_parent, wt_repo = prep_ws(issue, repos_dir)
            prompt = build_issue_prompt(issue)
            agent_res = active_agent(
                wt_repo,
                prompt,
                mode="fix",
                test_cmd=issue["test_cmd"],
                harness_mode=harness,
            )

            sandbox_passed = False
            if agent_res.proposed_edits:
                verify_res = active_sandbox(
                    wt_repo,
                    edits=agent_res.proposed_edits,
                    test_cmd=issue["test_cmd"],
                )
                sandbox_passed = bool(verify_res.passed)

            duration = round(time.monotonic() - t0, 2)
            passed = bool(agent_res.proposed_edits) and sandbox_passed and (not agent_res.applied)
            record = {
                "issue_id": issue_id,
                "repo_name": issue["repo_name"],
                "harness_mode": harness,
                "passed": passed,
                "sandbox_passed": sandbox_passed,
                "applied": bool(agent_res.applied),
                "steps_used": int(agent_res.budget.steps_used),
                "input_tokens": int(agent_res.budget.input_tokens),
                "output_tokens": int(agent_res.budget.output_tokens),
                "estimated_cost_usd": float(agent_res.budget.estimated_cost_usd),
                "duration_seconds": duration,
                "budget_exceeded": bool(agent_res.budget.budget_exceeded),
                "stop_reason": agent_res.budget.stop_reason,
                "error": None,
                "unified_diff": agent_res.unified_diff,
            }
        except Exception as exc:
            duration = round(time.monotonic() - t0, 2)
            record = {
                "issue_id": issue_id,
                "repo_name": issue.get("repo_name", ""),
                "harness_mode": harness,
                "passed": False,
                "sandbox_passed": False,
                "applied": False,
                "steps_used": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
                "duration_seconds": duration,
                "budget_exceeded": False,
                "stop_reason": None,
                "error": str(exc),
                "unified_diff": "",
            }
        finally:
            if repo_dir is not None and wt_parent is not None and wt_repo is not None:
                clean_ws(repo_dir, wt_parent, wt_repo)

        ran_any = True
        results.append(record)
        completed_ids.add(issue_id)

        payload = {
            "harness_mode": harness,
            "issues_file": str(issues_path),
            "results": results,
            "summary": compute_summary(results),
        }
        _atomic_write_json(output_path, payload)

        status_label = "PASS" if record["passed"] else "FAIL"
        sb_label = "PASS" if record["sandbox_passed"] else "FAIL"
        print(
            f"[{idx}/{total}] {status_label} | steps={record['steps_used']} | "
            f"{record['duration_seconds']:.1f}s | ${record['estimated_cost_usd']:.4f} | "
            f"sandbox={sb_label} | {issue_id}",
            flush=True,
        )

    final_summary = compute_summary(results)
    final_payload = {
        "harness_mode": harness,
        "issues_file": str(issues_path),
        "results": results,
        "summary": final_summary,
    }
    _atomic_write_json(output_path, final_payload)
    print("\n" + format_summary_table(final_summary, harness), flush=True)
    return final_payload


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate coding agent across real open-source issues.")
    parser.add_argument("--issues", type=Path, default=DEFAULT_ISSUES_PATH, help="Benchmark JSON file path.")
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR, help="Cloned repositories directory.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most N issues.")
    parser.add_argument("--resume", action="store_true", help="Skip issue_ids already saved in --output.")
    parser.add_argument(
        "--harness",
        choices=["enhanced", "baseline"],
        default="enhanced",
        help="Agent harness mode.",
    )
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait between issues.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON results path.")
    parser.add_argument(
        "--compare-harness",
        nargs=2,
        metavar=("BASELINE_JSON", "ENHANCED_JSON"),
        default=None,
        help="Print side-by-side comparison table from two evaluation JSON files.",
    )
    args = parser.parse_args(argv)

    if args.compare_harness is not None:
        base_path, enh_path = Path(args.compare_harness[0]), Path(args.compare_harness[1])
        print(format_comparison_table(base_path, enh_path), flush=True)
        return 0

    evaluate_issues(
        issues_path=args.issues,
        output_path=args.output,
        repos_dir=args.repos_dir,
        harness=args.harness,
        limit=args.limit,
        resume=args.resume,
        delay=args.delay,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
