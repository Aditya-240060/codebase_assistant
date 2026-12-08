"""Offline unit tests for Part 4 benchmark preparation, evaluation runner, and harness comparison."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import evaluate
from app.models import AgentRunResult, BudgetSnapshot, ProposedEdit, SandboxResult
from app.sandbox import run_tests_in_sandbox


def _sample_issues(count: int = 3) -> list[dict]:
    return [
        {
            "issue_id": f"repo__issue_{i}",
            "repo_name": "org/repo",
            "repo_url": "https://github.com/org/repo.git",
            "buggy_commit": f"deadbeef{i}0",
            "fix_commit": f"cafebabe{i}0",
            "issue_title": f"Fix bug {i}",
            "issue_description": f"Detailed bug {i}",
            "test_file": f"tests/test_{i}.py",
            "test_cmd": f"pytest -q tests/test_{i}.py",
        }
        for i in range(1, count + 1)
    ]


def _make_agent_result(
    wt_repo: Path,
    *,
    issue_num: int,
    passed_sandbox: bool = True,
    with_edits: bool = True,
    steps: int = 4,
    cost: float = 0.002,
    harness: str = "enhanced",
) -> AgentRunResult:
    edits = (
        [
            ProposedEdit(
                path="src/mod.py",
                original_snippet="x = 1",
                replacement_snippet="x = 2",
                unified_diff="--- a/src/mod.py\n+++ b/src/mod.py\n-x = 1\n+x = 2\n",
            )
        ]
        if with_edits
        else []
    )
    return AgentRunResult(
        mode="fix",
        task=f"Fix bug {issue_num}",
        repo_root=str(wt_repo),
        answer="Proposed fix",
        proposed_edits=edits,
        unified_diff=edits[0].unified_diff if edits else "",
        sandbox_result=SandboxResult(
            passed=passed_sandbox,
            exit_code=0 if passed_sandbox else 1,
            stdout="1 passed" if passed_sandbox else "",
            stderr="" if passed_sandbox else "1 failed",
            command="pytest -q",
        ),
        approval_required=bool(edits),
        approved=False,
        applied=False,
        budget=BudgetSnapshot(
            elapsed_seconds=1.5,
            steps_used=steps,
            input_tokens=500,
            output_tokens=200,
            estimated_cost_usd=cost,
            context_chars=900,
            budget_exceeded=False,
            stop_reason=None,
        ),
        harness_mode=harness,  # type: ignore[arg-type]
    )


class TestPart4SandboxAndEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.repo_dir = self.tmp_path / "repo"
        self.repo_dir.mkdir()
        (self.repo_dir / "src").mkdir()
        (self.repo_dir / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
        self.issues_file = self.tmp_path / "benchmark_issues.json"
        self.issues_file.write_text(json.dumps(_sample_issues(3), indent=2), encoding="utf-8")
        self.output_file = self.tmp_path / "eval_results.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_run_tests_in_sandbox_sets_src_pythonpath(self) -> None:
        with patch("app.sandbox.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="1 passed", stderr="")
            res = run_tests_in_sandbox(self.repo_dir)

        self.assertTrue(res.passed)
        cmd = mock_run.call_args[0][0]
        self.assertIn("PYTHONPATH=/workspace/src:/workspace", cmd)

    def test_evaluate_incremental_save_and_live_progress(self) -> None:
        call_order: list[str] = []
        cleaned_paths: list[Path] = []
        seen_saved_counts_before_next: list[int] = []

        def fake_prep(issue, _repos_dir):
            wt_parent = self.tmp_path / f"wt_{issue['issue_id']}"
            wt_repo = wt_parent / "repo"
            wt_repo.mkdir(parents=True, exist_ok=True)
            return self.repo_dir, wt_parent, wt_repo

        def fake_clean(_repo_dir, wt_parent, _wt_repo):
            cleaned_paths.append(wt_parent)

        def fake_agent(wt_repo, task, mode="fix", test_cmd="pytest -q", harness_mode="enhanced"):
            if self.output_file.exists():
                existing = json.loads(self.output_file.read_text(encoding="utf-8"))
                seen_saved_counts_before_next.append(len(existing["results"]))
            else:
                seen_saved_counts_before_next.append(0)
            idx = len(call_order) + 1
            call_order.append(task)
            return _make_agent_result(
                wt_repo,
                issue_num=idx,
                passed_sandbox=(idx != 2),
                steps=4 + idx,
                cost=0.002 * idx,
                harness=harness_mode,
            )

        def fake_sandbox(_wt_repo, edits=None, test_cmd="pytest -q"):
            ok = len(call_order) != 2
            return SandboxResult(
                passed=ok,
                exit_code=0 if ok else 1,
                stdout="1 passed" if ok else "",
                stderr="" if ok else "failed",
                command=test_cmd,
            )

        buf = io.StringIO()
        with redirect_stdout(buf):
            payload = evaluate.evaluate_issues(
                issues_path=self.issues_file,
                output_path=self.output_file,
                repos_dir=self.tmp_path / "repos",
                harness="enhanced",
                agent_fn=fake_agent,
                sandbox_fn=fake_sandbox,
                workspace_preparer=fake_prep,
                workspace_cleaner=fake_clean,
            )

        # Verify saved incrementally after every single issue
        self.assertEqual(seen_saved_counts_before_next, [0, 1, 2])
        self.assertEqual(len(cleaned_paths), 3)
        self.assertTrue(self.output_file.exists())

        summary = payload["summary"]
        self.assertEqual(summary["total_issues"], 3)
        self.assertEqual(summary["passed_count"], 2)
        self.assertEqual(summary["sandbox_verified_pass_count"], 2)
        self.assertAlmostEqual(summary["success_rate"], 2 / 3, places=4)
        self.assertAlmostEqual(summary["avg_steps"], 6.0, places=2)
        self.assertAlmostEqual(summary["avg_cost_usd"], 0.004, places=6)
        self.assertTrue(all(r["applied"] is False for r in payload["results"]))

        out_text = buf.getvalue()
        self.assertIn("[1/3] PASS | steps=5 |", out_text)
        self.assertIn("sandbox=PASS", out_text)
        self.assertIn("[2/3] FAIL | steps=6 |", out_text)
        self.assertIn("sandbox=FAIL", out_text)
        self.assertIn("### Evaluation Summary (`enhanced`)", out_text)

    def test_evaluate_resume_skips_completed_issues_and_respects_limit_and_delay(self) -> None:
        # Pre-seed output with issue_1 already completed
        pre_existing = {
            "harness_mode": "enhanced",
            "issues_file": str(self.issues_file),
            "results": [
                {
                    "issue_id": "repo__issue_1",
                    "repo_name": "org/repo",
                    "harness_mode": "enhanced",
                    "passed": True,
                    "sandbox_passed": True,
                    "applied": False,
                    "steps_used": 3,
                    "input_tokens": 200,
                    "output_tokens": 100,
                    "estimated_cost_usd": 0.001,
                    "duration_seconds": 5.0,
                    "budget_exceeded": False,
                    "stop_reason": None,
                    "error": None,
                    "unified_diff": "",
                }
            ],
        }
        self.output_file.write_text(json.dumps(pre_existing, indent=2), encoding="utf-8")

        executed_ids: list[str] = []

        def fake_prep(issue, _repos_dir):
            executed_ids.append(issue["issue_id"])
            wt_parent = self.tmp_path / f"wt_{issue['issue_id']}"
            wt_repo = wt_parent / "repo"
            wt_repo.mkdir(parents=True, exist_ok=True)
            return self.repo_dir, wt_parent, wt_repo

        def fake_agent(wt_repo, task, **_kwargs):
            return _make_agent_result(wt_repo, issue_num=2, passed_sandbox=True, steps=5, cost=0.003)

        def fake_sandbox(_wt_repo, edits=None, test_cmd="pytest -q"):
            return SandboxResult(passed=True, exit_code=0, command=test_cmd)

        buf = io.StringIO()
        with patch("evaluate.time.sleep") as mock_sleep, redirect_stdout(buf):
            payload = evaluate.evaluate_issues(
                issues_path=self.issues_file,
                output_path=self.output_file,
                repos_dir=self.tmp_path / "repos",
                harness="enhanced",
                limit=2,
                resume=True,
                delay=1.5,
                agent_fn=fake_agent,
                sandbox_fn=fake_sandbox,
                workspace_preparer=fake_prep,
                workspace_cleaner=lambda *_args: None,
            )

        # Only issue_2 ran (issue_1 skipped via --resume, issue_3 excluded via --limit 2)
        self.assertEqual(executed_ids, ["repo__issue_2"])
        self.assertIn("SKIP (resumed)", buf.getvalue())
        mock_sleep.assert_not_called()  # delay sleeps only between executed issues
        self.assertEqual([r["issue_id"] for r in payload["results"]], ["repo__issue_1", "repo__issue_2"])
        self.assertEqual(payload["summary"]["total_issues"], 2)
        self.assertEqual(payload["summary"]["passed_count"], 2)
        self.assertAlmostEqual(payload["summary"]["avg_steps"], 4.0, places=2)

    def test_evaluate_handles_per_issue_exception_and_delays_between_runs(self) -> None:
        calls = 0

        def fake_prep(issue, _repos_dir):
            wt_parent = self.tmp_path / f"wt_{issue['issue_id']}"
            wt_repo = wt_parent / "repo"
            wt_repo.mkdir(parents=True, exist_ok=True)
            return self.repo_dir, wt_parent, wt_repo

        def fake_agent(wt_repo, task, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Transient failure on issue 1")
            return _make_agent_result(wt_repo, issue_num=2, passed_sandbox=True, steps=4, cost=0.002)

        buf = io.StringIO()
        with patch("evaluate.time.sleep") as mock_sleep, redirect_stdout(buf):
            payload = evaluate.evaluate_issues(
                issues_path=self.issues_file,
                output_path=self.output_file,
                repos_dir=self.tmp_path / "repos",
                limit=2,
                delay=0.5,
                agent_fn=fake_agent,
                sandbox_fn=lambda *_a, **_kw: SandboxResult(passed=True, exit_code=0),
                workspace_preparer=fake_prep,
                workspace_cleaner=lambda *_args: None,
            )

        mock_sleep.assert_called_once_with(0.5)
        self.assertEqual(len(payload["results"]), 2)
        self.assertFalse(payload["results"][0]["passed"])
        self.assertIn("Transient failure", payload["results"][0]["error"])
        self.assertTrue(payload["results"][1]["passed"])

    def test_compare_harness_reporting_cli(self) -> None:
        base_file = self.tmp_path / "baseline.json"
        enh_file = self.tmp_path / "enhanced.json"

        base_file.write_text(
            json.dumps(
                {
                    "harness_mode": "baseline",
                    "results": [
                        {
                            "issue_id": "i1",
                            "passed": True,
                            "sandbox_passed": True,
                            "steps_used": 3,
                            "estimated_cost_usd": 0.001,
                            "duration_seconds": 10.0,
                        },
                        {
                            "issue_id": "i2",
                            "passed": False,
                            "sandbox_passed": False,
                            "steps_used": 3,
                            "estimated_cost_usd": 0.001,
                            "duration_seconds": 12.0,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        enh_file.write_text(
            json.dumps(
                {
                    "harness_mode": "enhanced",
                    "results": [
                        {
                            "issue_id": "i1",
                            "passed": True,
                            "sandbox_passed": True,
                            "steps_used": 4,
                            "estimated_cost_usd": 0.002,
                            "duration_seconds": 14.0,
                        },
                        {
                            "issue_id": "i2",
                            "passed": True,
                            "sandbox_passed": True,
                            "steps_used": 6,
                            "estimated_cost_usd": 0.004,
                            "duration_seconds": 18.0,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = evaluate.main(["--compare-harness", str(base_file), str(enh_file)])

        self.assertEqual(rc, 0)
        table = buf.getvalue()
        self.assertIn("Harness Comparison: Baseline vs Enhanced", table)
        self.assertIn("50.0%", table)
        self.assertIn("100.0%", table)
        self.assertIn("+50.0 pp", table)
        self.assertIn("1/2", table)
        self.assertIn("2/2", table)


if __name__ == "__main__":
    unittest.main()
