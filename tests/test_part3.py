"""Offline FastAPI TestClient unit tests for Part 3 backend and UI validation."""

import py_compile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.main as main_mod
from app.models import (
    AgentRunResult,
    BudgetSnapshot,
    CodeCitation,
    ProposedEdit,
    SandboxResult,
    ToolTraceStep,
)
from app.tracer import save_run_trace


class TestFastAPIBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        with main_mod._RUN_LOCK:
            main_mod._RUNS.clear()
        self.client = TestClient(main_mod.app)

    def tearDown(self) -> None:
        with main_mod._RUN_LOCK:
            main_mod._RUNS.clear()
        self._tmp.cleanup()

    def _poll_until_settled(self, run_id: str, timeout: float = 3.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            resp = self.client.get(f"/runs/{run_id}")
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            if payload["status"] != "running":
                return payload
            time.sleep(0.01)
        self.fail(f"Run {run_id} did not leave 'running' status within {timeout}s")

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_start_run_validates_repo_root_and_task(self) -> None:
        bad_repo = self.client.post(
            "/runs/start",
            json={"repo_root": str(self.repo / "does_not_exist"), "task": "Check", "mode": "qa"},
        )
        self.assertEqual(bad_repo.status_code, 400)

        empty_task = self.client.post(
            "/runs/start",
            json={"repo_root": str(self.repo), "task": "   ", "mode": "qa"},
        )
        self.assertEqual(empty_task.status_code, 400)

        missing_run = self.client.get("/runs/nonexistent-id")
        self.assertEqual(missing_run.status_code, 404)

    def test_qa_run_streams_steps_and_completes(self) -> None:
        step_1 = ToolTraceStep(
            step=1,
            tool_name="read_file",
            args={"rel_path": "calc.py", "start_line": 1, "end_line": 2},
            output_preview="L1: def add(a, b):",
            duration_seconds=0.01,
        )
        expected_result = AgentRunResult(
            mode="qa",
            task="What does add do?",
            repo_root=str(self.repo.resolve()),
            answer="add subtracts b from a.",
            citations=[CodeCitation(path="calc.py", start_line=1, end_line=2, reason="definition")],
            trace=[step_1],
            budget=BudgetSnapshot(
                elapsed_seconds=0.05,
                steps_used=2,
                input_tokens=100,
                output_tokens=40,
                estimated_cost_usd=0.00013,
                context_chars=250,
                budget_exceeded=False,
                stop_reason=None,
            ),
            harness_mode="enhanced",
        )

        def fake_run_agent(repo_root, task, mode, test_cmd, harness_mode, on_step=None):
            if on_step is not None:
                on_step(step_1)
            return expected_result

        with patch("app.main.run_agent", side_effect=fake_run_agent):
            start_resp = self.client.post(
                "/runs/start",
                json={"repo_root": str(self.repo), "task": "What does add do?", "mode": "qa"},
            )
            self.assertEqual(start_resp.status_code, 200)
            start_data = start_resp.json()
            self.assertEqual(start_data["status"], "running")
            run_id = start_data["run_id"]

            final_data = self._poll_until_settled(run_id)

        self.assertEqual(final_data["status"], "completed")
        self.assertIsNone(final_data["error"])
        self.assertEqual(len(final_data["steps"]), 1)
        self.assertEqual(final_data["steps"][0]["tool_name"], "read_file")
        self.assertEqual(final_data["result"]["answer"], "add subtracts b from a.")
        self.assertEqual(final_data["result"]["citations"][0]["path"], "calc.py")

    def test_fix_run_approve_and_reject_paths(self) -> None:
        edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b",
            replacement_snippet="    return a + b",
            unified_diff="--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n-    return a - b\n+    return a + b\n",
        )
        paused_result = AgentRunResult(
            mode="fix",
            task="Fix add",
            repo_root=str(self.repo.resolve()),
            answer="Proposed addition fix",
            proposed_edits=[edit],
            unified_diff=edit.unified_diff,
            sandbox_result=SandboxResult(passed=True, exit_code=0, stdout="1 passed", command="pytest -q"),
            approval_required=True,
            approved=False,
            applied=False,
            trace=[ToolTraceStep(step=1, tool_name="run_tests_in_sandbox", args={}, duration_seconds=0.2)],
            harness_mode="enhanced",
        )

        with patch("app.main.run_agent", return_value=paused_result):
            # 1) Approval path -> applied=True, status="completed"
            start_1 = self.client.post(
                "/runs/start",
                json={"repo_root": str(self.repo), "task": "Fix add", "mode": "fix"},
            ).json()
            polled_1 = self._poll_until_settled(start_1["run_id"])
            self.assertEqual(polled_1["status"], "awaiting_approval")

            approved_result = paused_result.model_copy(
                update={"approved": True, "applied": True, "approval_required": False}
            )
            with patch("app.main.confirm_and_apply", return_value=approved_result) as mock_confirm:
                app_resp = self.client.post(
                    f"/runs/{start_1['run_id']}/approve",
                    json={"approved": True},
                )
            self.assertEqual(app_resp.status_code, 200)
            mock_confirm.assert_called_once()
            self.assertIs(mock_confirm.call_args.kwargs["approved"], True)
            self.assertTrue(app_resp.json()["applied"])
            self.assertTrue(app_resp.json()["approved"])
            after_1 = self.client.get(f"/runs/{start_1['run_id']}").json()
            self.assertEqual(after_1["status"], "completed")
            self.assertTrue(after_1["result"]["applied"])

            # 2) Reject path -> applied=False, status="rejected"
            start_2 = self.client.post(
                "/runs/start",
                json={"repo_root": str(self.repo), "task": "Fix add", "mode": "fix"},
            ).json()
            polled_2 = self._poll_until_settled(start_2["run_id"])
            self.assertEqual(polled_2["status"], "awaiting_approval")

            rejected_result = paused_result.model_copy(
                update={"approved": False, "applied": False}
            )
            with patch("app.main.confirm_and_apply", return_value=rejected_result) as mock_confirm_rej:
                rej_resp = self.client.post(
                    f"/runs/{start_2['run_id']}/approve",
                    json={"approved": False},
                )
            self.assertEqual(rej_resp.status_code, 200)
            mock_confirm_rej.assert_called_once()
            self.assertIs(mock_confirm_rej.call_args.kwargs["approved"], False)
            self.assertFalse(rej_resp.json()["applied"])
            self.assertFalse(rej_resp.json()["approved"])
            after_2 = self.client.get(f"/runs/{start_2['run_id']}").json()
            self.assertEqual(after_2["status"], "rejected")
            self.assertFalse(after_2["result"]["applied"])

    def test_failed_background_run_reports_failed_status_and_error(self) -> None:
        with patch("app.main.run_agent", side_effect=RuntimeError("Simulated crash")):
            start = self.client.post(
                "/runs/start",
                json={"repo_root": str(self.repo), "task": "Crash", "mode": "qa"},
            ).json()
            polled = self._poll_until_settled(start["run_id"])
        self.assertEqual(polled["status"], "failed")
        self.assertIn("Simulated crash", polled["error"])

    def test_traces_endpoint_returns_recent_runs(self) -> None:
        trace_file = Path(self._tmp.name) / "traces.jsonl"
        sample = AgentRunResult(mode="qa", task="Trace check", repo_root=str(self.repo), answer="ok")
        save_run_trace(sample, trace_path=trace_file, run_id="trace-1")

        with patch("app.main.DEFAULT_TRACE_PATH", trace_file):
            resp = self.client.get("/traces")
        self.assertEqual(resp.status_code, 200)
        traces = resp.json()["traces"]
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["run_id"], "trace-1")

    def test_streamlit_ui_compiles_cleanly(self) -> None:
        ui_path = Path(__file__).resolve().parent.parent / "ui" / "app.py"
        py_compile.compile(str(ui_path), doraise=True)


if __name__ == "__main__":
    unittest.main()
