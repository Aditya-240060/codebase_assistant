"""Offline unit tests for Part 2: Gemini LLM helper, ContextManager, Tracer, and LangGraph Agent."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors

from app.agent import confirm_and_apply, main, run_agent
from app.budget import BudgetGuard
from app.context_manager import ContextManager
from app.llm import GeminiLLM
from app.models import (
    AgentAction,
    AgentRunResult,
    CodeCitation,
    ProposedEdit,
    SandboxResult,
    ToolCallArgs,
    ToolTraceStep,
)
from app.tracer import load_run_traces, save_run_trace


def _fake_usage(prompt: int = 100, candidates: int = 40, thoughts: int = 10) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        tool_use_prompt_token_count=0,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
    )


def _fake_response(action: AgentAction, prompt_tokens: int = 100, output_tokens: int = 50) -> SimpleNamespace:
    return SimpleNamespace(
        text=action.model_dump_json(),
        parsed=action,
        usage_metadata=_fake_usage(prompt=prompt_tokens, candidates=output_tokens, thoughts=0),
    )


class TestGeminiLLM(unittest.TestCase):
    def test_client_uses_30s_timeout_and_records_tokens(self) -> None:
        mock_client = MagicMock()
        action = AgentAction(action_type="final_answer", answer="Done", citations=[])
        mock_client.models.generate_content.return_value = _fake_response(
            action, prompt_tokens=1000, output_tokens=500
        )

        budget = BudgetGuard()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123"}, clear=False):
            with patch("app.llm.genai.Client", return_value=mock_client) as client_cls:
                llm = GeminiLLM()
                parsed = llm.generate_structured("Inspect repo", AgentAction, budget=budget)

        self.assertEqual(parsed.answer, "Done")
        self.assertEqual(llm.last_model_used, "gemini-3.5-flash-lite")
        http_opts = client_cls.call_args.kwargs["http_options"]
        self.assertEqual(http_opts.timeout, 30_000)

        snap = budget.snapshot()
        self.assertEqual(snap.input_tokens, 1000)
        self.assertEqual(snap.output_tokens, 500)
        # 1000 * $0.30/1M + 500 * $2.50/1M = $0.0003 + $0.00125 = $0.00155
        self.assertAlmostEqual(snap.estimated_cost_usd, 0.00155, places=7)

    def test_fast_fail_fallback_on_429_resource_exhausted(self) -> None:
        err_429 = errors.APIError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Daily quota reached"}},
        )
        action = AgentAction(action_type="final_answer", answer="Fallback succeeded")
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            err_429,
            _fake_response(action, prompt_tokens=2000, output_tokens=1000),
        ]

        budget = BudgetGuard()
        llm = GeminiLLM(client=mock_client)
        with patch("app.llm.time.sleep") as mock_sleep:
            result = llm.generate_structured("hello", AgentAction, budget=budget)

        mock_sleep.assert_not_called()
        self.assertEqual(result.answer, "Fallback succeeded")
        self.assertEqual(llm.last_model_used, "gemini-3.5-flash")
        calls = mock_client.models.generate_content.call_args_list
        self.assertEqual(calls[0].kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(calls[1].kwargs["model"], "gemini-3.5-flash")
        # Fallback pricing: 2000 * $1.50/1M + 1000 * $9.00/1M = $0.003 + $0.009 = $0.012
        self.assertAlmostEqual(budget.snapshot().estimated_cost_usd, 0.012, places=6)

    def test_retries_transient_503(self) -> None:
        err_503 = errors.APIError(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Temporarily unavailable"}},
        )
        action = AgentAction(action_type="final_answer", answer="Recovered after 503")
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            err_503,
            _fake_response(action),
        ]

        llm = GeminiLLM(client=mock_client, max_retries=2, retry_base_delay=0.25)
        with patch("app.llm.time.sleep") as mock_sleep:
            result = llm.generate_structured("hello", AgentAction)

        self.assertEqual(result.answer, "Recovered after 503")
        mock_sleep.assert_called_once_with(0.25)
        self.assertEqual(mock_client.models.generate_content.call_count, 2)


class TestContextManagerAndTracer(unittest.TestCase):
    def test_compaction_preserves_paths_lines_and_latest_sandbox_error(self) -> None:
        budget = BudgetGuard(max_context_chars=750)
        cm = ContextManager(
            budget=budget,
            task_context="Task: Fix bug in calc.py",
            tool_output_max_chars=300,
            keep_recent_steps=1,
            enable_compaction=True,
        )

        cm.add_step(
            1,
            "read_file",
            {"rel_path": "src/calc.py", "start_line": 10, "end_line": 20},
            "\n".join(f"L{i}: value_{i} = {'x' * 30}" for i in range(10, 21)),
        )
        cm.add_step(
            2,
            "run_tests_in_sandbox",
            {"test_cmd": "pytest -q", "attempt": 1},
            "AssertionError: expected 5 got -1 in src/calc.py line 12",
            is_sandbox_error=True,
        )
        cm.add_step(
            3,
            "search_code",
            {"pattern": "add"},
            "src/other.py:L42: def add(a, b): " + ("y" * 400),
        )

        self.assertGreaterEqual(cm.compaction_count, 1)
        prompt = cm.render_prompt()
        self.assertIn("src/calc.py:L10-L20", prompt)
        self.assertIn("AssertionError: expected 5 got -1", prompt)
        self.assertLessEqual(len(prompt), budget.max_context_chars)
        self.assertFalse(budget.snapshot().budget_exceeded)

    def test_tracer_saves_and_loads_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / ".sandbox_tmp" / "traces.jsonl"
            res = AgentRunResult(
                mode="qa",
                task="Explain add",
                repo_root=tmp,
                answer="add sums a and b",
                citations=[CodeCitation(path="calc.py", start_line=1, end_line=2, reason="definition")],
                trace=[ToolTraceStep(step=1, tool_name="read_file", args={"rel_path": "calc.py"})],
            )
            saved_path = save_run_trace(res, trace_path=trace_file, run_id="run-001")
            self.assertTrue(saved_path.exists())
            records = load_run_traces(trace_file)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["run_id"], "run-001")
            self.assertEqual(records[0]["citations"][0]["path"], "calc.py")
            # Ensure valid JSONL format
            raw_line = trace_file.read_text(encoding="utf-8").strip()
            self.assertEqual(json.loads(raw_line)["answer"], "add sums a and b")


class TestLangGraphAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name) / "sample_repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text(
            "def add(a, b):\n    return a - b  # bug\n",
            encoding="utf-8",
        )
        (self.repo / "test_calc.py").write_text(
            "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
        self.trace_file = Path(self._tmp.name) / "traces.jsonl"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _mock_llm_sequence(self, actions: list[AgentAction]) -> GeminiLLM:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _fake_response(a, prompt_tokens=150, output_tokens=60) for a in actions
        ]
        return GeminiLLM(client=mock_client)

    def test_qa_mode_returns_exact_citations_without_modifying_repo(self) -> None:
        llm = self._mock_llm_sequence(
            [
                AgentAction(
                    action_type="tool_call",
                    tool_name="list_files",
                    tool_args=ToolCallArgs(),
                ),
                AgentAction(
                    action_type="tool_call",
                    tool_name="read_file",
                    tool_args=ToolCallArgs(rel_path="calc.py", start_line=1, end_line=10),
                ),
                AgentAction(
                    action_type="final_answer",
                    answer="`add` in `calc.py` currently subtracts instead of adding.",
                    citations=[
                        CodeCitation(
                            path="calc.py",
                            start_line=1,
                            end_line=2,
                            reason="Implementation of add",
                        )
                    ],
                ),
            ]
        )

        steps_seen: list[ToolTraceStep] = []
        result = run_agent(
            self.repo,
            "What does add do?",
            mode="qa",
            on_step=steps_seen.append,
            llm=llm,
            trace_path=self.trace_file,
        )

        self.assertEqual(result.mode, "qa")
        self.assertFalse(result.approval_required)
        self.assertFalse(result.applied)
        self.assertIn("subtracts", result.answer)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].path, "calc.py")
        self.assertEqual((result.citations[0].start_line, result.citations[0].end_line), (1, 2))
        self.assertEqual([s.tool_name for s in steps_seen], ["list_files", "read_file"])
        self.assertEqual(result.budget.steps_used, 3)
        self.assertEqual(len(load_run_traces(self.trace_file)), 1)

    def test_fix_mode_reflects_on_sandbox_failure_and_pauses_at_approval_gate(self) -> None:
        wrong_edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b  # bug",
            replacement_snippet="    return a * b",
        )
        right_edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b  # bug",
            replacement_snippet="    return a + b",
        )

        llm = self._mock_llm_sequence(
            [
                AgentAction(
                    action_type="tool_call",
                    tool_name="read_file",
                    tool_args=ToolCallArgs(rel_path="calc.py", start_line=1, end_line=10),
                ),
                AgentAction(
                    action_type="propose_edits",
                    answer="First attempt using multiplication",
                    proposed_edits=[wrong_edit],
                ),
                AgentAction(
                    action_type="propose_edits",
                    answer="Retry fix using addition after reflection",
                    proposed_edits=[right_edit],
                    citations=[CodeCitation(path="calc.py", start_line=2, end_line=2, reason="Fixed add")],
                ),
            ]
        )

        sandbox_calls: list[list[ProposedEdit]] = []

        def fake_sandbox(repo_root, edits=None, test_cmd="pytest -q", **_kwargs) -> SandboxResult:
            sandbox_calls.append(list(edits or []))
            if len(sandbox_calls) == 1:
                return SandboxResult(
                    passed=False,
                    exit_code=1,
                    stdout="",
                    stderr="FAILED test_calc.py::test_add - assert 6 == 5",
                    command=test_cmd,
                )
            return SandboxResult(
                passed=True,
                exit_code=0,
                stdout="1 passed",
                stderr="",
                command=test_cmd,
            )

        before_repo_content = (self.repo / "calc.py").read_text(encoding="utf-8")
        result = run_agent(
            self.repo,
            "Fix failing test_add",
            mode="fix",
            harness_mode="enhanced",
            llm=llm,
            trace_path=self.trace_file,
            sandbox_runner=fake_sandbox,
        )

        # Sandbox ran twice (attempt 1 failed, reflected, attempt 2 passed)
        self.assertEqual(len(sandbox_calls), 2)
        self.assertIsNotNone(result.sandbox_result)
        self.assertTrue(result.sandbox_result.passed)
        self.assertTrue(result.approval_required)
        self.assertFalse(result.approved)
        self.assertFalse(result.applied)
        self.assertIn("+    return a + b", result.unified_diff)
        self.assertIn("reflect", [t.tool_name for t in result.trace])

        # Hard guarantee: repo_root untouched before explicit approval
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before_repo_content)

        # Rejecting approval leaves repo untouched
        rejected = confirm_and_apply(result, approved=False)
        self.assertFalse(rejected.approved)
        self.assertFalse(rejected.applied)
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before_repo_content)

        # Confirming approval applies edit to repo_root
        applied_res = confirm_and_apply(result, approved=True)
        self.assertTrue(applied_res.approved)
        self.assertTrue(applied_res.applied)
        self.assertIn("return a + b", (self.repo / "calc.py").read_text(encoding="utf-8"))

    def test_baseline_mode_is_single_shot_without_reflection(self) -> None:
        wrong_edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b  # bug",
            replacement_snippet="    return a * b",
        )
        llm = self._mock_llm_sequence(
            [
                AgentAction(
                    action_type="propose_edits",
                    answer="Single shot attempt",
                    proposed_edits=[wrong_edit],
                ),
            ]
        )

        mock_sandbox = MagicMock(
            return_value=SandboxResult(
                passed=False,
                exit_code=1,
                stderr="FAILED test_calc.py::test_add",
                command="pytest -q",
            )
        )
        before_content = (self.repo / "calc.py").read_text(encoding="utf-8")

        result = run_agent(
            self.repo,
            "Fix bug",
            mode="fix",
            harness_mode="baseline",
            llm=llm,
            trace_path=self.trace_file,
            sandbox_runner=mock_sandbox,
        )

        self.assertEqual(mock_sandbox.call_count, 1)
        self.assertFalse(result.sandbox_result.passed)
        self.assertTrue(result.approval_required)
        self.assertFalse(result.applied)
        self.assertNotIn("reflect", [t.tool_name for t in result.trace])
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before_content)

    def test_budget_guard_stops_runaway_tool_loop(self) -> None:
        infinite_tool = AgentAction(
            action_type="tool_call",
            tool_name="list_files",
            tool_args=ToolCallArgs(),
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _fake_response(infinite_tool) for _ in range(10)
        ]
        llm = GeminiLLM(client=mock_client)
        budget = BudgetGuard(max_steps=3)

        result = run_agent(
            self.repo,
            "Loop forever",
            mode="qa",
            llm=llm,
            budget=budget,
            trace_path=self.trace_file,
        )

        self.assertTrue(result.budget.budget_exceeded)
        self.assertEqual(result.budget.steps_used, 3)
        self.assertIn("step", (result.budget.stop_reason or "").lower())
        self.assertEqual(mock_client.models.generate_content.call_count, 3)
        self.assertFalse(result.applied)

    def test_fix_mode_caps_retries_at_max_fix_attempts(self) -> None:
        bad_edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b  # bug",
            replacement_snippet="    return a * b",
        )
        llm = self._mock_llm_sequence(
            [
                AgentAction(action_type="propose_edits", answer="try 1", proposed_edits=[bad_edit]),
                AgentAction(action_type="propose_edits", answer="try 2", proposed_edits=[bad_edit]),
                AgentAction(action_type="propose_edits", answer="try 3", proposed_edits=[bad_edit]),
            ]
        )
        mock_sb = MagicMock(
            return_value=SandboxResult(passed=False, exit_code=1, stderr="still failing", command="pytest -q")
        )

        result = run_agent(
            self.repo,
            "Fix bug",
            mode="fix",
            harness_mode="enhanced",
            llm=llm,
            max_fix_attempts=3,
            trace_path=self.trace_file,
            sandbox_runner=mock_sb,
        )

        self.assertEqual(mock_sb.call_count, 3)
        self.assertFalse(result.sandbox_result.passed)
        self.assertTrue(result.approval_required)
        self.assertFalse(result.applied)

    def test_enhanced_compaction_keeps_agent_within_context_budget_during_run(self) -> None:
        big_lines = "\n".join(f"val_{i} = '{'z' * 40}'" for i in range(1, 35))
        (self.repo / "big.py").write_text(big_lines + "\n", encoding="utf-8")

        llm = self._mock_llm_sequence(
            [
                AgentAction(
                    action_type="tool_call",
                    tool_name="read_file",
                    tool_args=ToolCallArgs(rel_path="big.py", start_line=1, end_line=15),
                ),
                AgentAction(
                    action_type="tool_call",
                    tool_name="read_file",
                    tool_args=ToolCallArgs(rel_path="big.py", start_line=16, end_line=30),
                ),
                AgentAction(
                    action_type="final_answer",
                    answer="Inspected big.py",
                    citations=[CodeCitation(path="big.py", start_line=1, end_line=30, reason="read")],
                ),
            ]
        )

        budget = BudgetGuard(max_steps=10, max_context_chars=1100)
        result = run_agent(
            self.repo,
            "Inspect big.py",
            mode="qa",
            harness_mode="enhanced",
            llm=llm,
            budget=budget,
            trace_path=self.trace_file,
        )

        self.assertFalse(result.budget.budget_exceeded)
        self.assertLessEqual(result.budget.context_chars, 1100)
        self.assertEqual(result.answer, "Inspected big.py")

    def test_cli_non_interactive_never_auto_applies(self) -> None:
        right_edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b  # bug",
            replacement_snippet="    return a + b",
        )
        llm = self._mock_llm_sequence(
            [
                AgentAction(
                    action_type="propose_edits",
                    answer="Fix add",
                    proposed_edits=[right_edit],
                )
            ]
        )
        before = (self.repo / "calc.py").read_text(encoding="utf-8")

        fake_sb = SandboxResult(passed=True, exit_code=0, stdout="1 passed", command="pytest -q")
        buf = io.StringIO()
        with patch("app.agent.GeminiLLM", return_value=llm):
            with patch("app.agent.run_tests_in_sandbox", return_value=fake_sb):
                with patch("app.agent.DEFAULT_TRACE_PATH", self.trace_file):
                    with patch("app.agent.sys.stdin.isatty", return_value=False):
                        with redirect_stdout(buf):
                            rc = main(
                                [
                                    "--repo",
                                    str(self.repo),
                                    "--mode",
                                    "fix",
                                    "--task",
                                    "Fix add bug",
                                ]
                            )

        self.assertEqual(rc, 0)
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before)
        self.assertIn("NOT applied", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
