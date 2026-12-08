"""Unit and optional Docker integration tests for Part 1 components."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.budget import BudgetGuard, trim_tool_output
from app.models import BudgetSnapshot, FileLineMatch, FileSnippet, ProposedEdit, SandboxResult
from app.repo_tools import list_files, read_file, resolve_repo_path, search_code
from app.sandbox import (
    apply_approved_edits,
    apply_edits_to_copy,
    ensure_sandbox_image,
    run_tests_in_sandbox,
)


def _docker_available() -> bool:
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


class TestRepoTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        (self.repo / "src").mkdir()
        (self.repo / "src" / "math_utils.py").write_text(
            "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n",
            encoding="utf-8",
        )
        lines = [f"line_{i} = {i}" for i in range(1, 51)]
        (self.repo / "src" / "long_file.py").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Sensitive files and skipped directories
        (self.repo / ".env").write_text("GEMINI_API_KEY=secret123\n", encoding="utf-8")
        (self.repo / ".env.local").write_text("LOCAL_SECRET=abc\n", encoding="utf-8")
        (self.repo / ".git").mkdir()
        (self.repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
        (self.repo / ".venv" / "lib").mkdir(parents=True)
        (self.repo / ".venv" / "lib" / "pkg.py").write_text("x = 1\n", encoding="utf-8")
        (self.repo / "__pycache__").mkdir()
        (self.repo / "__pycache__" / "math_utils.cpython-312.pyc").write_bytes(b"\x00\x01\x02")
        (self.repo / "node_modules" / "pkg").mkdir(parents=True)
        (self.repo / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
        (self.repo / "keys").mkdir()
        (self.repo / "keys" / "id_rsa").write_text("PRIVATE KEY DATA\n", encoding="utf-8")
        (self.repo / "keys" / "server.key").write_text("KEY DATA\n", encoding="utf-8")
        (self.repo / "keys" / "cert.pem").write_text("PEM DATA\n", encoding="utf-8")
        (self.repo / ".ssh").mkdir()
        (self.repo / ".ssh" / "id_ed25519").write_text("SSH KEY\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resolve_repo_path_blocks_traversal_and_sensitive_files(self) -> None:
        valid = resolve_repo_path(self.repo, "src/math_utils.py")
        self.assertEqual(valid, (self.repo / "src" / "math_utils.py").resolve())

        blocked_paths = [
            "../outside.txt",
            "src/../../etc/passwd",
            "/etc/passwd",
            "..\\outside.txt",
            ".env",
            ".env.local",
            "src/../.env",
            ".git/config",
            ".git",
            "keys/id_rsa",
            "keys/server.key",
            "keys/cert.pem",
            ".ssh/id_ed25519",
        ]
        for bad in blocked_paths:
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, PermissionError)):
                    resolve_repo_path(self.repo, bad)

    def test_resolve_repo_path_blocks_symlink_escape(self) -> None:
        outside_dir = tempfile.TemporaryDirectory()
        self.addCleanup(outside_dir.cleanup)
        outside_file = Path(outside_dir.name) / "secret.txt"
        outside_file.write_text("outside", encoding="utf-8")

        escape_link = self.repo / "src" / "escape.txt"
        escape_link.symlink_to(outside_file)

        env_link = self.repo / "src" / "env_alias.txt"
        env_link.symlink_to(self.repo / ".env")

        with self.assertRaises((ValueError, PermissionError)):
            resolve_repo_path(self.repo, "src/escape.txt")

        with self.assertRaises((ValueError, PermissionError)):
            resolve_repo_path(self.repo, "src/env_alias.txt")

    def test_list_files_skips_ignored_and_sensitive_entries(self) -> None:
        files = list_files(self.repo)
        self.assertEqual(files, ["src/long_file.py", "src/math_utils.py"])
        self.assertEqual(list_files(self.repo, max_files=1), ["src/long_file.py"])

    def test_search_code_returns_exact_line_numbers_and_ignores_secrets(self) -> None:
        matches = search_code(self.repo, "def ")
        self.assertEqual(
            matches,
            [
                FileLineMatch(path="src/math_utils.py", line_number=1, line_text="def add(a, b):"),
                FileLineMatch(path="src/math_utils.py", line_number=4, line_text="def sub(a, b):"),
            ],
        )
        self.assertEqual(search_code(self.repo, "GEMINI_API_KEY"), [])
        self.assertEqual(search_code(self.repo, "PRIVATE KEY"), [])
        self.assertEqual(len(search_code(self.repo, "line_", max_matches=5)), 5)

    def test_read_file_exact_line_numbering_and_truncation(self) -> None:
        snippet = read_file(self.repo, "src/long_file.py", start_line=40, end_line=44)
        self.assertIsInstance(snippet, FileSnippet)
        self.assertEqual(snippet.path, "src/long_file.py")
        self.assertEqual(snippet.start_line, 40)
        self.assertEqual(snippet.end_line, 44)
        self.assertTrue(snippet.truncated)
        self.assertIn("L42: line_42 = 42", snippet.numbered_content)
        self.assertEqual(
            snippet.numbered_content,
            "\n".join(f"L{i}: line_{i} = {i}" for i in range(40, 45)),
        )

        small_full = read_file(self.repo, "src/math_utils.py", start_line=1, end_line=120)
        self.assertFalse(small_full.truncated)
        self.assertEqual(small_full.start_line, 1)
        self.assertEqual(small_full.end_line, 5)
        self.assertTrue(small_full.numbered_content.startswith("L1: def add(a, b):"))

        char_capped = read_file(self.repo, "src/long_file.py", start_line=1, end_line=50, max_chars=45)
        self.assertTrue(char_capped.truncated)
        self.assertLessEqual(len(char_capped.numbered_content), 45)
        self.assertLess(char_capped.end_line, 50)

        with self.assertRaises((ValueError, PermissionError)):
            read_file(self.repo, ".env")


class TestSandboxAndEdits(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        (self.repo / "calc.py").write_text(
            "def add(a, b):\n    return a - b  # bug\n",
            encoding="utf-8",
        )
        (self.repo / "test_calc.py").write_text(
            "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
        (self.repo / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
        self.fix_edit = ProposedEdit(
            path="calc.py",
            original_snippet="    return a - b  # bug",
            replacement_snippet="    return a + b",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_apply_edits_to_copy_never_mutates_original(self) -> None:
        before_original = (self.repo / "calc.py").read_text(encoding="utf-8")
        temp_path, unified_diff = apply_edits_to_copy(self.repo, [self.fix_edit])
        try:
            self.assertTrue(temp_path.exists())
            self.assertNotEqual(temp_path.resolve(), self.repo.resolve())
            self.assertIn("return a + b", (temp_path / "calc.py").read_text(encoding="utf-8"))
            self.assertFalse((temp_path / ".env").exists())
            self.assertIn("-    return a - b  # bug", unified_diff)
            self.assertIn("+    return a + b", unified_diff)
            self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before_original)
        finally:
            if temp_path.exists():
                import shutil

                shutil.rmtree(temp_path)

    def test_apply_approved_edits_requires_true(self) -> None:
        original_before = (self.repo / "calc.py").read_text(encoding="utf-8")

        for disallowed in (False, None, 1, "true"):
            with self.subTest(approved=disallowed):
                with self.assertRaises(PermissionError):
                    apply_approved_edits(self.repo, [self.fix_edit], approved=disallowed)  # type: ignore[arg-type]
                self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), original_before)

        modified = apply_approved_edits(self.repo, [self.fix_edit], approved=True)
        self.assertEqual(modified, ["calc.py"])
        self.assertIn("return a + b", (self.repo / "calc.py").read_text(encoding="utf-8"))

    def test_apply_approved_edits_is_atomic_on_error(self) -> None:
        before = (self.repo / "calc.py").read_text(encoding="utf-8")
        bad_second = ProposedEdit(
            path="test_calc.py",
            original_snippet="NON_EXISTENT_SNIPPET",
            replacement_snippet="X",
        )
        with self.assertRaises(ValueError):
            apply_approved_edits(self.repo, [self.fix_edit, bad_second], approved=True)
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before)

    def test_ensure_sandbox_image_mocked(self) -> None:
        with patch("app.sandbox.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="[]", stderr="")
            img = ensure_sandbox_image("codebase-sandbox:latest")
            self.assertEqual(img, "codebase-sandbox:latest")
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args[0][0][:3], ["docker", "image", "inspect"])

        with patch("app.sandbox.subprocess.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(returncode=1, stdout="", stderr="No such image"),
                MagicMock(returncode=0, stdout="Successfully built", stderr=""),
            ]
            img = ensure_sandbox_image("codebase-sandbox:latest")
            self.assertEqual(img, "codebase-sandbox:latest")
            self.assertEqual(mock_run.call_count, 2)
            build_cmd = mock_run.call_args_list[1][0][0]
            self.assertEqual(build_cmd[:4], ["docker", "build", "-t", "codebase-sandbox:latest"])

    def test_run_tests_in_sandbox_mocked_flags_trim_timeout_and_cleanup(self) -> None:
        observed_mount_paths: list[Path] = []
        long_output = "A" * 5000

        def fake_run(cmd, **_kwargs):
            for idx, arg in enumerate(cmd):
                if arg == "-v" and idx + 1 < len(cmd):
                    host_dir = Path(cmd[idx + 1].split(":", 1)[0])
                    observed_mount_paths.append(host_dir)
                    self.assertTrue(host_dir.exists())
                    self.assertIn("return a + b", (host_dir / "calc.py").read_text(encoding="utf-8"))
            return MagicMock(returncode=0, stdout=long_output, stderr=long_output)

        before_repo = (self.repo / "calc.py").read_text(encoding="utf-8")
        with patch("app.sandbox.subprocess.run", side_effect=fake_run) as mock_run:
            res = run_tests_in_sandbox(self.repo, edits=[self.fix_edit], test_cmd="pytest -q", timeout_sec=15)

        self.assertIsInstance(res, SandboxResult)
        self.assertTrue(res.passed)
        self.assertEqual(res.exit_code, 0)
        self.assertFalse(res.timed_out)
        self.assertLessEqual(len(res.stdout), 4000)
        self.assertLessEqual(len(res.stderr), 4000)
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before_repo)

        cmd_args = mock_run.call_args[0][0]
        for flag in ("--rm", "--network=none", "--memory=256m", "--cpus=1"):
            self.assertIn(flag, cmd_args)
        self.assertEqual(len(observed_mount_paths), 1)
        self.assertFalse(observed_mount_paths[0].exists())

    def test_run_tests_in_sandbox_mocked_timeout_cleans_up(self) -> None:
        mounted: list[Path] = []

        def fake_timeout(cmd, **_kwargs):
            if cmd[:2] == ["docker", "run"]:
                for idx, arg in enumerate(cmd):
                    if arg == "-v" and idx + 1 < len(cmd):
                        mounted.append(Path(cmd[idx + 1].split(":", 1)[0]))
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=2, output=b"partial out", stderr=b"")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("app.sandbox.subprocess.run", side_effect=fake_timeout):
            res = run_tests_in_sandbox(self.repo, timeout_sec=2)

        self.assertFalse(res.passed)
        self.assertTrue(res.timed_out)
        self.assertEqual(res.stdout, "partial out")
        self.assertIn("timed out", res.stderr.lower())
        self.assertEqual(len(mounted), 1)
        self.assertFalse(mounted[0].exists())

    @unittest.skipUnless(_docker_available(), "Docker daemon not accessible in current environment")
    def test_real_docker_sandbox_execution_keeps_repo_untouched(self) -> None:
        ensure_sandbox_image("codebase-sandbox:latest")
        before_text = (self.repo / "calc.py").read_text(encoding="utf-8")

        failing = run_tests_in_sandbox(self.repo, edits=None, test_cmd="pytest -q", timeout_sec=30)
        self.assertFalse(failing.passed)
        self.assertNotEqual(failing.exit_code, 0)

        passing = run_tests_in_sandbox(self.repo, edits=[self.fix_edit], test_cmd="pytest -q", timeout_sec=30)
        self.assertTrue(passing.passed, msg=f"stdout={passing.stdout}\nstderr={passing.stderr}")
        self.assertEqual(passing.exit_code, 0)
        self.assertFalse(passing.timed_out)
        self.assertEqual((self.repo / "calc.py").read_text(encoding="utf-8"), before_text)


class TestBudgetGuard(unittest.TestCase):
    def test_trim_tool_output(self) -> None:
        self.assertEqual(trim_tool_output("hello", max_chars=100), "hello")
        long_text = "START-" + ("x" * 4000) + "-END"
        trimmed = trim_tool_output(long_text, max_chars=200)
        self.assertLessEqual(len(trimmed), 200)
        self.assertTrue(trimmed.startswith("START-"))
        self.assertTrue(trimmed.endswith("-END"))
        self.assertEqual(trim_tool_output("abcdef", max_chars=4), "abcd")

    def test_pricing_for_flash_and_flash_lite(self) -> None:
        guard = BudgetGuard(model="gemini-3.5-flash-lite")
        lite_cost = guard.estimate_cost(1_000_000, 1_000_000, model="gemini-3.5-flash-lite")
        self.assertAlmostEqual(lite_cost, 2.80, places=6)

        flash_cost = guard.estimate_cost(1_000_000, 1_000_000, model="gemini-3.5-flash")
        self.assertAlmostEqual(flash_cost, 10.50, places=6)

    def test_step_cost_context_and_time_limits(self) -> None:
        # Step limit
        g_steps = BudgetGuard(max_steps=2, max_seconds=120.0, max_cost_usd=0.05, max_context_chars=24000)
        s1 = g_steps.record_step(input_tokens=100, output_tokens=50, context_chars=500)
        self.assertIsInstance(s1, BudgetSnapshot)
        self.assertFalse(s1.budget_exceeded)
        self.assertIsNone(s1.stop_reason)
        s2 = g_steps.record_step(input_tokens=100, output_tokens=50, context_chars=1000)
        self.assertTrue(s2.budget_exceeded)
        self.assertIn("step", (s2.stop_reason or "").lower())

        # Cost limit
        g_cost = BudgetGuard(max_steps=15, max_cost_usd=0.01, model="gemini-3.5-flash")
        s_cost = g_cost.record_step(input_tokens=10_000, output_tokens=1_000)
        # 10k * $1.50/1M + 1k * $9/1M = $0.015 + $0.009 = $0.024 > $0.01
        self.assertAlmostEqual(s_cost.estimated_cost_usd, 0.024, places=6)
        self.assertTrue(s_cost.budget_exceeded)
        self.assertIn("cost", (s_cost.stop_reason or "").lower())

        # Context char limit
        g_ctx = BudgetGuard(max_context_chars=100)
        self.assertFalse(g_ctx.set_context_chars(100).budget_exceeded)
        s_ctx = g_ctx.set_context_chars(101)
        self.assertTrue(s_ctx.budget_exceeded)
        self.assertIn("context", (s_ctx.stop_reason or "").lower())

        # Time limit
        g_time = BudgetGuard(max_seconds=5.0)
        s_time = g_time.snapshot(now=g_time.start_time + 5.1)
        self.assertTrue(s_time.budget_exceeded)
        self.assertIn("time", (s_time.stop_reason or "").lower())


if __name__ == "__main__":
    unittest.main()
