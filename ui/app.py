"""Interactive Streamlit UI for the Codebase Assistant & Human Approval Gate."""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.repo_tools import read_file  # noqa: E402

API_BASE_URL = os.getenv("CODEBASE_ASSISTANT_API_URL", "http://127.0.0.1:8000").rstrip("/")
POLL_INTERVAL_SECONDS = 0.4

SAMPLE_PROMPTS: list[tuple[str, str, str]] = [
    (
        "Q&A: Path Guard & Security",
        "qa",
        "How does resolve_repo_path block path traversal and sensitive files? Cite exact file paths and line numbers.",
    ),
    (
        "Q&A: Budget & Context Compaction",
        "qa",
        "How does BudgetGuard compute Gemini costs and how does ContextManager compact older exploration steps?",
    ),
    (
        "Fix: Resolve Failing Test",
        "fix",
        "Run the test suite, identify any failing test or bug, propose a minimal fix, and verify it in the Docker sandbox.",
    ),
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "repo_root_input": str(_PROJECT_ROOT),
        "mode_select": "qa",
        "harness_select": "enhanced",
        "test_cmd_input": "pytest -q",
        "task_input": "",
        "active_run_id": None,
        "run_data": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_sample_prompt(mode: str, prompt_text: str) -> None:
    st.session_state["mode_select"] = mode
    st.session_state["task_input"] = prompt_text


def _check_backend_health() -> bool:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=2.0)
        return resp.status_code == 200 and resp.json().get("status") == "ok"
    except requests.RequestException:
        return False


def _format_live_steps(steps: list[dict[str, Any]]) -> str:
    if not steps:
        return "_Waiting for first agent step..._"
    lines: list[str] = []
    for step in steps:
        num = step.get("step", "?")
        tool = step.get("tool_name", "unknown")
        dur = step.get("duration_seconds", 0.0)
        args = step.get("args") or {}
        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
        lines.append(f"- **Step {num}** `{tool}({args_str})` ({dur:.2f}s)")
    return "\n".join(lines)


def _render_sidebar() -> tuple[str, str, str, str]:
    with st.sidebar:
        st.header("Configuration")

        healthy = _check_backend_health()
        if healthy:
            st.success(f"API Connected: {API_BASE_URL}")
        else:
            st.error(f"API Unreachable: {API_BASE_URL}")

        repo_root = st.text_input(
            "Target Repository Path",
            key="repo_root_input",
            help="Local repository directory to inspect or fix.",
        )
        mode = st.selectbox("Mode", options=["qa", "fix"], key="mode_select")
        harness_mode = st.selectbox("Harness Mode", options=["enhanced", "baseline"], key="harness_select")
        test_cmd = st.text_input("Test Command", key="test_cmd_input")

        st.divider()
        st.subheader("Sample Prompts")
        for label, sample_mode, sample_text in SAMPLE_PROMPTS:
            st.button(
                label,
                use_container_width=True,
                on_click=_apply_sample_prompt,
                args=(sample_mode, sample_text),
            )

    return repo_root, mode, harness_mode, test_cmd


def _run_and_poll(repo_root: str, task: str, mode: str, test_cmd: str, harness_mode: str) -> None:
    payload = {
        "repo_root": repo_root,
        "task": task,
        "mode": mode,
        "test_cmd": test_cmd,
        "harness_mode": harness_mode,
    }
    try:
        start_resp = requests.post(f"{API_BASE_URL}/runs/start", json=payload, timeout=10.0)
    except requests.RequestException as exc:
        st.error(f"Failed to reach FastAPI backend at {API_BASE_URL}: {exc}")
        return

    if start_resp.status_code != 200:
        detail = start_resp.text
        try:
            detail = start_resp.json().get("detail", detail)
        except ValueError:
            pass
        st.error(f"Could not start run ({start_resp.status_code}): {detail}")
        return

    run_id = start_resp.json()["run_id"]
    st.session_state["active_run_id"] = run_id

    with st.status("Running agent...", expanded=True) as status_box:
        steps_box = st.empty()
        final_data: dict[str, Any] = {}
        while True:
            try:
                poll_resp = requests.get(f"{API_BASE_URL}/runs/{run_id}", timeout=10.0)
                poll_resp.raise_for_status()
                final_data = poll_resp.json()
            except requests.RequestException as exc:
                status_box.update(label="Polling failed", state="error")
                st.error(f"Error polling run {run_id}: {exc}")
                return

            steps = final_data.get("steps") or []
            steps_box.markdown(_format_live_steps(steps))

            current_status = final_data.get("status")
            if current_status != "running":
                st.session_state["run_data"] = final_data
                if current_status == "failed":
                    status_box.update(label=f"Run failed after {len(steps)} steps", state="error")
                elif current_status == "awaiting_approval":
                    status_box.update(
                        label=f"Awaiting human approval ({len(steps)} steps)",
                        state="complete",
                    )
                else:
                    status_box.update(
                        label=f"Completed in {len(steps)} steps",
                        state="complete",
                    )
                break

            status_box.update(
                label=f"Running agent ({len(steps)} tool calls)...",
                state="running",
            )
            time.sleep(POLL_INTERVAL_SECONDS)


def _send_approval(run_id: str, approved: bool) -> None:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/runs/{run_id}/approve",
            json={"approved": approved},
            timeout=15.0,
        )
    except requests.RequestException as exc:
        st.error(f"Approval request failed: {exc}")
        return

    if resp.status_code != 200:
        st.error(f"Approval failed ({resp.status_code}): {resp.text}")
        return

    updated_result = resp.json()
    run_data = dict(st.session_state.get("run_data") or {})
    run_data["result"] = updated_result
    run_data["status"] = "completed" if approved else "rejected"
    st.session_state["run_data"] = run_data
    st.rerun()


def _render_citations(repo_root: str, citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    st.subheader("Code Citations")
    for idx, cite in enumerate(citations, start=1):
        path = cite.get("path", "")
        start_line = cite.get("start_line", 1)
        end_line = cite.get("end_line", start_line)
        reason = cite.get("reason", "")
        header = f"{idx}. `{path}:L{start_line}-L{end_line}`"
        if reason:
            header += f" — {reason}"

        with st.expander(header, expanded=False):
            if repo_root and path:
                file_uri = (Path(repo_root) / path).resolve().as_uri()
                st.caption(f"Source: [{path}:L{start_line}-L{end_line}]({file_uri}#L{start_line}-L{end_line})")
                try:
                    snippet = read_file(
                        repo_root,
                        path,
                        start_line=max(1, int(start_line)),
                        end_line=max(int(start_line), int(end_line)),
                    )
                    st.code(snippet.numbered_content, language="python")
                except Exception as exc:
                    st.caption(f"Preview unavailable: {exc}")


def _render_results_panel() -> None:
    run_data = st.session_state.get("run_data")
    if not run_data:
        return

    run_id = run_data.get("run_id") or st.session_state.get("active_run_id")
    status = run_data.get("status", "unknown")
    error = run_data.get("error")
    result = run_data.get("result")

    if error:
        st.error(f"Run Error: {error}")

    if not result:
        return

    budget = result.get("budget") or {}
    sandbox_res = result.get("sandbox_result")
    total_tokens = int(budget.get("input_tokens", 0)) + int(budget.get("output_tokens", 0))

    if sandbox_res is None:
        sb_label = "N/A"
    elif sandbox_res.get("passed"):
        sb_label = "PASS"
    else:
        sb_label = "FAIL"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Steps", budget.get("steps_used", 0))
    m2.metric("Cost ($)", f"${float(budget.get('estimated_cost_usd', 0.0)):.5f}")
    m3.metric("Tokens", f"{total_tokens:,}")
    m4.metric("Sandbox Status", sb_label)

    if budget.get("budget_exceeded") and budget.get("stop_reason"):
        st.warning(f"Budget Guard Triggered: {budget['stop_reason']}")

    st.subheader("Answer")
    st.markdown(result.get("answer") or "_No summary returned._")

    _render_citations(result.get("repo_root", ""), result.get("citations") or [])

    if result.get("mode") == "fix" or result.get("proposed_edits") or sandbox_res is not None:
        st.divider()
        st.subheader("Proposed Unified Diff")
        unified_diff = result.get("unified_diff") or ""
        if unified_diff.strip():
            st.code(unified_diff, language="diff")
        else:
            st.info("No unified diff produced.")

        if sandbox_res is not None:
            st.subheader("Docker Sandbox Test Output")
            st.caption(
                f"Exit code: `{sandbox_res.get('exit_code')}` | "
                f"Timed out: `{sandbox_res.get('timed_out')}` | "
                f"Duration: `{sandbox_res.get('duration_seconds', 0.0):.2f}s`"
            )
            if sandbox_res.get("stdout"):
                st.markdown("**stdout**")
                st.code(sandbox_res["stdout"], language="text")
            if sandbox_res.get("stderr"):
                st.markdown("**stderr**")
                st.code(sandbox_res["stderr"], language="text")

        if status == "awaiting_approval" and result.get("approval_required") and not result.get("applied"):
            st.warning("Human approval is required before modifying the target repository.")
            col_approve, col_reject = st.columns(2)
            with col_approve:
                if st.button("Approve & Apply Fix", type="primary", use_container_width=True):
                    _send_approval(run_id, approved=True)
            with col_reject:
                if st.button("Reject Fix", use_container_width=True):
                    _send_approval(run_id, approved=False)
        elif result.get("applied"):
            st.success("Fix approved and applied to the repository.")
        elif status == "rejected":
            st.warning("Fix rejected. Target repository was left untouched.")

    trace_steps = result.get("trace") or run_data.get("steps") or []
    with st.expander(f"Step-by-Step Tool Trace ({len(trace_steps)} steps)", expanded=False):
        if not trace_steps:
            st.caption("No tool trace recorded.")
        for step in trace_steps:
            st.markdown(
                f"**Step {step.get('step')} — `{step.get('tool_name')}`** "
                f"({float(step.get('duration_seconds', 0.0)):.3f}s)"
            )
            if step.get("args"):
                st.code(json.dumps(step["args"], indent=2), language="json")
            if step.get("output_preview"):
                st.code(step["output_preview"], language="text")


def _render_recent_traces() -> None:
    with st.expander("Recent Saved Traces (.sandbox_tmp/traces.jsonl)", expanded=False):
        if st.button("Refresh Traces"):
            pass
        try:
            resp = requests.get(f"{API_BASE_URL}/traces", params={"limit": 10}, timeout=3.0)
            if resp.status_code == 200:
                traces = resp.json().get("traces") or []
                if not traces:
                    st.caption("No traces saved yet.")
                for item in traces:
                    st.markdown(
                        f"- `{item.get('timestamp_utc', '')}` | mode=`{item.get('mode')}` | "
                        f"harness=`{item.get('harness_mode')}` | task={item.get('task', '')[:80]}"
                    )
            else:
                st.caption(f"Could not fetch traces ({resp.status_code}).")
        except requests.RequestException:
            st.caption("Connect the FastAPI backend to inspect saved traces.")


def main() -> None:
    st.set_page_config(page_title="Codebase Assistant", layout="wide")
    _init_session_state()

    repo_root, mode, harness_mode, test_cmd = _render_sidebar()

    st.title("Codebase Assistant")
    st.caption("Grounded Code Q&A, Isolated Docker Sandbox Verification, and Human Approval Gate")

    task = st.text_area(
        "Task / Question",
        key="task_input",
        height=100,
        placeholder="Ask a codebase question or describe a bug to fix...",
    )

    if st.button("Run Agent", type="primary"):
        if not task.strip():
            st.warning("Please enter a task or question before running the agent.")
        else:
            _run_and_poll(repo_root, task, mode, test_cmd, harness_mode)

    _render_results_panel()
    _render_recent_traces()


if __name__ == "__main__":
    main()
