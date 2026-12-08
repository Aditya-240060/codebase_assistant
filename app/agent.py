"""LangGraph coding agent supporting grounded Q&A, sandboxed bug fixing, compaction, and human approval."""

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.budget import BudgetGuard, trim_tool_output
from app.context_manager import ContextManager
from app.llm import GeminiLLM
from app.models import (
    AgentAction,
    AgentRunResult,
    BudgetSnapshot,
    CodeCitation,
    ProposedEdit,
    SandboxResult,
    ToolCallArgs,
    ToolTraceStep,
)
from app.repo_tools import PathGuardError, list_files, read_file, resolve_repo_path, search_code
from app.sandbox import apply_approved_edits, preview_unified_diff, run_tests_in_sandbox
from app.tracer import DEFAULT_TRACE_PATH, save_run_trace


class AgentState(TypedDict):
    """Serializable LangGraph state checkpointed across agent nodes."""

    repo_root: str
    task: str
    mode: Literal["qa", "fix"]
    test_cmd: str
    harness_mode: Literal["enhanced", "baseline"]
    max_fix_attempts: int
    fix_attempts: int
    next_phase: str
    pending_action: Optional[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    observed_citations: list[dict[str, Any]]
    proposed_edits: list[dict[str, Any]]
    unified_diff: str
    sandbox_result: Optional[dict[str, Any]]
    approval_required: bool
    approved: bool
    applied: bool
    trace: list[dict[str, Any]]
    budget: dict[str, Any]
    stop_reason: Optional[str]


_ENHANCED_QA_SYSTEM = (
    "You are a precise codebase assistant running in read-only Q&A mode. "
    "Use list_files, search_code, and read_file to inspect exact files and lines before answering. "
    "When ready, respond with action_type='final_answer', a concise grounded answer, and exact "
    "CodeCitation entries (path, start_line, end_line, reason) matching lines you actually read."
)

_BASELINE_QA_SYSTEM = (
    "You are a codebase assistant in Q&A mode. "
    "Use repository tools if needed and respond with action_type='final_answer' and an answer."
)

_ENHANCED_FIX_SYSTEM = (
    "You are a careful software debugging agent running in sandboxed fix mode. "
    "First inspect relevant files using list_files, search_code, and read_file so you know exact lines. "
    "Then respond with action_type='propose_edits' containing minimal ProposedEdit entries "
    "(path, original_snippet copied verbatim from the file, replacement_snippet) plus citations. "
    "If sandbox tests fail, carefully read the sandbox error and revise your ProposedEdits."
)

_BASELINE_FIX_SYSTEM = (
    "You are a software debugging agent in single-shot fix mode. "
    "Inspect relevant files and respond with action_type='propose_edits' containing ProposedEdit entries."
)


def _system_prompt(mode: Literal["qa", "fix"], harness_mode: Literal["enhanced", "baseline"]) -> str:
    if mode == "qa":
        return _ENHANCED_QA_SYSTEM if harness_mode == "enhanced" else _BASELINE_QA_SYSTEM
    return _ENHANCED_FIX_SYSTEM if harness_mode == "enhanced" else _BASELINE_FIX_SYSTEM


def _sanitize_citations(
    repo_root: str,
    raw_citations: list[dict[str, Any]],
    fallback_citations: list[dict[str, Any]],
    harness_mode: Literal["enhanced", "baseline"],
) -> list[CodeCitation]:
    valid: list[CodeCitation] = []
    root = Path(repo_root).resolve()

    for item in raw_citations:
        try:
            citation = CodeCitation.model_validate(item)
            resolved = resolve_repo_path(root, citation.path)
            rel_posix = resolved.relative_to(root).as_posix()
            valid.append(
                CodeCitation(
                    path=rel_posix,
                    start_line=citation.start_line,
                    end_line=citation.end_line,
                    reason=citation.reason,
                )
            )
        except Exception:
            continue

    if not valid and harness_mode == "enhanced":
        seen: set[tuple[str, int, int]] = set()
        for item in fallback_citations:
            try:
                citation = CodeCitation.model_validate(item)
                key = (citation.path, citation.start_line, citation.end_line)
                if key not in seen:
                    seen.add(key)
                    valid.append(citation)
            except Exception:
                continue

    return valid


def _execute_read_only_tool(
    repo_root: str,
    tool_name: str,
    args: ToolCallArgs,
) -> tuple[str, list[CodeCitation]]:
    citations: list[CodeCitation] = []

    if tool_name == "list_files":
        files = list_files(repo_root, max_files=args.max_files or 200)
        return ("\n".join(files) if files else "(no files found)"), citations

    if tool_name == "search_code":
        matches = search_code(
            repo_root,
            pattern=args.pattern or "",
            max_matches=args.max_matches or 30,
        )
        if not matches:
            return "(no matches found)", citations
        lines = [f"{m.path}:L{m.line_number}: {m.line_text}" for m in matches]
        for m in matches[:10]:
            citations.append(
                CodeCitation(
                    path=m.path,
                    start_line=m.line_number,
                    end_line=m.line_number,
                    reason=f"Matched pattern {args.pattern!r}",
                )
            )
        return "\n".join(lines), citations

    if tool_name == "read_file":
        snippet = read_file(
            repo_root,
            rel_path=args.rel_path or "",
            start_line=args.start_line or 1,
            end_line=args.end_line or 120,
            max_chars=args.max_chars or 6000,
        )
        citations.append(
            CodeCitation(
                path=snippet.path,
                start_line=snippet.start_line,
                end_line=snippet.end_line,
                reason="Inspected file snippet",
            )
        )
        header = f"[{snippet.path} L{snippet.start_line}-L{snippet.end_line} truncated={snippet.truncated}]"
        body = snippet.numbered_content or "(empty)"
        return f"{header}\n{body}", citations

    raise ValueError(f"Unsupported tool: {tool_name}")


def _build_agent_graph(
    llm: GeminiLLM,
    budget: BudgetGuard,
    context_mgr: ContextManager,
    sandbox_runner: Optional[Callable[..., SandboxResult]],
    on_step: Optional[Callable[[ToolTraceStep], None]],
):
    """Build and compile the LangGraph StateGraph with MemorySaver and approval interrupt."""

    def _emit_trace(
        state: AgentState,
        tool_name: str,
        args: dict[str, Any],
        output: str,
        duration_seconds: float,
    ) -> list[dict[str, Any]]:
        step_num = len(state["trace"]) + 1
        step_obj = ToolTraceStep(
            step=step_num,
            tool_name=tool_name,
            args=args,
            output_preview=trim_tool_output(output, max_chars=400),
            duration_seconds=round(duration_seconds, 4),
        )
        if on_step is not None:
            on_step(step_obj)
        return [*state["trace"], step_obj.model_dump(mode="json")]

    def plan_or_act(state: AgentState) -> dict[str, Any]:
        snap = budget.snapshot()
        if snap.budget_exceeded:
            stop_msg = snap.stop_reason or "Budget limit exceeded"
            next_phase = (
                "approval_gate"
                if state["mode"] == "fix" and state["proposed_edits"] and state["unified_diff"]
                else "finalize"
            )
            answer = state["answer"] or f"Stopped due to budget guard: {stop_msg}"
            return {
                "next_phase": next_phase,
                "answer": answer,
                "stop_reason": stop_msg,
                "budget": snap.model_dump(mode="json"),
            }

        extra = f"Mode: {state['mode']} | Harness: {state['harness_mode']}"
        if state["mode"] == "fix":
            extra += f" | Fix attempts used: {state['fix_attempts']}/{state['max_fix_attempts']}"
        prompt = context_mgr.render_prompt(extra_instruction=extra)

        budget.record_step(context_chars=len(prompt))
        sys_inst = _system_prompt(state["mode"], state["harness_mode"])
        t0 = time.monotonic()
        try:
            action = llm.generate_structured(
                prompt,
                AgentAction,
                system_instruction=sys_inst,
                budget=budget,
                context_chars=len(prompt),
            )
        except Exception as exc:
            dt = time.monotonic() - t0
            err_msg = f"LLM invocation failed: {exc}"
            trace = _emit_trace(state, "llm_error", {}, err_msg, dt)
            next_phase = (
                "approval_gate"
                if state["mode"] == "fix" and state["proposed_edits"] and state["unified_diff"]
                else "finalize"
            )
            return {
                "next_phase": next_phase,
                "answer": state["answer"] or err_msg,
                "trace": trace,
                "budget": budget.snapshot().model_dump(mode="json"),
            }

        snap_after = budget.snapshot()

        if action.action_type == "tool_call" and action.tool_name:
            return {
                "next_phase": "execute_tool",
                "pending_action": action.model_dump(mode="json"),
                "budget": snap_after.model_dump(mode="json"),
            }

        if state["mode"] == "qa" or action.action_type == "final_answer":
            return {
                "next_phase": "finalize",
                "pending_action": None,
                "answer": action.answer or action.thought,
                "citations": [c.model_dump(mode="json") for c in action.citations],
                "budget": snap_after.model_dump(mode="json"),
            }

        # mode == "fix" and action_type == "propose_edits"
        if not action.proposed_edits:
            if (
                state["harness_mode"] == "enhanced"
                and state["fix_attempts"] < state["max_fix_attempts"]
                and budget.can_continue()
            ):
                context_mgr.add_step(
                    step=len(state["trace"]) + 1,
                    tool_name="propose_edits",
                    args={},
                    raw_output="Model returned propose_edits with 0 edits; must supply concrete ProposedEdit entries.",
                    is_sandbox_error=True,
                )
                return {
                    "next_phase": "reflect",
                    "fix_attempts": state["fix_attempts"] + 1,
                    "budget": budget.snapshot().model_dump(mode="json"),
                }
            return {
                "next_phase": "finalize",
                "answer": action.answer or action.thought or "No edits proposed.",
                "citations": [c.model_dump(mode="json") for c in action.citations],
                "budget": snap_after.model_dump(mode="json"),
            }

        return {
            "next_phase": "run_sandbox",
            "pending_action": None,
            "answer": action.answer or action.thought,
            "citations": [c.model_dump(mode="json") for c in action.citations],
            "proposed_edits": [e.model_dump(mode="json") for e in action.proposed_edits],
            "budget": snap_after.model_dump(mode="json"),
        }

    def execute_tool(state: AgentState) -> dict[str, Any]:
        action = AgentAction.model_validate(state["pending_action"])
        tool_name = action.tool_name or ""
        args = action.tool_args or ToolCallArgs()
        args_dict = args.model_dump(exclude_none=True)

        t0 = time.monotonic()
        new_citations: list[CodeCitation] = []
        try:
            output, new_citations = _execute_read_only_tool(state["repo_root"], tool_name, args)
        except Exception as exc:
            output = f"Tool error ({type(exc).__name__}): {exc}"
        dt = time.monotonic() - t0

        step_num = len(state["trace"]) + 1
        trimmed_output = context_mgr.add_step(
            step=step_num,
            tool_name=tool_name,
            args=args_dict,
            raw_output=output,
        )
        trace = _emit_trace(state, tool_name, args_dict, trimmed_output, dt)
        observed = [
            *state["observed_citations"],
            *[c.model_dump(mode="json") for c in new_citations],
        ]
        return {
            "pending_action": None,
            "observed_citations": observed,
            "trace": trace,
            "budget": budget.snapshot().model_dump(mode="json"),
        }

    def run_sandbox_node(state: AgentState) -> dict[str, Any]:
        attempt = state["fix_attempts"] + 1
        edits = [ProposedEdit.model_validate(e) for e in state["proposed_edits"]]
        runner = sandbox_runner if sandbox_runner is not None else run_tests_in_sandbox

        t0 = time.monotonic()
        unified_diff = ""
        try:
            unified_diff = preview_unified_diff(state["repo_root"], edits)
        except PathGuardError as exc:
            dt = time.monotonic() - t0
            sb_res = SandboxResult(
                passed=False,
                exit_code=1,
                stderr=f"Security path guard blocked edit: {exc}",
                duration_seconds=round(dt, 4),
                command="preview_unified_diff",
            )
            step_num = len(state["trace"]) + 1
            context_mgr.add_step(
                step=step_num,
                tool_name="run_tests_in_sandbox",
                args={"test_cmd": state["test_cmd"], "attempt": attempt},
                raw_output=sb_res.stderr,
                is_sandbox_error=True,
            )
            trace = _emit_trace(
                state,
                "run_tests_in_sandbox",
                {"test_cmd": state["test_cmd"], "attempt": attempt},
                sb_res.stderr,
                dt,
            )
            return {
                "fix_attempts": attempt,
                "unified_diff": "",
                "sandbox_result": sb_res.model_dump(mode="json"),
                "next_phase": "finalize",
                "answer": f"Proposed edit blocked by path guard: {exc}",
                "trace": trace,
                "budget": budget.snapshot().model_dump(mode="json"),
            }
        except Exception as exc:
            dt = time.monotonic() - t0
            sb_res = SandboxResult(
                passed=False,
                exit_code=1,
                stderr=f"Edit could not be applied cleanly: {exc}",
                duration_seconds=round(dt, 4),
                command="apply_edits_to_copy",
            )
            step_num = len(state["trace"]) + 1
            context_mgr.add_step(
                step=step_num,
                tool_name="run_tests_in_sandbox",
                args={"test_cmd": state["test_cmd"], "attempt": attempt},
                raw_output=sb_res.stderr,
                is_sandbox_error=True,
            )
            trace = _emit_trace(
                state,
                "run_tests_in_sandbox",
                {"test_cmd": state["test_cmd"], "attempt": attempt},
                sb_res.stderr,
                dt,
            )
            can_retry = (
                state["harness_mode"] == "enhanced"
                and attempt < state["max_fix_attempts"]
                and budget.can_continue()
            )
            return {
                "fix_attempts": attempt,
                "unified_diff": "",
                "sandbox_result": sb_res.model_dump(mode="json"),
                "next_phase": "reflect" if can_retry else "finalize",
                "answer": state["answer"] or sb_res.stderr,
                "trace": trace,
                "budget": budget.snapshot().model_dump(mode="json"),
            }

        annotated_edits = [
            ProposedEdit(
                path=e.path,
                original_snippet=e.original_snippet,
                replacement_snippet=e.replacement_snippet,
                unified_diff=unified_diff,
            ).model_dump(mode="json")
            for e in edits
        ]

        sb_res = runner(
            state["repo_root"],
            edits=edits,
            test_cmd=state["test_cmd"],
        )
        dt = time.monotonic() - t0
        combined_output = "\n".join(
            part
            for part in (
                f"passed={sb_res.passed} exit_code={sb_res.exit_code} timed_out={sb_res.timed_out}",
                f"STDOUT:\n{sb_res.stdout}" if sb_res.stdout else "",
                f"STDERR:\n{sb_res.stderr}" if sb_res.stderr else "",
            )
            if part
        )

        step_num = len(state["trace"]) + 1
        context_mgr.add_step(
            step=step_num,
            tool_name="run_tests_in_sandbox",
            args={"test_cmd": state["test_cmd"], "attempt": attempt},
            raw_output=combined_output,
            is_sandbox_error=not sb_res.passed,
        )
        trace = _emit_trace(
            state,
            "run_tests_in_sandbox",
            {"test_cmd": state["test_cmd"], "attempt": attempt},
            combined_output,
            dt,
        )

        if sb_res.passed:
            next_phase = "approval_gate"
        elif (
            state["harness_mode"] == "enhanced"
            and attempt < state["max_fix_attempts"]
            and budget.can_continue()
        ):
            next_phase = "reflect"
        else:
            next_phase = "approval_gate"

        return {
            "fix_attempts": attempt,
            "proposed_edits": annotated_edits,
            "unified_diff": unified_diff,
            "sandbox_result": sb_res.model_dump(mode="json"),
            "next_phase": next_phase,
            "trace": trace,
            "budget": budget.snapshot().model_dump(mode="json"),
        }

    def reflect_node(state: AgentState) -> dict[str, Any]:
        sb_dict = state.get("sandbox_result") or {}
        err_preview = sb_dict.get("stderr") or sb_dict.get("stdout") or "Sandbox tests failed."
        reflection_msg = (
            f"Sandbox attempt {state['fix_attempts']}/{state['max_fix_attempts']} failed. "
            f"Analyze the failure and propose a corrected minimal edit or inspect more lines.\n"
            f"{err_preview}"
        )
        trace = _emit_trace(
            state,
            "reflect",
            {"attempt": state["fix_attempts"]},
            reflection_msg,
            0.0,
        )
        return {
            "next_phase": "plan_or_act",
            "trace": trace,
            "budget": budget.snapshot().model_dump(mode="json"),
        }

    def approval_gate_node(state: AgentState) -> dict[str, Any]:
        return {
            "approval_required": bool(state["proposed_edits"]),
            "approved": False,
            "applied": False,
            "budget": budget.snapshot().model_dump(mode="json"),
        }

    def apply_edits_node(state: AgentState) -> dict[str, Any]:
        if state.get("approved") is True and state["proposed_edits"]:
            edits = [ProposedEdit.model_validate(e) for e in state["proposed_edits"]]
            apply_approved_edits(state["repo_root"], edits, approved=True)
            return {
                "approval_required": False,
                "applied": True,
                "budget": budget.snapshot().model_dump(mode="json"),
            }
        return {
            "applied": False,
            "budget": budget.snapshot().model_dump(mode="json"),
        }

    def finalize_node(state: AgentState) -> dict[str, Any]:
        return {
            "approval_required": False,
            "approved": False,
            "applied": False,
            "budget": budget.snapshot().model_dump(mode="json"),
        }

    def _route_after_plan(state: AgentState) -> str:
        return state["next_phase"]

    def _route_after_sandbox(state: AgentState) -> str:
        return state["next_phase"]

    graph = StateGraph(AgentState)
    graph.add_node("plan_or_act", plan_or_act)
    graph.add_node("execute_tool", execute_tool)
    graph.add_node("run_sandbox", run_sandbox_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("apply_edits", apply_edits_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan_or_act")
    graph.add_conditional_edges(
        "plan_or_act",
        _route_after_plan,
        {
            "execute_tool": "execute_tool",
            "run_sandbox": "run_sandbox",
            "reflect": "reflect",
            "approval_gate": "approval_gate",
            "finalize": "finalize",
        },
    )
    graph.add_edge("execute_tool", "plan_or_act")
    graph.add_conditional_edges(
        "run_sandbox",
        _route_after_sandbox,
        {
            "reflect": "reflect",
            "approval_gate": "approval_gate",
            "finalize": "finalize",
        },
    )
    graph.add_edge("reflect", "plan_or_act")
    graph.add_edge("approval_gate", "apply_edits")
    graph.add_edge("apply_edits", END)
    graph.add_edge("finalize", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer, interrupt_before=["apply_edits"])


def run_agent(
    repo_root: str | Path,
    task: str,
    mode: Literal["qa", "fix"] = "qa",
    test_cmd: str = "pytest -q",
    harness_mode: Literal["enhanced", "baseline"] = "enhanced",
    on_step: Optional[Callable[[ToolTraceStep], None]] = None,
    *,
    llm: Optional[GeminiLLM] = None,
    budget: Optional[BudgetGuard] = None,
    max_fix_attempts: int = 3,
    trace_path: Optional[str | Path] = DEFAULT_TRACE_PATH,
    sandbox_runner: Optional[Callable[..., SandboxResult]] = None,
) -> AgentRunResult:
    """Run the LangGraph coding agent in Q&A or sandboxed Fix mode."""
    resolved_root = str(Path(repo_root).resolve())
    effective_max_fix_attempts = max_fix_attempts if harness_mode == "enhanced" else 1
    guard = budget or BudgetGuard()
    task_header = f"Task: {task}\nRepository: {resolved_root}"
    ctx_mgr = ContextManager(
        budget=guard,
        task_context=task_header,
        enable_compaction=(harness_mode == "enhanced"),
    )
    active_llm = llm or GeminiLLM()

    compiled = _build_agent_graph(
        llm=active_llm,
        budget=guard,
        context_mgr=ctx_mgr,
        sandbox_runner=sandbox_runner,
        on_step=on_step,
    )

    thread_id = uuid.uuid4().hex
    initial_state: AgentState = {
        "repo_root": resolved_root,
        "task": task,
        "mode": mode,
        "test_cmd": test_cmd,
        "harness_mode": harness_mode,
        "max_fix_attempts": effective_max_fix_attempts,
        "fix_attempts": 0,
        "next_phase": "plan_or_act",
        "pending_action": None,
        "answer": "",
        "citations": [],
        "observed_citations": [],
        "proposed_edits": [],
        "unified_diff": "",
        "sandbox_result": None,
        "approval_required": False,
        "approved": False,
        "applied": False,
        "trace": [],
        "budget": guard.snapshot().model_dump(mode="json"),
        "stop_reason": None,
    }

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": max(100, guard.max_steps * 6 + 20),
    }
    final_state = compiled.invoke(initial_state, config=config)

    citations = _sanitize_citations(
        resolved_root,
        final_state.get("citations", []),
        final_state.get("observed_citations", []),
        harness_mode,
    )
    proposed_edits = [
        ProposedEdit.model_validate(e) for e in final_state.get("proposed_edits", [])
    ]
    sandbox_raw = final_state.get("sandbox_result")
    sandbox_result = SandboxResult.model_validate(sandbox_raw) if sandbox_raw else None
    trace = [ToolTraceStep.model_validate(t) for t in final_state.get("trace", [])]
    budget_snap = BudgetSnapshot.model_validate(
        final_state.get("budget") or guard.snapshot().model_dump(mode="json")
    )

    result = AgentRunResult(
        mode=mode,
        task=task,
        repo_root=resolved_root,
        answer=final_state.get("answer", ""),
        citations=citations,
        proposed_edits=proposed_edits,
        unified_diff=final_state.get("unified_diff", ""),
        sandbox_result=sandbox_result,
        approval_required=bool(final_state.get("approval_required", False)),
        approved=bool(final_state.get("approved", False)),
        applied=bool(final_state.get("applied", False)),
        trace=trace,
        budget=budget_snap,
        harness_mode=harness_mode,
    )
    result._thread_id = thread_id

    if trace_path is not None:
        save_run_trace(result, trace_path=trace_path, run_id=thread_id)

    return result


def confirm_and_apply(result: AgentRunResult, approved: bool) -> AgentRunResult:
    """Apply proposed edits to repo_root only when approved is strictly True."""
    if approved is not True:
        return result.model_copy(
            update={
                "approved": False,
                "applied": False,
            }
        )

    if not result.proposed_edits:
        return result.model_copy(
            update={
                "approved": True,
                "applied": False,
                "approval_required": False,
            }
        )

    apply_approved_edits(result.repo_root, result.proposed_edits, approved=True)
    return result.model_copy(
        update={
            "approved": True,
            "applied": True,
            "approval_required": False,
        }
    )


def _format_cli_output(result: AgentRunResult) -> str:
    lines = [
        f"Mode: {result.mode} | Harness: {result.harness_mode}",
        f"Answer: {result.answer}",
    ]
    if result.citations:
        lines.append("Citations:")
        for c in result.citations:
            reason = f" — {c.reason}" if c.reason else ""
            lines.append(f"  - {c.path}:L{c.start_line}-L{c.end_line}{reason}")
    if result.unified_diff:
        lines.append("Proposed Diff:")
        lines.append(result.unified_diff)
    if result.sandbox_result is not None:
        sb = result.sandbox_result
        lines.append(f"Sandbox: passed={sb.passed} exit_code={sb.exit_code} timed_out={sb.timed_out}")
    lines.append(
        f"Budget: steps={result.budget.steps_used} cost=${result.budget.estimated_cost_usd:.6f} "
        f"tokens_in={result.budget.input_tokens} tokens_out={result.budget.output_tokens}"
    )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for running the coding agent without auto-applying edits."""
    parser = argparse.ArgumentParser(description="Run the LangGraph Codebase Assistant.")
    parser.add_argument("--repo", required=True, help="Path to target repository.")
    parser.add_argument("--mode", choices=["qa", "fix"], default="qa", help="Agent execution mode.")
    parser.add_argument("--task", required=True, help="Question or bug-fix task prompt.")
    parser.add_argument("--test-cmd", default="pytest -q", help="Test command for sandbox verification.")
    parser.add_argument(
        "--harness-mode",
        choices=["enhanced", "baseline"],
        default="enhanced",
        help="Harness configuration mode.",
    )
    args = parser.parse_args(argv)

    result = run_agent(
        repo_root=args.repo,
        task=args.task,
        mode=args.mode,
        test_cmd=args.test_cmd,
        harness_mode=args.harness_mode,
    )
    print(_format_cli_output(result))

    if result.mode == "fix" and result.approval_required and result.proposed_edits:
        if sys.stdin.isatty():
            choice = input("\nApply proposed edits to repository? [y/N]: ").strip().lower()
            updated = confirm_and_apply(result, approved=(choice in {"y", "yes"}))
            if updated.applied:
                print("Edits applied to repository.")
            else:
                print("Edits rejected; repository left untouched.")
        else:
            print("\nApproval required: edits were NOT applied (non-interactive session).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
