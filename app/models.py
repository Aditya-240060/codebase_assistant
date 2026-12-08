"""Pydantic data models for codebase assistant tools, sandbox, budget, and agent."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr, model_validator


class FileLineMatch(BaseModel):
    """A single line match returned by repository code search."""

    path: str
    line_number: int
    line_text: str


class FileSnippet(BaseModel):
    """A line-numbered slice of a repository file."""

    path: str
    start_line: int
    end_line: int
    numbered_content: str
    truncated: bool


class ProposedEdit(BaseModel):
    """A proposed snippet replacement and its unified diff for a repository file."""

    path: str
    original_snippet: str
    replacement_snippet: str
    unified_diff: str = ""


class SandboxResult(BaseModel):
    """Execution outcome from running tests inside the isolated Docker sandbox."""

    passed: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_seconds: float = 0.0
    command: str = ""


class BudgetSnapshot(BaseModel):
    """Current resource, token, cost, and context usage snapshot."""

    elapsed_seconds: float
    steps_used: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    context_chars: int
    budget_exceeded: bool
    stop_reason: Optional[str] = None


class ToolTraceStep(BaseModel):
    """Single step recorded during an agent execution trace."""

    step: int
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    output_preview: str = ""
    duration_seconds: float = 0.0


class CodeCitation(BaseModel):
    """Exact file and line-range citation grounding an agent claim or fix."""

    path: str
    start_line: int
    end_line: int
    reason: str = ""


class ToolCallArgs(BaseModel):
    """Typed tool arguments for structured Gemini tool-call outputs."""

    rel_path: Optional[str] = None
    pattern: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    max_files: Optional[int] = None
    max_matches: Optional[int] = None
    max_chars: Optional[int] = None

    @model_validator(mode="before")
    @classmethod
    def _accept_path_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "path" in data and "rel_path" not in data:
            copied = dict(data)
            copied["rel_path"] = copied.pop("path")
            return copied
        return data


class AgentAction(BaseModel):
    """Structured tool-call or final-response decision returned by the LLM."""

    action_type: Literal["tool_call", "final_answer", "propose_edits"]
    thought: str = ""
    tool_name: Optional[Literal["list_files", "search_code", "read_file"]] = None
    tool_args: Optional[ToolCallArgs] = None
    answer: str = ""
    citations: list[CodeCitation] = Field(default_factory=list)
    proposed_edits: list[ProposedEdit] = Field(default_factory=list)


def _default_budget_snapshot() -> BudgetSnapshot:
    return BudgetSnapshot(
        elapsed_seconds=0.0,
        steps_used=0,
        input_tokens=0,
        output_tokens=0,
        estimated_cost_usd=0.0,
        context_chars=0,
        budget_exceeded=False,
        stop_reason=None,
    )


class AgentRunResult(BaseModel):
    """Final structured result of an agent QA or Fix run."""

    mode: Literal["qa", "fix"]
    task: str
    repo_root: str
    answer: str = ""
    citations: list[CodeCitation] = Field(default_factory=list)
    proposed_edits: list[ProposedEdit] = Field(default_factory=list)
    unified_diff: str = ""
    sandbox_result: Optional[SandboxResult] = None
    approval_required: bool = False
    approved: bool = False
    applied: bool = False
    trace: list[ToolTraceStep] = Field(default_factory=list)
    budget: BudgetSnapshot = Field(default_factory=_default_budget_snapshot)
    harness_mode: Literal["enhanced", "baseline"] = "enhanced"

    _thread_id: Optional[str] = PrivateAttr(default=None)
