"""Pydantic data models for codebase assistant tools, sandbox, and budget guards."""

from typing import Optional

from pydantic import BaseModel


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
