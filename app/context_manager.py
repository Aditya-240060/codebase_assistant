"""Context size tracking, tool-output trimming, and rolling exploration compaction."""

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.budget import BudgetGuard, trim_tool_output

_LINE_REF_RE = re.compile(r"L(\d+):")
_MATCH_REF_RE = re.compile(r"([^\s:]+):L(\d+)")


@dataclass
class ContextEntry:
    """Single step observation stored in active exploration history."""

    step: int
    tool_name: str
    args: dict[str, Any]
    output: str
    refs: list[str] = field(default_factory=list)
    is_sandbox_error: bool = False


def _format_args(args: dict[str, Any]) -> str:
    if not args:
        return ""
    parts = [f"{k}={v!r}" for k, v in args.items() if v is not None]
    return ", ".join(parts)


def _extract_refs(tool_name: str, args: dict[str, Any], output: str) -> list[str]:
    refs: list[str] = []

    if tool_name == "read_file":
        rel_path = args.get("rel_path") or args.get("path")
        if rel_path:
            line_nums = [int(m.group(1)) for m in _LINE_REF_RE.finditer(output)]
            if line_nums:
                refs.append(f"{rel_path}:L{min(line_nums)}-L{max(line_nums)}")
            else:
                s = args.get("start_line")
                e = args.get("end_line")
                if s is not None and e is not None:
                    refs.append(f"{rel_path}:L{s}-L{e}")
                else:
                    refs.append(str(rel_path))
    elif tool_name == "search_code":
        for match in _MATCH_REF_RE.finditer(output):
            ref = f"{match.group(1)}:L{match.group(2)}"
            if ref not in refs:
                refs.append(ref)
            if len(refs) >= 15:
                break
    elif tool_name == "list_files":
        for line in output.splitlines():
            candidate = line.strip()
            if candidate and not candidate.startswith("...") and ("/" in candidate or "." in candidate):
                if candidate not in refs:
                    refs.append(candidate)
                if len(refs) >= 15:
                    break
    else:
        rel_path = args.get("rel_path") or args.get("path")
        if rel_path:
            refs.append(str(rel_path))

    return refs


class ContextManager:
    """Tracks context character size and compacts older steps while preserving key facts."""

    def __init__(
        self,
        budget: BudgetGuard,
        task_context: str = "",
        tool_output_max_chars: int = 3000,
        keep_recent_steps: int = 2,
        enable_compaction: bool = True,
    ) -> None:
        self.budget = budget
        self.task_context = task_context
        self.tool_output_max_chars = tool_output_max_chars
        self.keep_recent_steps = keep_recent_steps
        self.enable_compaction = enable_compaction

        self.entries: list[ContextEntry] = []
        self.summary_lines: list[str] = []
        self.preserved_refs: list[str] = []
        self.latest_sandbox_error: Optional[str] = None
        self.compaction_count: int = 0

    @property
    def summary(self) -> str:
        """Return rolling summary text including preserved references and latest sandbox error."""
        sections: list[str] = []
        if self.summary_lines:
            sections.append("\n".join(self.summary_lines))
        if self.preserved_refs:
            sections.append("Preserved refs: " + ", ".join(self.preserved_refs))
        if self.latest_sandbox_error:
            sections.append("Latest sandbox error: " + self.latest_sandbox_error)
        return "\n".join(sections)

    def _add_refs(self, refs: list[str]) -> None:
        for ref in refs:
            if ref not in self.preserved_refs:
                self.preserved_refs.append(ref)

    def add_step(
        self,
        step: int,
        tool_name: str,
        args: dict[str, Any],
        raw_output: str,
        *,
        is_sandbox_error: bool = False,
    ) -> str:
        """Trim tool output, append step observation, compact if needed, and update BudgetGuard."""
        trimmed = trim_tool_output(raw_output, max_chars=self.tool_output_max_chars)
        refs = _extract_refs(tool_name, args, trimmed)
        self._add_refs(refs)

        if is_sandbox_error:
            err_cap = min(
                self.tool_output_max_chars,
                max(300, self.budget.max_context_chars // 3),
            )
            self.latest_sandbox_error = trim_tool_output(raw_output, max_chars=err_cap)

        self.entries.append(
            ContextEntry(
                step=step,
                tool_name=tool_name,
                args=dict(args),
                output=trimmed,
                refs=refs,
                is_sandbox_error=is_sandbox_error,
            )
        )

        if self.enable_compaction and self.current_chars() > self.budget.max_context_chars:
            self.compact()

        self.budget.set_context_chars(self.current_chars())
        return trimmed

    def _summarize_entry(self, entry: ContextEntry) -> str:
        args_str = _format_args(entry.args)
        preview = " ".join(entry.output.splitlines()[:2]).strip()
        if len(preview) > 120:
            preview = preview[:117] + "..."
        refs_part = f" | refs: {', '.join(entry.refs)}" if entry.refs else ""
        return f"- Step {entry.step} {entry.tool_name}({args_str}){refs_part}: {preview}"

    def compact(self) -> None:
        """Compact older exploration steps into rolling summary while keeping paths, lines, and latest error."""
        if not self.entries:
            return

        keep = min(self.keep_recent_steps, max(0, len(self.entries) - 1))
        if keep == 0:
            to_fold = list(self.entries)
            self.entries = []
        else:
            to_fold = self.entries[:-keep]
            self.entries = self.entries[-keep:]

        for entry in to_fold:
            self._add_refs(entry.refs)
            self.summary_lines.append(self._summarize_entry(entry))

        self.compaction_count += 1

        # If still over limit, fold remaining older recent entries down to at most 1 entry.
        while len(self.entries) > 1 and self.current_chars() > self.budget.max_context_chars:
            oldest = self.entries.pop(0)
            self._add_refs(oldest.refs)
            self.summary_lines.append(self._summarize_entry(oldest))

        # If a single large recent entry still exceeds limit, trim its body while retaining summary/error.
        if len(self.entries) == 1 and self.current_chars() > self.budget.max_context_chars:
            excess = self.current_chars() - self.budget.max_context_chars
            entry = self.entries[0]
            target_len = max(120, len(entry.output) - excess - 32)
            if target_len < len(entry.output):
                entry.output = trim_tool_output(entry.output, max_chars=target_len)

        # Drop oldest summary bullets if summary itself grew beyond limit (preserving refs & latest error).
        while len(self.summary_lines) > 1 and self.current_chars() > self.budget.max_context_chars:
            self.summary_lines.pop(0)

        self.budget.set_context_chars(self.current_chars())

    def render_prompt(self, extra_instruction: str = "") -> str:
        """Render the current task, compacted summary, preserved references, and recent steps."""
        parts: list[str] = []
        if self.task_context:
            parts.append(self.task_context.strip())

        if self.summary_lines:
            parts.append("[Compacted Exploration Summary]\n" + "\n".join(self.summary_lines))

        if self.compaction_count > 0 and self.preserved_refs:
            parts.append("[Preserved File & Line References]\n" + ", ".join(self.preserved_refs))

        if self.latest_sandbox_error:
            parts.append("[Latest Sandbox Error]\n" + self.latest_sandbox_error)

        if self.entries:
            rendered_entries = []
            for entry in self.entries:
                args_str = _format_args(entry.args)
                rendered_entries.append(
                    f"Step {entry.step} | {entry.tool_name}({args_str})\n{entry.output}"
                )
            parts.append("[Recent Exploration Steps]\n" + "\n\n".join(rendered_entries))

        if extra_instruction:
            parts.append(extra_instruction.strip())

        return "\n\n".join(parts)

    def current_chars(self) -> int:
        """Return character count of the rendered prompt history."""
        return len(self.render_prompt())
