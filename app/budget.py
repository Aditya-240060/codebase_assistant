"""Budget, token cost, and context-size guards for agent execution."""

import time
from typing import Optional

from app.models import BudgetSnapshot

# Pricing per 1,000,000 tokens in USD.
MODEL_PRICING_PER_1M_USD: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00},
}

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def get_model_pricing(model: str) -> dict[str, float]:
    """Return input/output USD per-1M-token pricing for supported Gemini models."""
    normalized = model.strip().removeprefix("models/").lower()
    if normalized in MODEL_PRICING_PER_1M_USD:
        return MODEL_PRICING_PER_1M_USD[normalized]
    if "flash-lite" in normalized:
        return MODEL_PRICING_PER_1M_USD["gemini-3.5-flash-lite"]
    if "flash" in normalized:
        return MODEL_PRICING_PER_1M_USD["gemini-3.5-flash"]
    return MODEL_PRICING_PER_1M_USD["gemini-3.5-flash"]


def trim_tool_output(text: Optional[str], max_chars: int = 3000) -> str:
    """Trim tool or command output to at most max_chars while preserving head and tail."""
    if not text or max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text

    placeholder = "\n... [truncated] ...\n"
    if max_chars <= len(placeholder) + 4:
        return text[:max_chars]

    remaining = max_chars - len(placeholder)
    head_chars = remaining // 2
    tail_chars = remaining - head_chars
    trimmed = f"{text[:head_chars]}{placeholder}{text[-tail_chars:]}"
    return trimmed[:max_chars]


class BudgetGuard:
    """Enforces step, wall-clock, USD spend, and context-size guardrails."""

    def __init__(
        self,
        max_steps: int = 15,
        max_seconds: float = 120.0,
        max_cost_usd: float = 0.05,
        max_context_chars: int = 24000,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.max_cost_usd = max_cost_usd
        self.max_context_chars = max_context_chars
        self.model = model

        self.start_time = time.monotonic()
        self.steps_used = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.estimated_cost_usd = 0.0
        self.context_chars = 0

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        model: Optional[str] = None,
    ) -> float:
        """Estimate USD cost for the given input and output token counts."""
        rates = get_model_pricing(model or self.model)
        in_cost = (max(0, input_tokens) / 1_000_000.0) * rates["input"]
        out_cost = (max(0, output_tokens) / 1_000_000.0) * rates["output"]
        return in_cost + out_cost

    def record_usage(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        model: Optional[str] = None,
        context_chars: Optional[int] = None,
    ) -> BudgetSnapshot:
        """Record LLM token usage and optional current context length without adding a step."""
        safe_in = max(0, input_tokens)
        safe_out = max(0, output_tokens)
        self.input_tokens += safe_in
        self.output_tokens += safe_out
        self.estimated_cost_usd += self.estimate_cost(safe_in, safe_out, model=model)
        if context_chars is not None:
            self.context_chars = max(0, context_chars)
        return self.snapshot()

    def record_step(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        context_chars: Optional[int] = None,
        model: Optional[str] = None,
    ) -> BudgetSnapshot:
        """Advance the step counter by 1, record token usage, and return current snapshot."""
        self.steps_used += 1
        return self.record_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
            context_chars=context_chars,
        )

    def set_context_chars(self, context_chars: int) -> BudgetSnapshot:
        """Update tracked context character size and return current snapshot."""
        self.context_chars = max(0, context_chars)
        return self.snapshot()

    def can_continue(self) -> bool:
        """Return True if all budget and context limits remain within bounds."""
        return not self.snapshot().budget_exceeded

    def snapshot(self, now: Optional[float] = None) -> BudgetSnapshot:
        """Evaluate all budget limits and return a BudgetSnapshot."""
        current_time = time.monotonic() if now is None else now
        elapsed = max(0.0, current_time - self.start_time)

        reasons: list[str] = []
        if elapsed >= self.max_seconds:
            reasons.append(f"Time budget reached ({elapsed:.2f}s >= {self.max_seconds:.2f}s)")
        if self.steps_used >= self.max_steps:
            reasons.append(f"Step budget reached ({self.steps_used}/{self.max_steps})")
        if self.estimated_cost_usd >= self.max_cost_usd:
            reasons.append(
                f"Cost budget reached (${self.estimated_cost_usd:.6f} >= ${self.max_cost_usd:.6f})"
            )
        if self.context_chars > self.max_context_chars:
            reasons.append(
                f"Context char limit exceeded ({self.context_chars} > {self.max_context_chars})"
            )

        exceeded = bool(reasons)
        return BudgetSnapshot(
            elapsed_seconds=round(elapsed, 4),
            steps_used=self.steps_used,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            estimated_cost_usd=round(self.estimated_cost_usd, 8),
            context_chars=self.context_chars,
            budget_exceeded=exceeded,
            stop_reason="; ".join(reasons) if exceeded else None,
        )
