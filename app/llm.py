"""Shared Google GenAI (Gemini) helper with timeout, retry, fallback, and budget tracking."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.budget import BudgetGuard

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash"
DEFAULT_TIMEOUT_SECONDS = 30
_PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_gemini_api_key(explicit_api_key: Optional[str] = None) -> str:
    """Load GEMINI_API_KEY from explicit argument, environment, or .env file."""
    if explicit_api_key:
        return explicit_api_key

    if _PROJECT_ENV_PATH.exists():
        load_dotenv(dotenv_path=_PROJECT_ENV_PATH, override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in environment or .env")
    return api_key


def _extract_error_code_and_status(exc: BaseException) -> tuple[Optional[int], str]:
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    return code, status


def is_rate_limit_429(exc: BaseException) -> bool:
    """Return True if exception represents a 429 RESOURCE_EXHAUSTED error."""
    code, status = _extract_error_code_and_status(exc)
    if code == 429 or "RESOURCE_EXHAUSTED" in status:
        return True
    msg = str(exc).upper()
    return "429" in msg and "RESOURCE_EXHAUSTED" in msg


def is_transient_503(exc: BaseException) -> bool:
    """Return True if exception represents a transient 503 UNAVAILABLE error."""
    code, status = _extract_error_code_and_status(exc)
    if code == 503 or "UNAVAILABLE" in status:
        return True
    msg = str(exc).upper()
    return "503" in msg and ("UNAVAILABLE" in msg or "OVERLOADED" in msg)


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    fenced = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return stripped


def _parse_structured_response(response: Any, schema: Type[TModel]) -> TModel:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    if isinstance(parsed, dict):
        return schema.model_validate(parsed)

    raw_text = getattr(response, "text", None) or ""
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise ValueError("Empty response text from Gemini when expecting structured output")

    try:
        return schema.model_validate_json(cleaned)
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]
            data = json.loads(candidate)
            return schema.model_validate(data)
        raise


def _record_usage_from_response(
    response: Any,
    model_used: str,
    budget: Optional[BudgetGuard],
    context_chars: Optional[int],
) -> None:
    if budget is None:
        return

    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return

    prompt_tokens = getattr(usage, "prompt_token_count", None) or 0
    tool_prompt_tokens = getattr(usage, "tool_use_prompt_token_count", None) or 0
    cand_tokens = getattr(usage, "candidates_token_count", None) or 0
    thought_tokens = getattr(usage, "thoughts_token_count", None) or 0

    budget.record_usage(
        input_tokens=int(prompt_tokens) + int(tool_prompt_tokens),
        output_tokens=int(cand_tokens) + int(thought_tokens),
        model=model_used,
        context_chars=context_chars,
    )


class GeminiLLM:
    """Wrapper over google-genai with timeout, 429 fast-fail fallback, 503 retry, and budget tracking."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: str = DEFAULT_PRIMARY_MODEL,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
        client: Optional[Any] = None,
    ) -> None:
        self.api_key = api_key
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._client = client
        self.last_model_used: Optional[str] = None

    def _get_client(self) -> Any:
        if self._client is None:
            key = load_gemini_api_key(self.api_key)
            self._client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )
        return self._client

    def _call_with_503_retries(
        self,
        model_name: str,
        prompt: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        client = self._get_client()
        attempt = 0
        while True:
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except Exception as exc:
                if is_transient_503(exc) and attempt < self.max_retries:
                    delay = self.retry_base_delay * (2**attempt)
                    attempt += 1
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise

    def _generate_raw(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Type[BaseModel]] = None,
        temperature: float = 0.1,
        budget: Optional[BudgetGuard] = None,
        context_chars: Optional[int] = None,
    ) -> tuple[Any, str]:
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)

        used_model = self.primary_model
        try:
            response = self._call_with_503_retries(self.primary_model, prompt, config)
        except Exception as exc:
            should_fallback = (
                bool(self.fallback_model)
                and self.fallback_model != self.primary_model
                and (is_rate_limit_429(exc) or is_transient_503(exc))
            )
            if not should_fallback:
                raise
            used_model = self.fallback_model
            response = self._call_with_503_retries(self.fallback_model, prompt, config)

        self.last_model_used = used_model
        _record_usage_from_response(response, used_model, budget, context_chars)
        return response, used_model

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[TModel],
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
        budget: Optional[BudgetGuard] = None,
        context_chars: Optional[int] = None,
    ) -> TModel:
        """Call Gemini and validate JSON output into the requested Pydantic model."""
        response, _ = self._generate_raw(
            prompt,
            system_instruction=system_instruction,
            response_schema=response_schema,
            temperature=temperature,
            budget=budget,
            context_chars=context_chars,
        )
        return _parse_structured_response(response, response_schema)

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        temperature: float = 0.1,
        budget: Optional[BudgetGuard] = None,
        context_chars: Optional[int] = None,
    ) -> str:
        """Call Gemini and return plain text output."""
        response, _ = self._generate_raw(
            prompt,
            system_instruction=system_instruction,
            response_schema=None,
            temperature=temperature,
            budget=budget,
            context_chars=context_chars,
        )
        return (getattr(response, "text", None) or "").strip()
