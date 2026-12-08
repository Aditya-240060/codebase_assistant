"""JSONL execution trace logger for inspecting agent runs."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.models import AgentRunResult

DEFAULT_TRACE_PATH = Path(__file__).resolve().parent.parent / ".sandbox_tmp" / "traces.jsonl"


class TraceLogger:
    """Appends and reads AgentRunResult execution traces in JSON Lines format."""

    def __init__(self, trace_path: str | Path = DEFAULT_TRACE_PATH) -> None:
        self.trace_path = Path(trace_path)

    def save_run(self, result: AgentRunResult, run_id: Optional[str] = None) -> Path:
        """Append one AgentRunResult record as a JSON line and return the trace file path."""
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": run_id or uuid.uuid4().hex,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **result.model_dump(mode="json"),
        }
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return self.trace_path

    def load_runs(self) -> list[dict[str, Any]]:
        """Load all saved JSONL trace records from disk."""
        if not self.trace_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.trace_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records


def save_run_trace(
    result: AgentRunResult,
    trace_path: str | Path = DEFAULT_TRACE_PATH,
    run_id: Optional[str] = None,
) -> Path:
    """Convenience wrapper to append an AgentRunResult to traces.jsonl."""
    return TraceLogger(trace_path).save_run(result, run_id=run_id)


def load_run_traces(trace_path: str | Path = DEFAULT_TRACE_PATH) -> list[dict[str, Any]]:
    """Convenience wrapper to load trace records from traces.jsonl."""
    return TraceLogger(trace_path).load_runs()
