"""FastAPI backend exposing async agent runs, live step polling, approval gate, and traces."""

import threading
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.agent import confirm_and_apply, run_agent
from app.models import AgentRunResult, ToolTraceStep
from app.tracer import DEFAULT_TRACE_PATH, load_run_traces

app = FastAPI(title="Codebase Assistant API", version="0.1.0")

_RUN_LOCK = threading.Lock()
_RUNS: dict[str, dict[str, Any]] = {}


class StartRunRequest(BaseModel):
    """Request payload to start a background QA or Fix agent run."""

    repo_root: str
    task: str
    mode: Literal["qa", "fix"] = "qa"
    test_cmd: str = "pytest -q"
    harness_mode: Literal["enhanced", "baseline"] = "enhanced"


class StartRunResponse(BaseModel):
    """Response returned immediately when a background agent run starts."""

    run_id: str
    status: str


class RunStatusResponse(BaseModel):
    """Live polling status, streamed steps, final result, and any error."""

    run_id: str
    status: Literal["running", "awaiting_approval", "completed", "failed", "rejected"]
    steps: list[ToolTraceStep] = Field(default_factory=list)
    result: Optional[AgentRunResult] = None
    error: Optional[str] = None


class ApproveRunRequest(BaseModel):
    """Decision payload for the human-in-the-loop fix approval gate."""

    approved: bool


def _execute_background_run(run_id: str, req: StartRunRequest, resolved_repo: str) -> None:
    def on_step(step: ToolTraceStep) -> None:
        with _RUN_LOCK:
            job = _RUNS.get(run_id)
            if job is not None:
                job["steps"].append(step)

    try:
        result = run_agent(
            repo_root=resolved_repo,
            task=req.task,
            mode=req.mode,
            test_cmd=req.test_cmd,
            harness_mode=req.harness_mode,
            on_step=on_step,
        )
        with _RUN_LOCK:
            job = _RUNS[run_id]
            job["result"] = result
            if not job["steps"] and result.trace:
                job["steps"] = list(result.trace)
            if result.approval_required and result.proposed_edits and not result.applied:
                job["status"] = "awaiting_approval"
            else:
                job["status"] = "completed"
    except Exception as exc:
        with _RUN_LOCK:
            job = _RUNS[run_id]
            job["status"] = "failed"
            job["error"] = str(exc)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.post("/runs/start", response_model=StartRunResponse)
def start_run(req: StartRunRequest) -> StartRunResponse:
    """Validate repo_root, launch run_agent in a background thread, and return run_id."""
    if not req.task.strip():
        raise HTTPException(status_code=400, detail="task must not be empty")

    repo_path = Path(req.repo_root).expanduser()
    if not repo_path.exists() or not repo_path.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Repository root does not exist or is not a directory: {req.repo_root}",
        )

    resolved_repo = str(repo_path.resolve())
    run_id = uuid.uuid4().hex
    with _RUN_LOCK:
        _RUNS[run_id] = {
            "run_id": run_id,
            "status": "running",
            "steps": [],
            "result": None,
            "error": None,
        }

    worker = threading.Thread(
        target=_execute_background_run,
        args=(run_id, req, resolved_repo),
        daemon=True,
    )
    worker.start()

    return StartRunResponse(run_id=run_id, status="running")


@app.get("/runs/{run_id}", response_model=RunStatusResponse)
def get_run(run_id: str) -> RunStatusResponse:
    """Return current status, live tool steps, final AgentRunResult, and error."""
    with _RUN_LOCK:
        job = _RUNS.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return RunStatusResponse(
            run_id=job["run_id"],
            status=job["status"],
            steps=list(job["steps"]),
            result=job["result"],
            error=job["error"],
        )


@app.post("/runs/{run_id}/approve", response_model=AgentRunResult)
def approve_run(run_id: str, req: ApproveRunRequest) -> AgentRunResult:
    """Confirm or reject proposed edits for a completed/paused fix run."""
    with _RUN_LOCK:
        job = _RUNS.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        current_status = job["status"]
        current_result: Optional[AgentRunResult] = job["result"]

    if current_status == "running" or current_result is None:
        raise HTTPException(status_code=409, detail="Run has not finished yet")

    try:
        updated = confirm_and_apply(current_result, approved=req.approved)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to apply edits: {exc}") from exc

    with _RUN_LOCK:
        job = _RUNS[run_id]
        job["result"] = updated
        if req.approved is True:
            job["status"] = "completed"
        else:
            job["status"] = "rejected"

    return updated


@app.get("/traces")
def get_traces(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    """Return recent persisted runs from .sandbox_tmp/traces.jsonl."""
    records = load_run_traces(DEFAULT_TRACE_PATH)
    recent = list(reversed(records[-limit:]))
    return {"traces": recent}
