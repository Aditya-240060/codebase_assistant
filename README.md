# Codebase Assistant

A bounded, safety-first LangGraph + Gemini coding agent for **grounded codebase Q&A** and **Docker-sandboxed bug fixing** with context compaction, token/cost budget guards, a FastAPI async runner, an interactive Streamlit approval UI, and an automated 20-issue open-source Docker benchmark.

![Codebase Assistant UI](docs/ui_demo.png)

---

## Key Capabilities

- **Grounded Read-Only Exploration**: Explores repositories with strict path traversal guards and secret filtering (`resolve_repo_path`, `list_files`, `search_code`, `read_file`) and returns line-numbered snippets (`L42: ...`) so answers cite exact `path:Lstart-Lend` ranges.
- **Isolated Offline Docker Sandbox**: Copies target repositories into temporary directories, applies proposed patches only to the copy, and executes tests inside a `python:3.12-slim` container (`codebase-sandbox:latest`) with `--rm`, `--network=none`, `--memory=256m`, `--cpus=1`, `PYTHONPATH=/workspace/src:/workspace`, and output/timeout enforcement.
- **Reflective LangGraph Fix Loop & Compaction**: Uses a `StateGraph` compiled with `MemorySaver` (`enhanced` harness mode) to iterate on failing sandbox test output (up to `max_fix_attempts=3`) and compact older exploration steps into a rolling summary while preserving exact file paths, line references, and the latest sandbox error.
- **Hard Human-in-the-Loop Approval Gate**: Fix runs pause cleanly via `interrupt_before=["apply_edits"]` (`approval_required=True`, `applied=False`), never mutating the repository until explicit approval (`approved=True`) via the UI, API, or `confirm_and_apply(...)`.
- **Budget & Quota Guards**: Enforces `BudgetGuard(max_steps=15, max_seconds=120.0, max_cost_usd=0.05, max_context_chars=24000)`, trims tool outputs, uses `gemini-3.5-flash-lite` with fast-fail fallback to `gemini-3.5-flash` on `429 RESOURCE_EXHAUSTED`, and retries transient `503` responses.

---

## Architecture & Safety Model

```mermaid
flowchart TD
    Start([Start Run: qa or fix]) --> Plan[plan_or_act: Check BudgetGuard and Call Gemini]
    Plan -->|tool_call| Tool[execute_tool: list_files / search_code / read_file]
    Tool --> Ctx[ContextManager: Trim Output & Compact History]
    Ctx --> Plan
    Plan -->|final_answer / budget exceeded| Finalize([Finalize Result: Read-Only])
    Plan -->|propose_edits| Sandbox[run_sandbox: Copy Repo + Docker --network=none]
    Sandbox -->|passed| Gate[approval_gate: approval_required=True, applied=False]
    Sandbox -->|failed & enhanced retries left| Reflect[reflect: Feed Sandbox Error Back]
    Reflect --> Plan
    Sandbox -->|failed & retries exhausted or baseline| Gate
    Gate -->|interrupt_before apply_edits| Pause([Pause for Human Review])
    Pause -->|approved=True| Apply[apply_approved_edits: Atomic Write]
    Pause -->|approved=False| Reject([Leave Repository Untouched])
```

### Layered Safety Controls

1. **Read-Only Path & Secret Guard (`app/repo_tools.py`)**:
   - `resolve_repo_path` rejects `../` traversal, outside absolute paths, symlink escapes, null bytes, and sensitive targets including `.env`, `.env.*`, `.envrc`, `.git/`, `.ssh/`, `.aws/`, and private keys (`id_rsa`, `id_ed25519`, `*.key`, `*.pem`, `*.p12`, `*.pfx`, `*.ppk`, `*.jks`, `*.keystore`, `*.kdbx`).
   - `list_files` and `search_code` skip `.git`, `.venv`, `__pycache__`, `node_modules`, `.sandbox_tmp`, binary blobs, and sensitive files.
   - `read_file` formats lines as `L{line_no}: ...` (capped by `end_line=120` and `max_chars=6000`).
2. **Ephemeral Offline Container Sandbox (`Dockerfile.sandbox`, `app/sandbox.py`)**:
   - `apply_edits_to_copy` clones the repo into a temporary directory (excluding `.venv`, `__pycache__`, `node_modules`, `.env*`, and key files) and validates snippet uniqueness before patching the copy.
   - `run_tests_in_sandbox` mounts the temp copy at `/workspace` inside `codebase-sandbox:latest` with `--rm --network=none --memory=256m --cpus=1`, trims `stdout`/`stderr` to 4,000 chars, terminates timed-out containers, and removes the temp copy in `finally`.
3. **Budget & Context Compaction (`app/budget.py`, `app/context_manager.py`, `app/llm.py`)**:
   - Tracks `gemini-3.5-flash-lite` (`$0.30` / 1M input, `$2.50` / 1M output) and `gemini-3.5-flash` (`$1.50` / 1M input, `$9.00` / 1M output) usage via `response.usage_metadata` (including thinking tokens).
   - `ContextManager` trims individual tool outputs (`max_chars=3000`) and compacts older exploration steps once rendered prompt length exceeds `BudgetGuard.max_context_chars`, retaining file/line citations and the latest sandbox traceback.
4. **Explicit Approval Gate (`app/agent.py`, `app/main.py`, `ui/app.py`)**:
   - `apply_approved_edits(repo_root, edits, approved)` raises `PermissionError` unless `approved is True` and writes edits atomically only after every file validates.
   - `run_agent(..., mode="fix")` pauses before `apply_edits`; CLI mode never auto-applies without interactive confirmation; FastAPI requires `POST /runs/{run_id}/approve` with `{"approved": true}`.

---

## Project Structure

```text
codebase_assistant/
├── Dockerfile.sandbox          # Minimal python:3.12-slim image with git and pytest
├── requirements.txt            # Pinned runtime dependencies
├── evaluate.py                 # Benchmark evaluation & harness comparison CLI
├── app/
│   ├── models.py               # Pydantic schemas (tools, sandbox, budget, agent, traces)
│   ├── repo_tools.py           # Guarded list_files, search_code, read_file
│   ├── sandbox.py              # Docker sandbox runner, temp copy patching, approval gate
│   ├── budget.py               # BudgetGuard (steps, seconds, cost, context) & trim_tool_output
│   ├── llm.py                  # GeminiLLM (30s timeout, 429 fast-fail fallback, 503 retry)
│   ├── context_manager.py      # Rolling compaction preserving paths, lines, sandbox errors
│   ├── tracer.py               # JSONL persistence to .sandbox_tmp/traces.jsonl
│   ├── agent.py                # LangGraph StateGraph + MemorySaver coding agent & CLI
│   └── main.py                 # FastAPI backend (/health, /runs/*, /traces)
├── ui/
│   └── app.py                  # Interactive Streamlit frontend & approval controls
├── scripts/
│   └── prepare_benchmark.py    # Automated git history mining & Docker verification
├── data/
│   └── benchmark_issues.json   # 20 Docker-verified open-source Python issues
├── docs/
│   └── ui_demo.png             # Streamlit Q&A UI screenshot
├── tests/
│   ├── test_part1.py           # Repo tools, Docker sandbox, and BudgetGuard tests
│   ├── test_part2.py           # GeminiLLM, compaction, tracer, and LangGraph agent tests
│   ├── test_part3.py           # FastAPI TestClient & UI compilation tests
│   └── test_part4.py           # Benchmark runner, --resume, and --compare-harness tests
└── eval_results.json           # Saved evaluation run output
```

---

## Setup & Run Commands

### 1. Environment & Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` in the repository root with your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

### 2. Build the Offline Docker Sandbox Image

```bash
docker build -t codebase-sandbox:latest -f Dockerfile.sandbox .
```

### 3. Run the Test Suite (`unittest`)

```bash
python -m unittest discover -s tests -v
```

*(Note: 38 offline unit tests run anywhere; 1 real Docker sandbox integration test in `tests/test_part1.py` runs when the Docker daemon is accessible and skips otherwise.)*

### 4. Start the FastAPI Backend & Streamlit UI

Terminal 1 (FastAPI at `http://127.0.0.1:8000`):

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Streamlit UI at `http://localhost:8501`):

```bash
streamlit run ui/app.py
```

### 5. Run the Agent via CLI

```bash
# Grounded Q&A mode
python -m app.agent --repo . --mode qa --task "How does resolve_repo_path block sensitive files?"

# Sandboxed Fix mode (prompts interactively before applying edits)
python -m app.agent --repo /path/to/repo --mode fix --task "Fix failing unit test" --test-cmd "pytest -q"
```

### 6. Prepare & Run the Open-Source Benchmark

```bash
# Mine and Docker-verify open-source Python bug-fix commits into data/benchmark_issues.json
python scripts/prepare_benchmark.py --target-count 20

# Run enhanced harness evaluation (saves incrementally after each issue)
python evaluate.py --harness enhanced --output eval_results.json --delay 2

# Resume an interrupted evaluation run or cap to N issues
python evaluate.py --harness enhanced --limit 20 --resume --output eval_results.json

# Run baseline harness and compare side-by-side
python evaluate.py --harness baseline --output eval_baseline.json
python evaluate.py --compare-harness eval_baseline.json eval_results.json
```

---

## Open-Source Benchmark Dataset & Evaluation Results

### Dataset (`data/benchmark_issues.json`)

`scripts/prepare_benchmark.py` verified **20 real pure-Python issues** across 4 open-source repositories where checking out `buggy_commit` + overlaying the regression `test_file` fails (`exit_code == 1`) inside `--network=none` Docker and `fix_commit` passes (`exit_code == 0`):

| Repository | Verified Issues |
| --- | --- |
| `pallets/click` | 8 |
| `pypa/packaging` | 8 |
| `pytest-dev/pluggy` | 3 |
| `pallets/itsdangerous` | 1 |
| **Total** | **20** |

### Recorded Results (`eval_results.json`)

`eval_results.json` currently records the first **2 of 20** issues evaluated under the `enhanced` harness (`eval_baseline.json` has not been generated yet; remaining issues in `data/benchmark_issues.json` can be executed via `python evaluate.py --resume --output eval_results.json`):

| Metric (`enhanced`) | Observed Value (`eval_results.json`) |
| --- | --- |
| Issues Evaluated | 2 / 20 |
| Success Rate | 50.0% (1/2) |
| Sandbox-Verified Passes | 1/2 |
| Avg Steps | 14.00 |
| Avg Cost ($) | $0.0252 (Total: $0.0505) |
| Avg Time (s) | 70.88s |

#### Per-Issue Breakdown

| Issue ID | Repository | Outcome | Sandbox | Steps | Tokens (In / Out) | Cost ($) | Duration | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `itsdangerous__f966a62e4c` | `pallets/itsdangerous` | **PASS** | PASS | 13 | 59,594 / 3,821 | $0.0274 | 64.70s | Patched `src/itsdangerous/signer.py` and `src/itsdangerous/serializer.py` (`default_digest_method` & `fallback_signers`); `applied=false` |
| `click__c53d3732b9` | `pallets/click` | **FAIL** | FAIL | 15 | 62,002 / 1,776 | $0.0230 | 77.05s | Proposed patch in `src/click/core.py` (`get_error_hint`), hit `Step budget reached (15/15)` before completing passing sandbox verification |

### Failure & Step-Budget Notes

- **Step-Budget Ceiling (`max_steps=15`)**: Complex multi-case issues in larger modules (such as `src/click/core.py` and `tests/test_options.py`) require several `search_code` and `read_file` turns to inspect surrounding call sites plus sandbox reflection cycles. On `click__c53d3732b9`, the agent exhausted all 15 steps (`budget_exceeded=true`, `stop_reason="Step budget reached (15/15)"`) while refining its edit.
- **Cost & Token Guardrail**: Each full 13–15 step fix attempt consumed ~61k–64k total tokens (~`$0.023`–`$0.027`), comfortably below the per-run `$0.05` `BudgetGuard` cap while protecting against runaway LLM spending.
- **Incremental Resumability**: Because `evaluate.py` writes results atomically after each issue, running `python evaluate.py --harness enhanced --resume --output eval_results.json` picks up from issue 3/20 without repeating completed runs.
