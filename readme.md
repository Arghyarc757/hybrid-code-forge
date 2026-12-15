# Hybrid Code Forge

A stateful multi-agent coding orchestration engine built with **LangGraph**, **FastAPI**, and **React (Vite)**.

Hybrid Code Forge routes planning, code generation, and code review across heterogeneous **NVIDIA NIM** cloud models (with an opt-in, reachability-checked local **Ollama** fallback), pauses for human-in-the-loop plan editing and re-evaluation, patches existing codebases via diff blocks, and verifies builds through an automated test-and-triage loop.

> **Scope & Design Philosophy:** This project is an engineering harness built to explore deterministic multi-agent orchestration, hard-constraint human-in-the-loop state mutation, and safe codebase guardrails—not a replacement for full IDE agents like Cursor or Claude Code. It is best suited for greenfield modules and scoped 2–6 file edits on existing repositories.

---

## Architecture & Pipeline Flow

1. **Architect (Two-Pass Planning):** Indexes the repository tree and manifest files (`package.json`, `pom.xml`, `requirements.txt`, etc.), selects and reads up to 5 relevant existing source files, and outputs a structured `ArchitecturePlan` containing `ARCHITECTURE.md`, explicit **Assumptions**, **Risks**, and ordered `FileTask` cards.
2. **Plan Review Gate (`interrupt_before`):** Pauses execution in the UI so you can inspect assumptions/risks, edit file paths, dependencies, or instructions inline, and either:
   * **Re-evaluate Plan:** Routes back to the Architect with your edits locked as non-negotiable hard constraints to resync dependencies and `ARCHITECTURE.md`.
   * **Approve & Build As-Is:** Proceeds directly to code generation with your exact task list.
3. **Developer (Context-Sliced Generation & Diff Patching):** Executes queued tasks sequentially, injecting only declared dependency files. Existing files are updated using targeted search/replace `FilePatch` blocks (exact match first, then whitespace-tolerant line matching) with an automatic full-rewrite fallback, `[AI-Edit]` inline rationale comments, and `CHANGELOG.md` audit entries.
4. **Reviewer (Verification & Triage):** Reviews generated or patched files against `ARCHITECTURE.md`. When tests fail, triages terminal output across both modified and pre-existing repository files to target the exact broken file.
5. **Tester (Pre-Flight Guarded Execution):** Verifies the test runner binary (`mvn`, `pytest`, `npx`, etc.) exists on `PATH` before executing. Environment or missing-CLI failures halt cleanly and jump to Debrief without burning LLM retries or mutating project files.
6. **Debrief & Checkpointing:** Writes `PROJECT_HANDOFF.md` and persists exact graph state to `.agent_state.json` and `PROGRESS.md` after every node for crash recovery via `/api/resume`.

---

## Default Model Routing

Configured in `api.py` (`DEFAULT_CONFIG`) and synced automatically to the React frontend via `GET /api/defaults`:

| Role | Provider | Default Model | Purpose |
| :--- | :--- | :--- | :--- |
| **Architect** | NVIDIA NIM (Cloud) | `moonshotai/kimi-k3.1-pro` | Repo comprehension, dependency DAG planning, hard-constraint revision |
| **Developer** | NVIDIA NIM (Cloud) | `nvidia/nemotron-3.5-lightning-30b-a3b` | Fast file generation and targeted search/replace diff patching |
| **Reviewer** | NVIDIA NIM (Cloud) | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Code review, test-failure root-cause triage, handoff summary |
| **Local Fallback** *(opt-in)* | Ollama (Local) | `qwen2.5-coder:7b` | Attached only when `ENABLE_LOCAL_FALLBACK=true` and Ollama responds on `/api/tags` |

---

## Repository Structure

```text
hybrid-code-forge/
├── api.py                  # FastAPI server, SSE streaming, /api/defaults, /plan, /revise, /build, /resume
├── graph.py                # LangGraph StateGraph wiring and plan_review interrupt gate
├── core/
│   ├── schemas.py          # Pydantic schemas (ArchitecturePlan, FileSelection, FilePatch, ReviewVerdict, DevState)
│   ├── llm.py              # Provider factory, role timeouts, reachability-checked Ollama fallback
│   ├── workspace.py        # safe_path, index_repo, read_selected_files, apply_patches, pre-flight CLI check, checkpoints
│   └── nodes.py            # Architect, Developer, Reviewer, Tester, and Debrief node implementations
├── frontend/
│   └── src/App.jsx         # React (Vite) UI: pipeline tracker, test presets, plan editor, SSE log console
├── tests/
│   └── test_workspace.py   # Deterministic unit tests for guardrails and patching (zero LLM calls)
├── requirements.txt
└── .env.example
```

---

## Safety & Audit Guardrails

* **Path Traversal Blocking (`safe_path`):** Rejects any relative path resolving outside the target project root.
* **Whitespace-Tolerant Diff Patching (`apply_patches`):** Attempts verbatim search/replace first, falls back to line-stripped matching only when there is a single unambiguous match, and aborts cleanly to prevent silent corruption.
* **Environment Failure Isolation (`check_command_available`):** Separates missing CLI tools / broken `PATH` errors from code bugs so the self-healing loop never mutates build manifests unnecessarily.
* **Audit Trail by Default:** Enforces `[AI-Edit]` inline comments above modified blocks and appends timestamped entries to `CHANGELOG.md`.

---

## Setup & Running Locally

### Prerequisites
* Python 3.11+
* Node.js 18+
* NVIDIA NIM API key (and optional local Ollama instance if enabling fallback)

### 1. Backend Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
API_KEY=nvapi-your-key-here
BASE_URL=https://integrate.api.nvidia.com/v1

# Optional local fallback (off by default so cloud errors are never masked)
ENABLE_LOCAL_FALLBACK=false
OLLAMA_BASE_URL=http://localhost:11434
LOCAL_FALLBACK_MODEL=qwen2.5-coder:7b
```

Start the FastAPI backend:

```bash
uvicorn api:app --reload --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Sidebar defaults automatically sync from `http://localhost:8000/api/defaults`.

### 3. Run Engine Unit Tests

```bash
python -m pytest -v
```

---

## Known Limitations & Planned Next Steps

* **Bounded Repo Reading:** Architect Pass 1 reads up to 5 existing files per plan rather than performing full AST/LSP symbol indexing.
* **Stream Cancellation:** Clicking **Stop Stream** disconnects the browser SSE stream cleanly; true backend subprocess termination (`Popen.terminate()` via `/api/cancel/{thread_id}`) is planned next.
* **UI Modularity:** Splitting `frontend/src/App.jsx` into dedicated components and adding an in-browser `git diff` / `CHANGELOG.md` viewer tab.

---

## License

MIT License — see `LICENSE` for details.