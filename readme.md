# Hybrid Code Forge

A stateful, hybrid-inference **LangGraph** coding orchestration engine with a **FastAPI** backend and **React (Vite)** control panel. Designed to make small local models (7B) viable for multi-file software generation by combining frontier cloud reasoning with dependency-scoped local execution, deterministic test verification, and disk-backed state checkpointing.

---

## Architecture

```mermaid
graph TD
    A[Architect Node<br/>Cloud Reasoning LLM] -->|Human Approval Pause| B[Developer Node<br/>Local 7B LLM]
    B -->|More Files in Queue| B
    B -->|Queue Empty / Patch Applied| C[Reviewer Node<br/>Cloud Instruct LLM]
    C -->|Changes Requested| B
    C -->|Approved| D[Tester Node<br/>Deterministic Subprocess]
    D -->|Tests Failed + Stack Trace| C
    D -->|Tests Passed / Max Retries| E[Debrief Node<br/>PROJECT_HANDOFF.md]
```

### Role & Inference Split
- **Architect (Cloud — NVIDIA NIM):** Indexes the target directory, designs the technical spec (`ARCHITECTURE.md`), and breaks the build into an ordered list of `FileTask` items with explicit local dependencies.
- **Developer (Local — Ollama):** Generates code one file at a time using `qwen2.5-coder:7b` on local VRAM. Injects only declared dependency files to prevent context-window overflow, and uses Search/Replace diff patching (with full-rewrite fallback) during bug-fix loops.
- **Reviewer (Cloud — NVIDIA NIM):** Performs structured JSON code reviews, scopes re-reviews to recently patched files, and triages failing terminal stack traces to pinpoint the exact broken file.
- **Tester (Deterministic — Pure Python):** Executes your configured shell command (`npx vitest run`, `mvn test`, `pytest`, etc.) locally with zero LLM hallucination and feeds real `stdout`/`stderr` back into the triage loop.

---

## Key Features

- **Hybrid Cloud + Local Routing with Fallbacks:** Cached LLM clients (`@lru_cache`) with automatic fallback to local Ollama if a cloud endpoint hits rate limits or `503` queue timeouts.
- **Context Slicing:** Isolates each file generation task to its specific instructions and imported dependency files, keeping 7B local models fast and accurate.
- **Human-in-the-Loop Approval:** Pauses the LangGraph state machine after the Architect finishes (`interrupt_after=["architect"]`) so you can inspect the plan before any code is written.
- **Disk Checkpointing & Live Checklists:** Persists full graph state to `.agent_state.json` and updates a human-readable `PROGRESS.md` checklist after every node, allowing seamless resumption via `/api/resume` even after server restarts.
- **Real-Time SSE Streaming:** Streams both node-level updates and throttled token-generation heartbeats (`stream_mode=["updates", "messages"]`) directly to the React UI.
- **Language-Agnostic Testing:** Works out of the box with JavaScript/React (`npx vitest run`), Java/Spring Boot (`mvn test` / `gradle test`), Python (`pytest`), or custom build commands.

---

## Tech Stack

- **Orchestration:** LangGraph, LangChain (`langchain-openai`, `langchain-ollama`), Pydantic
- **Backend:** Python 3.11+, FastAPI, Uvicorn, Server-Sent Events (SSE)
- **Frontend:** React, Vite
- **Inference:** NVIDIA NIM API (Cloud) + Ollama (Local GPU)

---

## Getting Started

### 1. Prerequisites
- **Python 3.11+**
- **Node.js 18+** (for the React UI and any JS/TS target projects)
- **Ollama** installed and running locally with a coding model pulled:
  ```bash
  ollama pull qwen2.5-coder:7b
  ```
- An **NVIDIA NIM API Key** (for cloud Architect/Reviewer roles)

> **Optional (8GB VRAM GPU Optimization):** Enable Flash Attention and 8-bit KV caching in Ollama so `qwen2.5-coder:7b` stays comfortably in VRAM with a 16K context window:
> ```powershell
> setx OLLAMA_FLASH_ATTENTION 1
> setx OLLAMA_KV_CACHE_TYPE q8_0
> ```
> Restart Ollama after setting these variables.

### 2. Backend Setup
```bash
# Clone the repository
git clone [https://github.com/Arghyarc757/hybrid-code-forge.git](https://github.com/Arghyarc757/hybrid-code-forge.git)
cd hybrid-code-forge

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```env
BASE_URL=[https://integrate.api.nvidia.com/v1](https://integrate.api.nvidia.com/v1)
API_KEY=nvapi-your-nvidia-nim-key-here
```

Start the FastAPI server:
```bash
uvicorn api:app --reload --port 8000
```

### 3. Frontend Setup
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.

---

## Usage

1. **Configure Workspace:** Set your **Target Project Folder**, **Test Command** (e.g., `npx vitest run`, `mvn test`, `pytest`), and **Max Fix Retries** in the sidebar.
2. **Select Models:** Pair a cloud reasoning model for **Architect**, a fast cloud instruct model for **Reviewer**, and a local Ollama model for **Developer**.
3. **Plan:** Enter your project prompt and click **1. Run Architect (Plan)**. Review the generated architecture and queued file list.
4. **Build:** Click **2. Approve & Build Project** to stream live generation, code review, and test execution.
5. **Resume Anytime:** If a run is interrupted or stopped, keep the same Target Project Folder and click **Resume Checkpoint** to pick up from the exact unfinished node saved in `.agent_state.json`.

---

## Generated Project Artifacts

Inside every target project directory, the engine automatically maintains:
- `ARCHITECTURE.md` — Technical overview generated by the Architect.
- `PROGRESS.md` — Live Markdown checklist tracking completed files, review status, and test results.
- `.agent_state.json` — Serialized LangGraph state for deterministic resumption.
- `PROJECT_HANDOFF.md` — Final build summary and run instructions generated by the Debrief node.

---

## Current Limitations & Roadmap

- [ ] **In-Place File Editing for Existing Repos:** Currently, initial `FileTask` execution writes full files; adding diff-based editing for pre-existing files is planned.
- [ ] **Whitespace-Tolerant Diff Patching:** Upgrading `_apply_patches` from strict substring matching to whitespace-normalized / line-range matching to reduce full-rewrite fallbacks on 7B models.
- [ ] **Run Cancellation:** Adding an abort controller / cancel endpoint to halt active builds from the UI.
- [ ] **Path Traversal Guardrails:** Enforcing `.resolve()` boundary checks so generated paths cannot escape `project_dir`.

---

## License

This project is licensed under the [MIT License](LICENSE).