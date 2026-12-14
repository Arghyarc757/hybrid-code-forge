import json
import operator
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

load_dotenv()

IGNORED_DIRS = {
    "node_modules", ".git", "target", "dist", "build", ".venv", "__pycache__", ".idea"
}
MANIFEST_FILES = (
    "package.json", "pom.xml", "build.gradle", "requirements.txt", "pyproject.toml"
)


@lru_cache(maxsize=8)
def get_llm(provider: str, model_name: str):
    if provider == "NVIDIA NIM (Cloud)":
        base_url = os.getenv("BASE_URL", "https://integrate.api.nvidia.com/v1")
        api_key = os.getenv("API_KEY")
        print(f"[LLM] Using NVIDIA NIM | model={model_name} | key_set={bool(api_key)}", flush=True)
        return ChatOpenAI(
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            temperature=0.1,
            timeout=60,
            max_retries=2,
        )
    print(f"[LLM] Using Ollama | model={model_name}", flush=True)
    return ChatOllama(
        model=model_name,
        base_url="http://localhost:11434",
        num_ctx=16384,  # Safe once OLLAMA_KV_CACHE_TYPE=q8_0 is set
        keep_alive="15m",
        temperature=0.1,
    )


def get_structured_llm(provider: str, model_name: str, schema, method: str | None = None):
    """Apply structured output first, then attach local Ollama fallback for Cloud models."""
    primary = get_llm(provider, model_name)
    kwargs = {"method": method} if method else {}
    primary_structured = primary.with_structured_output(schema, **kwargs)

    if provider == "NVIDIA NIM (Cloud)":
        backup = get_llm("Ollama (Local)", "qwen2.5-coder:7b")
        return primary_structured.with_fallbacks([backup.with_structured_output(schema)])
    return primary_structured


def _strip_code_fences(text: str) -> str:
    """Remove accidental ```lang ... ``` wrappers from local model output."""
    lines = text.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].startswith("```"):
        return "\n".join(lines[1:-1])
    return text


def _index_repo(proj_path: Path, max_files: int = 100) -> str:
    """Return a compact file tree + manifest snippets for existing repositories."""
    if not proj_path.exists():
        return "Empty directory (greenfield project)."

    rel_files = []
    for p in sorted(proj_path.rglob("*")):
        if any(part in IGNORED_DIRS for part in p.parts):
            continue
        if p.is_file():
            rel_files.append(str(p.relative_to(proj_path)).replace("\\", "/"))
            if len(rel_files) >= max_files:
                break

    if not rel_files:
        return "Empty directory (greenfield project)."

    sections = ["Existing File Tree:\n" + "\n".join(f"- {f}" for f in rel_files)]
    for name in MANIFEST_FILES:
        mf = proj_path / name
        if mf.exists():
            snippet = mf.read_text(encoding="utf-8", errors="replace")[:2000]
            sections.append(f"=== {name} ===\n{snippet}")

    return "\n\n".join(sections)


class FileTask(BaseModel):
    path: str = Field(description="Relative file path, e.g. src/utils/passwordUtils.js")
    instructions: str = Field(
        description="Exact logic, props, and exports to implement in this file."
    )
    dependencies: List[str] = Field(
        default_factory=list,
        description="Relative paths of earlier project files this file imports from.",
    )


class ArchitecturePlan(BaseModel):
    architecture_markdown: str = Field(
        description="High-level technical spec in Markdown for ARCHITECTURE.md"
    )
    tasks: List[FileTask] = Field(
        description="Ordered list of file tasks: config/utility files first, then UI components, then unit tests."
    )


class GeneratedFile(BaseModel):
    content: str = Field(description="Complete, valid file content with no markdown fences.")


class PatchBlock(BaseModel):
    search: str = Field(description="Exact existing lines from the file to replace (must match verbatim).")
    replace: str = Field(description="The corrected replacement lines.")


class FilePatch(BaseModel):
    patches: List[PatchBlock] = Field(description="One or more targeted search/replace edits.")


def _apply_patches(existing: str, patches: List[PatchBlock]) -> tuple[str, bool]:
    """Apply search/replace blocks sequentially. Returns (updated_text, all_applied)."""
    updated = existing
    for p in patches:
        if not p.search or p.search not in updated:
            return existing, False
        updated = updated.replace(p.search, p.replace, 1)
    return updated, True


class ReviewVerdict(BaseModel):
    approved: bool
    target_file: str = ""
    feedback: str = ""


class DevState(TypedDict):
    task: str
    architecture: str
    pending_tasks: List[dict]
    completed_files: List[str]
    target_fix_file: str
    last_patched_file: str
    feedback: str
    tests_passed: bool
    fix_attempts: int
    last_log: str
    debrief_notes: Annotated[List[str], operator.add]


def _save_checkpoint(proj_path: Path, state: dict, next_node: str):
    """Persist exact graph state to .agent_state.json and update PROGRESS.md."""
    checkpoint = {"next_node": next_node, "state": state}
    (proj_path / ".agent_state.json").write_text(
        json.dumps(checkpoint, indent=2), encoding="utf-8"
    )

    completed = set(state.get("completed_files", []))
    pending = [t["path"] for t in state.get("pending_tasks", [])]
    all_files = list(state.get("completed_files", [])) + [
        p for p in pending if p not in completed
    ]

    arch_lines = [l.strip() for l in state.get("architecture", "").splitlines() if l.strip()]
    title = arch_lines[0] if arch_lines and arch_lines[0].startswith("#") else "# Project Progress"
    summary = state.get("task", "").splitlines()[0] if state.get("task") else ""

    lines = [title, "", summary, "", "## Build Checklist"]
    for f in all_files:
        mark = "x" if f in completed else " "
        lines.append(f"- [{mark}] `{f}`")

    review_done = not pending and next_node in ("tester", "debrief", "done")
    tests_done = state.get("tests_passed", False)
    lines.append(f"- [{'x' if review_done else ' '}] Code Review")
    lines.append(f"- [{'x' if tests_done else ' '}] Tests Passed")
    lines.append(f"\n**Status:** Next node -> `{next_node}` (Fix attempts: {state.get('fix_attempts', 0)})")

    (proj_path / "PROGRESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_agent_graph(
    project_dir: str,
    architect_cfg: tuple[str, str],
    developer_cfg: tuple[str, str],
    reviewer_cfg: tuple[str, str],
    test_command: str = "npx vitest run",
    max_fix_attempts: int = 3,
    start_node: str = "architect",
):
    proj_path = Path(project_dir.strip().strip('"').strip("'"))

    def architect_node(state: DevState) -> dict:
        proj_path.mkdir(parents=True, exist_ok=True)
        print("[Architect] Indexing repository & sending prompt...", flush=True)
        t0 = time.perf_counter()

        repo_context = _index_repo(proj_path)
        planner = get_structured_llm(*architect_cfg, ArchitecturePlan, method="json_mode")
        plan: ArchitecturePlan = planner.invoke(
            f"Design a clean, modular implementation for:\n{state['task']}\n\n"
            f"Current Repository State:\n{repo_context}\n\n"
            "If this is an existing repository, DO NOT overwrite untouched files; "
            "only include new or modified files in `tasks`, and list existing files they import from in `dependencies`.\n"
            "Respond ONLY with a valid JSON object matching this exact schema:\n"
            "{\n"
            '  "architecture_markdown": "High-level markdown overview",\n'
            '  "tasks": [\n'
            '    {"path": "package.json", "instructions": "...", "dependencies": []},\n'
            '    {"path": "src/App.jsx", "instructions": "...", "dependencies": ["src/utils/helper.js"]}\n'
            "  ]\n"
            "}\n"
            "You MUST include at least 3-6 concrete FileTasks in `tasks` (config/build files first, then core logic/utilities, then UI/controllers, then unit tests)."
        )

        if not plan.tasks:
            raise ValueError("Architect returned 0 file tasks. Try running Plan again or use a non-reasoning model.")

        elapsed = time.perf_counter() - t0
        print(f"[Architect] Done in {elapsed:.1f}s ({len(plan.tasks)} files queued).", flush=True)
        (proj_path / "ARCHITECTURE.md").write_text(plan.architecture_markdown, encoding="utf-8")

        out = {
            "architecture": plan.architecture_markdown,
            "pending_tasks": [t.model_dump() for t in plan.tasks],
            "completed_files": [],
            "target_fix_file": "",
            "last_patched_file": "",
            "feedback": "",
            "tests_passed": False,
            "fix_attempts": 0,
            "last_log": f"Queued {len(plan.tasks)} files in {elapsed:.1f}s.",
            "debrief_notes": [],
        }
        _save_checkpoint(proj_path, {**state, **out}, "developer")
        return out

    def developer_node(state: DevState) -> dict:
        writer = get_structured_llm(*developer_cfg, GeneratedFile)

        # Case 1: Context-sliced file-by-file creation
        if state["pending_tasks"]:
            current = state["pending_tasks"][0]
            remaining = state["pending_tasks"][1:]
            rel_path = current["path"]
            print(f"[Developer] Generating {rel_path}...", flush=True)

            dep_context = []
            for dep in current.get("dependencies", []):
                dep_file = proj_path / dep
                if dep_file.exists():
                    dep_context.append(f"=== {dep} ===\n{dep_file.read_text(encoding='utf-8')}")
            deps_block = "\n\n".join(dep_context) if dep_context else "None"

            result: GeneratedFile = writer.invoke(
                f"Create file: `{rel_path}`\n\n"
                f"Instructions:\n{current['instructions']}\n\n"
                f"Dependency files you are importing from:\n{deps_block}\n\n"
                "Output complete, valid raw file content only (no ``` fences)."
            )
            out_path = proj_path / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_strip_code_fences(result.content), encoding="utf-8")

            out = {
                "pending_tasks": remaining,
                "completed_files": state["completed_files"] + [rel_path],
                "last_patched_file": "",
                "last_log": f"Created `{rel_path}` ({len(remaining)} remaining).",
            }
            _save_checkpoint(proj_path, {**state, **out}, "developer" if remaining else "reviewer")
            return out

        # Case 2: Targeted single-file bug fix (Search/Replace Diff with safe fallback)
        if not state["completed_files"]:
            raise ValueError("No files were queued or created to fix.")

        target = state["target_fix_file"] or state["completed_files"][0]
        print(f"[Developer] Patching {target}...", flush=True)
        target_path = proj_path / target
        existing = target_path.read_text(encoding="utf-8") if target_path.exists() else ""

        patched_ok = False
        new_content = existing

        if existing.strip():
            try:
                patcher = get_structured_llm(*developer_cfg, FilePatch)
                patch_res: FilePatch = patcher.invoke(
                    f"Fix `{target}` using minimal search/replace patches.\n\n"
                    f"Current file:\n{existing}\n\n"
                    f"Error/Feedback:\n{state['feedback']}\n\n"
                    "Copy the `search` block VERBATIM from the current file."
                )
                new_content, patched_ok = _apply_patches(existing, patch_res.patches)
            except Exception:
                patched_ok = False

        if not patched_ok:
            print(f"[Developer] Patch mismatch on {target}; falling back to full rewrite.", flush=True)
            result: GeneratedFile = writer.invoke(
                f"Fix `{target}`:\n{existing}\n\nError/Feedback:\n{state['feedback']}\n\n"
                "Return complete corrected raw file content (no ``` fences)."
            )
            new_content = _strip_code_fences(result.content)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(new_content, encoding="utf-8")

        out = {
            "fix_attempts": state["fix_attempts"] + 1,
            "feedback": "",
            "target_fix_file": "",
            "last_patched_file": target,
            "last_log": f"Patched `{target}` ({'diff' if patched_ok else 'full rewrite'}).",
        }
        _save_checkpoint(proj_path, {**state, **out}, "reviewer")
        return out

    def reviewer_node(state: DevState) -> dict:
        reviewer = get_structured_llm(*reviewer_cfg, ReviewVerdict, method="json_mode")

        # During a post-patch re-review, only send the file that was just modified
        files_to_review = (
            [state["last_patched_file"]]
            if (state.get("last_patched_file") and not state.get("feedback"))
            else state["completed_files"]
        )
        snapshots = [
            f"=== {rel} ===\n{(proj_path / rel).read_text(encoding='utf-8')}"
            for rel in files_to_review
            if (proj_path / rel).exists()
        ]
        files_list = ", ".join(state["completed_files"])

        # Triage mode: triggered when tester_node fails and passes terminal output
        if state.get("feedback"):
            print("[Reviewer] Triaging test failure to locate broken file...", flush=True)
            verdict: ReviewVerdict = reviewer.invoke(
                f"Tests failed with the following terminal output:\n{state['feedback']}\n\n"
                f"Project files ({files_list}):\n"
                + "\n\n".join(snapshots)
                + "\n\nIdentify the EXACT single file from the project files list that caused this error "
                "and write clear, concrete fix instructions for the Developer.\n"
                'Respond ONLY with valid JSON: {"approved": false, "target_file": "exact/relative/path", "feedback": "exact fix instructions"}'
            )
            target = (
                verdict.target_file
                if verdict.target_file in state["completed_files"]
                else (state["completed_files"][-1] if state["completed_files"] else "")
            )
            out = {
                "target_fix_file": target,
                "last_patched_file": "",
                "feedback": verdict.feedback or state["feedback"],
                "last_log": f"Triaged test failure -> targeting `{target}`.",
            }
            print(f"[Reviewer] Targeted `{target}` for fix.", flush=True)
            _save_checkpoint(proj_path, {**state, **out}, "developer")
            return out

        # Standard code review mode (full on first pass, scoped on post-patch passes)
        scope_label = state["last_patched_file"] if state.get("last_patched_file") else "all generated files"
        print(f"[Reviewer] Reviewing {scope_label}...", flush=True)
        verdict: ReviewVerdict = reviewer.invoke(
            f"Review against architecture:\n{state['architecture']}\n\n"
            + "\n\n".join(snapshots)
            + '\n\nRespond ONLY with valid JSON: {"approved": true/false, "target_file": "path/if/rejected", "feedback": "details"}'
        )
        if verdict.approved:
            out = {
                "feedback": "",
                "target_fix_file": "",
                "last_patched_file": "",
                "last_log": f"Code review approved ({scope_label}). Proceeding to tests.",
            }
        else:
            out = {
                "feedback": verdict.feedback,
                "target_fix_file": verdict.target_file or state.get("last_patched_file", ""),
                "last_patched_file": "",
                "last_log": f"Review requested changes in `{verdict.target_file}`.",
            }

        nxt = "developer" if (out["feedback"] and state["fix_attempts"] < max_fix_attempts) else "tester"
        _save_checkpoint(proj_path, {**state, **out}, nxt)
        return out

    def tester_node(state: DevState) -> dict:
        print(f"[Tester] Running `{test_command}`...", flush=True)
        if (proj_path / "package.json").exists() and not (proj_path / "node_modules").exists():
            install_proc = subprocess.run(
                "npm install",
                cwd=proj_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                shell=True,
            )
            if install_proc.returncode != 0:
                out_text = (install_proc.stdout or "") + (install_proc.stderr or "")
                out = {
                    "tests_passed": False,
                    "target_fix_file": "package.json",
                    "feedback": f"npm install failed:\n{out_text[-3000:]}",
                    "last_log": "npm install failed.",
                }
                nxt = "reviewer" if state["fix_attempts"] < max_fix_attempts else "debrief"
                _save_checkpoint(proj_path, {**state, **out}, nxt)
                return out

        proc = subprocess.run(
            test_command,
            cwd=proj_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            shell=True,
        )
        if proc.returncode == 0:
            out = {
                "tests_passed": True,
                "feedback": "",
                "last_log": f"Tests passed (`{test_command}`).",
            }
            _save_checkpoint(proj_path, {**state, **out}, "debrief")
            return out

        out_text = (proc.stdout or "") + (proc.stderr or "")
        out = {
            "tests_passed": False,
            "target_fix_file": "",
            "feedback": f"Command `{test_command}` failed:\n{out_text[-3000:]}",
            "last_log": f"Tests failed (exit code {proc.returncode}). Sending to Reviewer for triage.",
        }
        nxt = "reviewer" if state["fix_attempts"] < max_fix_attempts else "debrief"
        _save_checkpoint(proj_path, {**state, **out}, nxt)
        return out

    def debrief_node(state: DevState) -> dict:
        print("[Debrief] Writing PROJECT_HANDOFF.md...", flush=True)
        debrief_llm = get_llm(*reviewer_cfg)
        if reviewer_cfg[0] == "NVIDIA NIM (Cloud)":
            debrief_llm = debrief_llm.with_fallbacks([get_llm("Ollama (Local)", "qwen2.5-coder:7b")])

        res = debrief_llm.invoke(
            f"Write a concise PROJECT_HANDOFF.md summarizing the built files ({state['completed_files']}), "
            f"test status (passed={state['tests_passed']}), and how to run the project."
        )
        (proj_path / "PROJECT_HANDOFF.md").write_text(res.content, encoding="utf-8")
        out = {
            "debrief_notes": [res.content],
            "last_log": "PROJECT_HANDOFF.md generated. Pipeline complete.",
        }
        _save_checkpoint(proj_path, {**state, **out}, "done")
        return out

    workflow = StateGraph(DevState)
    workflow.add_node("architect", architect_node)
    workflow.add_node("developer", developer_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("tester", tester_node)
    workflow.add_node("debrief", debrief_node)

    workflow.set_entry_point(start_node)
    workflow.add_edge("architect", "developer")
    workflow.add_conditional_edges(
        "developer", lambda s: "developer" if s["pending_tasks"] else "reviewer"
    )
    workflow.add_conditional_edges(
        "reviewer",
        lambda s: "developer" if (s["feedback"] and s["fix_attempts"] < max_fix_attempts) else "tester",
    )
    workflow.add_conditional_edges(
        "tester",
        lambda s: "reviewer" if (not s["tests_passed"] and s["fix_attempts"] < max_fix_attempts) else "debrief",
    )
    workflow.add_edge("debrief", END)

    interrupt = ["architect"] if start_node == "architect" else []
    return workflow.compile(checkpointer=MemorySaver(), interrupt_after=interrupt)