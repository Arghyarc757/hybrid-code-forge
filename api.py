import json
import traceback
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.schemas import FileTask
from core.workspace import save_checkpoint
from graph import build_agent_graph

app = FastAPI(title="Hybrid Code Forge API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_CONFIG = {
    "test_command": "npx vitest run",
    "max_retries": 3,
    "arch_provider": "NVIDIA NIM (Cloud)",
    "arch_model": "moonshotai/kimi-k3.1-pro",
    "dev_provider": "NVIDIA NIM (Cloud)",
    "dev_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "rev_provider": "NVIDIA NIM (Cloud)",
    "rev_model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
}

# thread_id -> {"graph": compiled_graph, "proj_path": Path}
SESSIONS: dict = {}


class PlanRequest(BaseModel):
    task: str
    project_dir: str
    test_command: str = DEFAULT_CONFIG["test_command"]
    max_retries: int = DEFAULT_CONFIG["max_retries"]
    arch_provider: str = DEFAULT_CONFIG["arch_provider"]
    arch_model: str = DEFAULT_CONFIG["arch_model"]
    dev_provider: str = DEFAULT_CONFIG["dev_provider"]
    dev_model: str = DEFAULT_CONFIG["dev_model"]
    rev_provider: str = DEFAULT_CONFIG["rev_provider"]
    rev_model: str = DEFAULT_CONFIG["rev_model"]


class PlanReviseRequest(BaseModel):
    feedback: str = ""
    tasks: Optional[List[FileTask]] = None
    architecture: Optional[str] = None


class BuildOverrideRequest(BaseModel):
    tasks: Optional[List[FileTask]] = None
    architecture: Optional[str] = None


def _extract_plan_response(thread_id: str, graph, config) -> dict:
    snapshot = graph.get_state(config).values
    tasks = snapshot.get("pending_tasks", [])
    return {
        "thread_id": thread_id,
        "architecture": snapshot.get("architecture", ""),
        "assumptions": snapshot.get("assumptions", []),
        "risks": snapshot.get("risks", []),
        "tasks": tasks,
        "pending_files": [t["path"] for t in tasks],
    }


def _stream_graph_events(graph, initial_input, config, intro_msg: str = ""):
    def event_stream():
        try:
            if intro_msg:
                yield f"data: {json.dumps({'node': 'system', 'last_log': intro_msg})}\n\n"

            token_count = 0
            active_node = ""

            for mode, chunk in graph.stream(
                initial_input, config, stream_mode=["updates", "messages"]
            ):
                if mode == "messages":
                    msg_chunk, metadata = chunk
                    node_name = metadata.get("langgraph_node", "agent")
                    text = getattr(msg_chunk, "content", "") or ""
                    if text:
                        if node_name != active_node:
                            active_node = node_name
                            token_count = 0
                        token_count += 1
                        if token_count % 25 == 0:
                            yield f"data: {json.dumps({'node': 'stream', 'active_node': active_node, 'chunks': token_count})}\n\n"

                elif mode == "updates":
                    for node_name, output in chunk.items():
                        if not isinstance(output, dict):
                            continue
                        payload = {
                            "node": node_name,
                            "completed_files": output.get("completed_files"),
                            "target_fix_file": output.get("target_fix_file"),
                            "feedback": output.get("feedback"),
                            "env_error": output.get("env_error"),
                            "tests_passed": output.get("tests_passed"),
                            "last_log": output.get("last_log"),
                            "debrief": output.get("debrief_notes"),
                        }
                        yield f"data: {json.dumps(payload)}\n\n"

            yield f"data: {json.dumps({'node': 'done'})}\n\n"
        except Exception as e:
            traceback.print_exc()
            yield f"data: {json.dumps({'node': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/defaults")
def get_defaults():
    """Single source of truth for frontend model/provider defaults."""
    return DEFAULT_CONFIG


@app.post("/api/plan")
def create_plan(req: PlanRequest):
    print(f"\n[API] /api/plan received | Architect={req.arch_provider} ({req.arch_model})", flush=True)
    try:
        thread_id = str(uuid.uuid4())
        proj_path = Path(req.project_dir.strip().strip('"').strip("'"))
        graph = build_agent_graph(
            project_dir=req.project_dir,
            architect_cfg=(req.arch_provider, req.arch_model),
            developer_cfg=(req.dev_provider, req.dev_model),
            reviewer_cfg=(req.rev_provider, req.rev_model),
            test_command=req.test_command,
            max_fix_attempts=req.max_retries,
        )
        SESSIONS[thread_id] = {"graph": graph, "proj_path": proj_path}
        config = {"configurable": {"thread_id": thread_id}}

        for _ in graph.stream({"task": req.task, "plan_feedback": "", "env_error": ""}, config):
            pass

        return _extract_plan_response(thread_id, graph, config)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.post("/api/plan/{thread_id}/revise")
def revise_plan(thread_id: str, req: PlanReviseRequest):
    """Send user edits/feedback back to Architect for re-evaluation, then pause again."""
    session = SESSIONS.get(thread_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Run Plan first.")

    graph = session["graph"]
    config = {"configurable": {"thread_id": thread_id}}

    feedback_text = (
        req.feedback.strip()
        or "Validate and synchronize dependencies and ARCHITECTURE.md with the user-edited task list."
    )
    updates: dict = {"plan_feedback": feedback_text}
    if req.tasks is not None:
        updates["pending_tasks"] = [t.model_dump() for t in req.tasks]
    if req.architecture is not None:
        updates["architecture"] = req.architecture

    try:
        graph.update_state(config, updates)
        for _ in graph.stream(None, config):
            pass
        return _extract_plan_response(thread_id, graph, config)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.post("/api/build/{thread_id}")
def approve_and_build(
    thread_id: str,
    req: Optional[BuildOverrideRequest] = Body(default=None),
):
    """Approve the current plan (optionally applying direct user edits as-is) and start building."""
    session = SESSIONS.get(thread_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Run Plan first.")

    graph = session["graph"]
    proj_path = session["proj_path"]
    config = {"configurable": {"thread_id": thread_id}}

    updates: dict = {"plan_feedback": ""}
    if req is not None:
        if req.tasks is not None:
            updates["pending_tasks"] = [t.model_dump() for t in req.tasks]
        if req.architecture is not None:
            updates["architecture"] = req.architecture
            (proj_path / "ARCHITECTURE.md").write_text(req.architecture, encoding="utf-8")

    graph.update_state(config, updates)
    if req is not None and (req.tasks is not None or req.architecture is not None):
        save_checkpoint(proj_path, dict(graph.get_state(config).values), "developer")

    return _stream_graph_events(graph, None, config)


@app.post("/api/resume")
def resume_project(req: PlanRequest):
    proj_path = Path(req.project_dir.strip().strip('"').strip("'"))
    ckpt_file = proj_path / ".agent_state.json"
    if not ckpt_file.exists():
        raise HTTPException(status_code=404, detail="No .agent_state.json found in target folder.")

    ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
    next_node = ckpt.get("next_node", "tester")
    saved_state = ckpt["state"]
    saved_state.setdefault("env_error", "")

    if next_node == "done":
        raise HTTPException(status_code=400, detail="Project is already marked done in PROGRESS.md.")

    thread_id = str(uuid.uuid4())
    graph = build_agent_graph(
        project_dir=req.project_dir,
        architect_cfg=(req.arch_provider, req.arch_model),
        developer_cfg=(req.dev_provider, req.dev_model),
        reviewer_cfg=(req.rev_provider, req.rev_model),
        test_command=req.test_command,
        max_fix_attempts=req.max_retries,
        start_node=next_node,
    )
    config = {"configurable": {"thread_id": thread_id}}
    return _stream_graph_events(graph, saved_state, config, intro_msg=f"Resuming from [{next_node}]...")