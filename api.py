import json
import traceback
import uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graph import build_agent_graph

app = FastAPI(title="Multi-Agent Dev Studio API")

# Allow Vite React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for active local sessions (thread_id -> compiled graph)
SESSIONS = {}


class PlanRequest(BaseModel):
    task: str
    project_dir: str
    test_command: str = "npx vitest run"
    max_retries: int = 3
    arch_provider: str = "NVIDIA NIM (Cloud)"
    arch_model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    dev_provider: str = "Ollama (Local)"
    dev_model: str = "qwen2.5-coder:7b"
    rev_provider: str = "NVIDIA NIM (Cloud)"
    rev_model: str = "meta/llama-3.3-70b-instruct"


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


@app.post("/api/plan")
def create_plan(req: PlanRequest):
    print(f"\n[API] /api/plan received | Architect={req.arch_provider} ({req.arch_model})", flush=True)
    try:
        thread_id = str(uuid.uuid4())
        graph = build_agent_graph(
            project_dir=req.project_dir,
            architect_cfg=(req.arch_provider, req.arch_model),
            developer_cfg=(req.dev_provider, req.dev_model),
            reviewer_cfg=(req.rev_provider, req.rev_model),
            test_command=req.test_command,
            max_fix_attempts=req.max_retries,
        )
        SESSIONS[thread_id] = graph
        config = {"configurable": {"thread_id": thread_id}}

        architecture = ""
        pending_files = []

        for event in graph.stream({"task": req.task}, config):
            for _, output in event.items():
                if isinstance(output, dict) and "architecture" in output:
                    architecture = output["architecture"]
                    pending_files = [t["path"] for t in output.get("pending_tasks", [])]

        return {
            "thread_id": thread_id,
            "architecture": architecture,
            "pending_files": pending_files,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.post("/api/build/{thread_id}")
def approve_and_build(thread_id: str):
    graph = SESSIONS.get(thread_id)
    if not graph:
        raise HTTPException(status_code=404, detail="Session not found. Run Plan first.")

    config = {"configurable": {"thread_id": thread_id}}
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