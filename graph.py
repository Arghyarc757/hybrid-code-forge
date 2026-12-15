from pathlib import Path
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from core.nodes import create_nodes
from core.schemas import DevState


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

    architect_node, developer_node, reviewer_node, tester_node, debrief_node = create_nodes(
        proj_path=proj_path,
        architect_cfg=architect_cfg,
        developer_cfg=developer_cfg,
        reviewer_cfg=reviewer_cfg,
        test_command=test_command,
        max_fix_attempts=max_fix_attempts,
    )

    workflow = StateGraph(DevState)
    workflow.add_node("architect", architect_node)
    workflow.add_node("plan_review", lambda state: {})
    workflow.add_node("developer", developer_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("tester", tester_node)
    workflow.add_node("debrief", debrief_node)

    workflow.set_entry_point(start_node)
    workflow.add_edge("architect", "plan_review")
    workflow.add_conditional_edges(
        "plan_review",
        lambda s: "architect" if s.get("plan_feedback") else "developer",
    )
    workflow.add_conditional_edges(
        "developer", lambda s: "developer" if s["pending_tasks"] else "reviewer"
    )
    workflow.add_conditional_edges(
        "reviewer",
        lambda s: "developer" if (s["feedback"] and s["fix_attempts"] < max_fix_attempts) else "tester",
    )
    workflow.add_conditional_edges(
        "tester",
        lambda s: (
            "debrief"
            if s.get("env_error")
            else ("reviewer" if (not s["tests_passed"] and s["fix_attempts"] < max_fix_attempts) else "debrief")
        ),
    )
    workflow.add_edge("debrief", END)

    interrupt_before = ["plan_review"] if start_node == "architect" else []
    return workflow.compile(checkpointer=MemorySaver(), interrupt_before=interrupt_before)