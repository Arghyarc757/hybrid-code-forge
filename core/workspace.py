import json
import shlex
import shutil
from datetime import datetime
from pathlib import Path
from typing import List

from core.schemas import PatchBlock

IGNORED_DIRS = {
    "node_modules", ".git", "target", "dist", "build", ".venv", "__pycache__", ".idea", ".mypy_cache"
}
MANIFEST_FILES = (
    "package.json", "pom.xml", "build.gradle", "requirements.txt", "pyproject.toml"
)
AGENT_META_FILES = {
    ".agent_state.json", "ARCHITECTURE.md", "PROGRESS.md", "CHANGELOG.md", "PROJECT_HANDOFF.md"
}


def safe_path(proj_path: Path, rel_path: str) -> Path:
    """Resolve a relative path and block path traversal outside proj_path."""
    root = proj_path.resolve()
    target = (root / rel_path).resolve()
    if root not in target.parents and target != root:
        raise ValueError(f"Blocked unsafe path outside project directory: {rel_path}")
    return target


def strip_code_fences(text: str) -> str:
    """Remove accidental ```lang ... ``` wrappers from model output."""
    lines = text.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].startswith("```"):
        return "\n".join(lines[1:-1])
    return text


def check_command_available(command: str) -> tuple[bool, str]:
    """Verify the test runner binary exists on PATH before invoking subprocess."""
    cmd = (command or "").strip()
    if not cmd:
        return False, "Test command is empty."

    try:
        tokens = shlex.split(cmd, posix=False)
    except ValueError:
        tokens = cmd.split()

    if not tokens:
        return False, "Test command is empty."

    binary = tokens[0].strip('"').strip("'")
    if shutil.which(binary) is None:
        return (
            False,
            f"Executable '{binary}' was not found on PATH. Install it or restart the server after updating PATH.",
        )
    return True, ""


def read_selected_files(
    proj_path: Path,
    rel_paths: list[str],
    max_files: int = 5,
    max_chars_per_file: int = 8000,
) -> str:
    """Safely read up to `max_files` existing files for Architect context."""
    blocks = []
    seen = set()
    for rel in rel_paths:
        if len(blocks) >= max_files:
            break
        rel_clean = (rel or "").strip()
        if not rel_clean or rel_clean in seen:
            continue
        seen.add(rel_clean)
        try:
            target = safe_path(proj_path, rel_clean)
        except ValueError:
            continue
        if target.exists() and target.is_file():
            content = target.read_text(encoding="utf-8", errors="replace")
            if len(content) > max_chars_per_file:
                content = content[:max_chars_per_file] + "\n... [truncated]"
            blocks.append(f"=== {rel_clean} ===\n{content}")
    return "\n\n".join(blocks)


def index_repo(proj_path: Path, max_files: int = 100) -> str:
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


def _replace_normalized_lines(content: str, search: str, replace: str) -> tuple[str, bool]:
    """Fallback matcher ignoring leading/trailing whitespace per line; aborts if ambiguous."""
    search_lines = [line.strip() for line in search.splitlines()]
    while search_lines and not search_lines[0]:
        search_lines.pop(0)
    while search_lines and not search_lines[-1]:
        search_lines.pop()
    if not search_lines:
        return content, False

    content_lines = content.splitlines()
    stripped_content = [line.strip() for line in content_lines]
    window = len(search_lines)

    matches = [
        i
        for i in range(len(stripped_content) - window + 1)
        if stripped_content[i : i + window] == search_lines
    ]
    if len(matches) != 1:
        return content, False

    idx = matches[0]
    first_matched = content_lines[idx]
    base_indent = first_matched[: len(first_matched) - len(first_matched.lstrip())]
    replace_lines = replace.splitlines()
    if replace_lines and not replace_lines[0].startswith((" ", "\t")) and base_indent:
        replace_lines = [f"{base_indent}{ln}" if ln.strip() else ln for ln in replace_lines]

    merged = content_lines[:idx] + replace_lines + content_lines[idx + window :]
    trailing_nl = "\n" if content.endswith("\n") else ""
    return "\n".join(merged) + trailing_nl, True


def apply_patches(existing: str, patches: List[PatchBlock]) -> tuple[str, bool]:
    """Apply search/replace blocks sequentially with exact match first, then whitespace-tolerant fallback."""
    if not patches:
        return existing, False

    updated = existing
    for p in patches:
        if not p.search:
            return existing, False
        if p.search in updated:
            updated = updated.replace(p.search, p.replace, 1)
        else:
            updated, ok = _replace_normalized_lines(updated, p.search, p.replace)
            if not ok:
                return existing, False
    return updated, True


def append_changelog(proj_path: Path, rel_path: str, action: str, summary: str):
    """Append a structured Markdown entry to CHANGELOG.md."""
    cl_path = proj_path / "CHANGELOG.md"
    if not cl_path.exists():
        cl_path.write_text(
            "# Changelog\n\nAll automated code changes made by Hybrid Code Forge.\n\n",
            encoding="utf-8",
        )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"- **[{timestamp}] `{rel_path}` ({action}):** {summary}\n"
    with cl_path.open("a", encoding="utf-8") as f:
        f.write(entry)


def save_checkpoint(proj_path: Path, state: dict, next_node: str):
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
    lines.append(
        f"\n**Status:** Next node -> `{next_node}` (Fix attempts: {state.get('fix_attempts', 0)})"
    )

    (proj_path / "PROGRESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")