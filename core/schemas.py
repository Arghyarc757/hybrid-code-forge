import operator
from typing import Annotated, List, TypedDict
from pydantic import BaseModel, Field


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
    assumptions: List[str] = Field(
        default_factory=list,
        description="3-5 explicit technical assumptions made (frameworks, versions, storage, conventions).",
    )
    risks: List[str] = Field(
        default_factory=list,
        description="Key integration risks, edge cases, or ambiguities to watch out for.",
    )
    tasks: List[FileTask] = Field(
        description="Ordered list of file tasks: config/utility files first, then core logic, then UI, then unit tests."
    )


class GeneratedFile(BaseModel):
    content: str = Field(description="Complete, valid file content with no markdown fences.")
    change_summary: str = Field(
        default="",
        description="Concise one-line summary of what was created or changed and why.",
    )


class PatchBlock(BaseModel):
    search: str = Field(description="Exact existing lines from the file to replace (must match verbatim).")
    replace: str = Field(description="The corrected replacement lines.")


class FilePatch(BaseModel):
    patches: List[PatchBlock] = Field(description="One or more targeted search/replace edits.")
    change_summary: str = Field(
        default="",
        description="Concise explanation of what was changed and why (used for CHANGELOG.md).",
    )


class ReviewVerdict(BaseModel):
    approved: bool
    target_file: str = ""
    feedback: str = ""


class DevState(TypedDict):
    task: str
    architecture: str
    assumptions: List[str]
    risks: List[str]
    plan_feedback: str
    pending_tasks: List[dict]
    completed_files: List[str]
    target_fix_file: str
    last_patched_file: str
    feedback: str
    tests_passed: bool
    fix_attempts: int
    last_log: str
    env_error: str
    changelog_entries: Annotated[List[str], operator.add]
    debrief_notes: Annotated[List[str], operator.add]

# Add alongside your other Pydantic models in core/schemas.py
class FileSelection(BaseModel):
    files: List[str] = Field(
        default_factory=list,
        description="Up to 5 relative paths of existing files to read before planning.",
    )