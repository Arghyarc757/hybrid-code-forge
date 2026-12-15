import json
import subprocess
import time
from pathlib import Path

from core.llm import attach_local_fallback, get_llm, get_structured_llm
from core.schemas import (
    ArchitecturePlan,
    DevState,
    FilePatch,
    FileSelection,
    GeneratedFile,
    ReviewVerdict,
)
from core.workspace import (
    AGENT_META_FILES,
    IGNORED_DIRS,
    append_changelog,
    apply_patches,
    check_command_available,
    index_repo,
    read_selected_files,
    safe_path,
    save_checkpoint,
    strip_code_fences,
)

STRICT_EDIT_RULES = (
    "STRICT RULES:\n"
    "1. DO NOT modify, reformat, rename, or refactor any existing working code unless it is broken "
    "or explicitly required by the instructions.\n"
    "2. Add a brief inline comment directly above each modified block explaining WHAT changed and WHY, "
    "prefixed with `[AI-Edit]` (using the file's native comment syntax, e.g., `// [AI-Edit] ...` or `# [AI-Edit] ...`).\n"
    "3. Fill `change_summary` with a concise 1-sentence reason for the change."
)

ARCHITECT_SCHEMA_HINT = (
    "Respond ONLY with a valid JSON object matching this exact schema:\n"
    "{\n"
    '  "architecture_markdown": "High-level markdown overview",\n'
    '  "assumptions": ["Explicit technical assumption 1", "Assumption 2"],\n'
    '  "risks": ["Potential edge case or integration risk"],\n'
    '  "tasks": [\n'
    '    {"path": "package.json", "instructions": "...", "dependencies": []},\n'
    '    {"path": "src/App.jsx", "instructions": "...", "dependencies": ["src/utils/helper.js"]}\n'
    "  ]\n"
    "}\n"
)


def create_nodes(
    proj_path: Path,
    architect_cfg: tuple[str, str],
    developer_cfg: tuple[str, str],
    reviewer_cfg: tuple[str, str],
    test_command: str,
    max_fix_attempts: int,
):
    def architect_node(state: DevState) -> dict:
        proj_path.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        repo_context = index_repo(proj_path)

        # Pass 1 (existing repos only): read up to 5 relevant source files before designing the plan
        source_context = ""
        existing_files = [
            str(p.relative_to(proj_path)).replace("\\", "/")
            for p in sorted(proj_path.rglob("*"))
            if p.is_file()
            and not any(part in IGNORED_DIRS for part in p.parts)
            and p.name not in AGENT_META_FILES
        ]
        if existing_files:
            query_text = f"{state['task']}\n{state.get('plan_feedback', '')}"
            mentioned = [
                f for f in existing_files if f in query_text or Path(f).name in query_text
            ]
            selected = list(mentioned)
            if len(selected) < 5:
                try:
                    selector = get_structured_llm(
                        *architect_cfg, FileSelection, method="json_mode", timeout=60
                    )
                    pick: FileSelection = selector.invoke(
                        f"Task:\n{query_text}\n\n"
                        f"Repository files:\n" + "\n".join(existing_files[:120]) + "\n\n"
                        "Pick up to 5 existing source files you MUST read to understand class names, "
                        "packages, and method signatures before planning.\n"
                        'Respond ONLY with JSON: {"files": ["relative/path1", ...]}'
                    )
                    selected.extend(pick.files)
                except Exception as e:
                    print(f"[Architect] File selection skipped: {e}", flush=True)

            source_context = read_selected_files(proj_path, selected, max_files=5)
            if source_context:
                print(
                    f"[Architect] Read {source_context.count('=== ')} existing source file(s) for context.",
                    flush=True,
                )

        sources_section = (
            f"\n\nRelevant Existing Source Files:\n{source_context}\n"
            if source_context
            else ""
        )

        planner = get_structured_llm(
            *architect_cfg, ArchitecturePlan, method="json_mode", timeout=180
        )

        # Revision Mode: re-evaluate existing plan while locking user changes as hard constraints
        if state.get("plan_feedback"):
            print("[Architect] Re-evaluating plan with user edits/feedback...", flush=True)
            current_tasks_json = json.dumps(state.get("pending_tasks", []), indent=2)
            prompt = (
                f"Original Task:\n{state['task']}\n\n"
                f"Current Repository State:\n{repo_context}"
                f"{sources_section}\n"
                f"Previous Architecture:\n{state.get('architecture', '')}\n\n"
                f"Current Task List (may already contain user edits):\n{current_tasks_json}\n\n"
                f"User Feedback / Revision Request:\n{state['plan_feedback']}\n\n"
                "HARD CONSTRAINTS:\n"
                "1. User edits and feedback are NON-NEGOTIABLE. Do NOT revert user changes or re-add removed files.\n"
                "2. Update `dependencies`, affected file `instructions`, `assumptions`, `risks`, and `architecture_markdown` "
                "so the entire plan stays internally consistent with the user's changes.\n\n"
                f"{ARCHITECT_SCHEMA_HINT}"
            )
        else:
            print("[Architect] Indexing repository & designing initial plan...", flush=True)
            prompt = (
                f"Design a clean, modular implementation for:\n{state['task']}\n\n"
                f"Current Repository State:\n{repo_context}"
                f"{sources_section}\n"
                "If this is an existing repository, DO NOT overwrite untouched files; "
                "only include new or modified files in `tasks`, and list existing files they import from in `dependencies`.\n"
                "List your key technical assumptions in `assumptions` and edge-case/integration risks in `risks`.\n\n"
                f"{ARCHITECT_SCHEMA_HINT}"
                "Include concrete FileTasks in `tasks` (config/build files first, then core logic/utilities, then UI/controllers, then unit tests)."
            )

        plan: ArchitecturePlan = planner.invoke(prompt)

        if not plan.tasks:
            raise ValueError("Architect returned 0 file tasks. Try running Plan again or switch models.")

        elapsed = time.perf_counter() - t0
        mode_label = "Revised" if state.get("plan_feedback") else "Queued"
        print(f"[Architect] {mode_label} {len(plan.tasks)} files in {elapsed:.1f}s.", flush=True)
        (proj_path / "ARCHITECTURE.md").write_text(plan.architecture_markdown, encoding="utf-8")

        out = {
            "architecture": plan.architecture_markdown,
            "assumptions": plan.assumptions,
            "risks": plan.risks,
            "plan_feedback": "",
            "pending_tasks": [t.model_dump() for t in plan.tasks],
            "completed_files": [],
            "target_fix_file": "",
            "last_patched_file": "",
            "feedback": "",
            "tests_passed": False,
            "fix_attempts": 0,
            "env_error": "",
            "last_log": f"{mode_label} {len(plan.tasks)} files in {elapsed:.1f}s.",
            "changelog_entries": [],
            "debrief_notes": [],
        }
        save_checkpoint(proj_path, {**state, **out}, "developer")
        return out

    def developer_node(state: DevState) -> dict:
        writer = get_structured_llm(*developer_cfg, GeneratedFile)

        # Case 1: Context-sliced file-by-file creation OR in-place edit of existing files
        if state["pending_tasks"]:
            current = state["pending_tasks"][0]
            remaining = state["pending_tasks"][1:]
            rel_path = current["path"]
            out_path = safe_path(proj_path, rel_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            dep_context = []
            for dep in current.get("dependencies", []):
                dep_file = safe_path(proj_path, dep)
                if dep_file.exists():
                    dep_context.append(f"=== {dep} ===\n{dep_file.read_text(encoding='utf-8')}")
            deps_block = "\n\n".join(dep_context) if dep_context else "None"

            if out_path.exists() and out_path.read_text(encoding="utf-8").strip():
                existing = out_path.read_text(encoding="utf-8")
                print(f"[Developer] Editing existing file {rel_path}...", flush=True)
                patched_ok = False
                new_content = existing
                patch_summary = ""

                try:
                    patcher = get_structured_llm(*developer_cfg, FilePatch)
                    patch_res: FilePatch = patcher.invoke(
                        f"Modify `{rel_path}` using minimal search/replace patches.\n\n"
                        f"{STRICT_EDIT_RULES}\n\n"
                        f"Instructions:\n{current['instructions']}\n\n"
                        f"Current file:\n{existing}\n\n"
                        f"Dependency files:\n{deps_block}\n\n"
                        "Copy the `search` block VERBATIM from the current file."
                    )
                    new_content, patched_ok = apply_patches(existing, patch_res.patches)
                    patch_summary = patch_res.change_summary
                except Exception:
                    patched_ok = False

                if not patched_ok:
                    print(f"[Developer] Patch mismatch on {rel_path}; falling back to full rewrite.", flush=True)
                    result: GeneratedFile = writer.invoke(
                        f"Update existing file `{rel_path}`.\n\n"
                        f"{STRICT_EDIT_RULES}\n\n"
                        f"Instructions:\n{current['instructions']}\n\n"
                        f"Current file:\n{existing}\n\n"
                        f"Dependency files:\n{deps_block}\n\n"
                        "Preserve all unrelated existing code. Return complete valid raw file content (no ``` fences)."
                    )
                    new_content = strip_code_fences(result.content)
                    patch_summary = result.change_summary

                out_path.write_text(new_content, encoding="utf-8")
                action = "Edited via diff" if patched_ok else "Edited via rewrite"
                summary = patch_summary or current["instructions"][:120]
                append_changelog(proj_path, rel_path, action, summary)
                action_log = f"{action} `{rel_path}` ({len(remaining)} remaining)."
            else:
                print(f"[Developer] Generating {rel_path}...", flush=True)
                result: GeneratedFile = writer.invoke(
                    f"Create file: `{rel_path}`\n\n"
                    f"Instructions:\n{current['instructions']}\n\n"
                    f"Dependency files you are importing from:\n{deps_block}\n\n"
                    "Output complete, valid raw file content only (no ``` fences) and a 1-line `change_summary`."
                )
                out_path.write_text(strip_code_fences(result.content), encoding="utf-8")
                action = "Created"
                summary = result.change_summary or current["instructions"][:120]
                append_changelog(proj_path, rel_path, action, summary)
                action_log = f"Created `{rel_path}` ({len(remaining)} remaining)."

            out = {
                "pending_tasks": remaining,
                "completed_files": state["completed_files"] + [rel_path],
                "last_patched_file": "",
                "last_log": action_log,
                "changelog_entries": [f"`{rel_path}` ({action}): {summary}"],
            }
            save_checkpoint(proj_path, {**state, **out}, "developer" if remaining else "reviewer")
            return out

        # Case 2: Targeted single-file bug fix (Search/Replace Diff with safe fallback)
        if not state["completed_files"]:
            raise ValueError("No files were queued or created to fix.")

        target = state["target_fix_file"] or state["completed_files"][0]
        print(f"[Developer] Patching {target}...", flush=True)
        target_path = safe_path(proj_path, target)
        existing = target_path.read_text(encoding="utf-8") if target_path.exists() else ""

        patched_ok = False
        new_content = existing
        patch_summary = ""

        if existing.strip():
            try:
                patcher = get_structured_llm(*developer_cfg, FilePatch)
                patch_res: FilePatch = patcher.invoke(
                    f"Fix `{target}` using minimal search/replace patches.\n\n"
                    f"{STRICT_EDIT_RULES}\n\n"
                    f"Current file:\n{existing}\n\n"
                    f"Error/Feedback:\n{state['feedback']}\n\n"
                    "Copy the `search` block VERBATIM from the current file."
                )
                new_content, patched_ok = apply_patches(existing, patch_res.patches)
                patch_summary = patch_res.change_summary
            except Exception:
                patched_ok = False

        if not patched_ok:
            print(f"[Developer] Patch mismatch on {target}; falling back to full rewrite.", flush=True)
            result: GeneratedFile = writer.invoke(
                f"Fix `{target}`:\n{existing}\n\n"
                f"{STRICT_EDIT_RULES}\n\n"
                f"Error/Feedback:\n{state['feedback']}\n\n"
                "Return complete corrected raw file content (no ``` fences)."
            )
            new_content = strip_code_fences(result.content)
            patch_summary = result.change_summary

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(new_content, encoding="utf-8")

        action = "Bugfix via diff" if patched_ok else "Bugfix via rewrite"
        summary = patch_summary or "Fixed failing test or review issue."
        append_changelog(proj_path, target, action, summary)

        out = {
            "fix_attempts": state["fix_attempts"] + 1,
            "feedback": "",
            "target_fix_file": "",
            "last_patched_file": target,
            "last_log": f"Patched `{target}` ({action}).",
            "changelog_entries": [f"`{target}` ({action}): {summary}"],
        }
        save_checkpoint(proj_path, {**state, **out}, "reviewer")
        return out

    def reviewer_node(state: DevState) -> dict:
        reviewer = get_structured_llm(*reviewer_cfg, ReviewVerdict, method="json_mode")

        def _is_valid_target(rel: str) -> bool:
            if not rel:
                return False
            if rel in state["completed_files"]:
                return True
            try:
                return safe_path(proj_path, rel).exists()
            except ValueError:
                return False

        files_to_review = (
            [state["last_patched_file"]]
            if (state.get("last_patched_file") and not state.get("feedback"))
            else state["completed_files"]
        )
        snapshots = [
            f"=== {rel} ===\n{safe_path(proj_path, rel).read_text(encoding='utf-8')}"
            for rel in files_to_review
            if safe_path(proj_path, rel).exists()
        ]
        files_list = ", ".join(state["completed_files"])

        if state.get("feedback"):
            print("[Reviewer] Triaging test failure to locate broken file...", flush=True)
            repo_tree = index_repo(proj_path)
            verdict: ReviewVerdict = reviewer.invoke(
                f"Tests failed with the following terminal output:\n{state['feedback']}\n\n"
                f"Repository Overview:\n{repo_tree}\n\n"
                f"Recently modified files ({files_list}):\n"
                + "\n\n".join(snapshots)
                + "\n\nIdentify the EXACT single file in the repository (modified or pre-existing) that caused this error "
                "and write clear, concrete fix instructions for the Developer.\n"
                'Respond ONLY with valid JSON: {"approved": false, "target_file": "exact/relative/path", "feedback": "exact fix instructions"}'
            )
            target = (
                verdict.target_file
                if _is_valid_target(verdict.target_file)
                else (state["completed_files"][-1] if state["completed_files"] else "")
            )
            out = {
                "target_fix_file": target,
                "last_patched_file": "",
                "feedback": verdict.feedback or state["feedback"],
                "last_log": f"Triaged test failure -> targeting `{target}`.",
            }
            print(f"[Reviewer] Targeted `{target}` for fix.", flush=True)
            save_checkpoint(proj_path, {**state, **out}, "developer")
            return out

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
            target = (
                verdict.target_file
                if _is_valid_target(verdict.target_file)
                else state.get("last_patched_file", "")
            )
            out = {
                "feedback": verdict.feedback,
                "target_fix_file": target,
                "last_patched_file": "",
                "last_log": f"Review requested changes in `{target}`.",
            }

        nxt = "developer" if (out["feedback"] and state["fix_attempts"] < max_fix_attempts) else "tester"
        save_checkpoint(proj_path, {**state, **out}, nxt)
        return out

    def tester_node(state: DevState) -> dict:
        # Pre-flight check: halt immediately if the test runner binary is missing from PATH
        ok, err_msg = check_command_available(test_command)
        if not ok:
            print(f"[Tester] ENVIRONMENT ERROR: {err_msg}", flush=True)
            out = {
                "tests_passed": False,
                "env_error": err_msg,
                "feedback": "",
                "last_log": f"[ENV ERROR] {err_msg} Halting without mutating code.",
            }
            save_checkpoint(proj_path, {**state, **out}, "debrief")
            return out

        print(f"[Tester] Running `{test_command}`...", flush=True)
        if (proj_path / "package.json").exists() and not (proj_path / "node_modules").exists():
            npm_ok, npm_err = check_command_available("npm")
            if not npm_ok:
                out = {
                    "tests_passed": False,
                    "env_error": npm_err,
                    "feedback": "",
                    "last_log": f"[ENV ERROR] {npm_err} Halting without mutating code.",
                }
                save_checkpoint(proj_path, {**state, **out}, "debrief")
                return out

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
                    "env_error": "",
                    "target_fix_file": "package.json",
                    "feedback": f"npm install failed:\n{out_text[-3000:]}",
                    "last_log": "npm install failed.",
                }
                nxt = "reviewer" if state["fix_attempts"] < max_fix_attempts else "debrief"
                save_checkpoint(proj_path, {**state, **out}, nxt)
                return out

        proc = subprocess.run(
            test_command,
            cwd=proj_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            shell=True,
        )
        if proc.returncode == 0:
            out = {
                "tests_passed": True,
                "env_error": "",
                "feedback": "",
                "last_log": f"Tests passed (`{test_command}`).",
            }
            save_checkpoint(proj_path, {**state, **out}, "debrief")
            return out

        out_text = (proc.stdout or "") + (proc.stderr or "")
        env_signatures = ("is not recognized", "command not found")
        if proc.returncode in (127, 9009) or any(sig in out_text.lower() for sig in env_signatures):
            msg = f"Environment/CLI failure running `{test_command}` (exit {proc.returncode})."
            print(f"[Tester] ENVIRONMENT ERROR: {msg}", flush=True)
            out = {
                "tests_passed": False,
                "env_error": msg,
                "feedback": "",
                "last_log": f"[ENV ERROR] {msg} Halting without mutating code.",
            }
            save_checkpoint(proj_path, {**state, **out}, "debrief")
            return out

        out = {
            "tests_passed": False,
            "env_error": "",
            "target_fix_file": "",
            "feedback": f"Command `{test_command}` failed:\n{out_text[-3000:]}",
            "last_log": f"Tests failed (exit code {proc.returncode}). Sending to Reviewer for triage.",
        }
        nxt = "reviewer" if state["fix_attempts"] < max_fix_attempts else "debrief"
        save_checkpoint(proj_path, {**state, **out}, nxt)
        return out

    def debrief_node(state: DevState) -> dict:
        print("[Debrief] Writing PROJECT_HANDOFF.md...", flush=True)
        debrief_llm = attach_local_fallback(get_llm(*reviewer_cfg), reviewer_cfg[0])

        changes_block = (
            "\n".join(f"- {c}" for c in state.get("changelog_entries", []))
            or "No modifications recorded."
        )
        env_note = (
            f"\n- Environment Error (halted without mutating code): {state['env_error']}"
            if state.get("env_error")
            else ""
        )
        res = debrief_llm.invoke(
            f"Write a concise PROJECT_HANDOFF.md summarizing:\n"
            f"- Built/modified files: {state['completed_files']}\n"
            f"- Test status: passed={state['tests_passed']}{env_note}\n"
            f"- Changelog:\n{changes_block}\n"
            f"- How to run the project."
        )
        (proj_path / "PROJECT_HANDOFF.md").write_text(res.content, encoding="utf-8")
        out = {
            "debrief_notes": [res.content],
            "last_log": "PROJECT_HANDOFF.md generated. Pipeline complete.",
        }
        save_checkpoint(proj_path, {**state, **out}, "done")
        return out

    return architect_node, developer_node, reviewer_node, tester_node, debrief_node