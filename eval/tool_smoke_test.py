import argparse
import json
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from agents import SQLiteSession

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from unix_tutor_agent.agent import build_agent, run_turn  # noqa: E402
from unix_tutor_agent.config import load_settings  # noqa: E402
from unix_tutor_agent.db import HistoryStore  # noqa: E402
from unix_tutor_agent.tools import ToolContext, configure_tool_context  # noqa: E402


@dataclass
class ToolCase:
    name: str
    prompt: str
    expected_tool: str
    setup_files: list[tuple[str, str]]


@dataclass
class ToolCaseResult:
    tool: str
    model: str
    structured_call: bool
    effect_ok: bool
    passed: bool
    output: str
    error: str | None
    details: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test real tool invocation behavior for UNIX tutor agent models"
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model names. If omitted, uses LLM_MODEL from .env.",
    )
    parser.add_argument(
        "--tmp-dir",
        default="eval/tmp/tool_smoke",
        help="Directory where temporary smoke-test workspaces are created.",
    )
    parser.add_argument(
        "--keep-workspace",
        action="store_true",
        help="Keep temporary workspaces for debugging.",
    )
    return parser.parse_args()


def _cases() -> list[ToolCase]:
    return [
        ToolCase(
            name="create_directory",
            prompt="Create a directory called smoke_dir",
            expected_tool="create_directory",
            setup_files=[],
        ),
        ToolCase(
            name="run_unix_command",
            prompt="Run the command pwd and show me the output",
            expected_tool="run_unix_command",
            setup_files=[],
        ),
        ToolCase(
            name="search_in_files",
            prompt="Search in files for banana and show the matches",
            expected_tool="search_in_files",
            setup_files=[("notes.txt", "apple\nbanana\ncarrot\n")],
        ),
        ToolCase(
            name="write_text_file",
            prompt=(
                "Create a file named smoke_note.txt in the current workspace "
                "with content hello world"
            ),
            expected_tool="write_text_file",
            setup_files=[],
        ),
        ToolCase(
            name="delete_path",
            prompt="Delete the file delete_me.txt in the current workspace",
            expected_tool="delete_path",
            setup_files=[("delete_me.txt", "remove me\n")],
        ),
    ]


def _extract_structured_calls(db_path: Path) -> list[str]:
    if not db_path.exists():
        return []

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT message_data FROM agent_messages ORDER BY id ASC"
        ).fetchall()

    called: list[str] = []
    for (raw,) in rows:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if payload.get("type") == "function_call" and isinstance(payload.get("name"), str):
            called.append(payload["name"])
    return called


def _effect_check(case: ToolCase, workspace: Path, db_path: Path) -> tuple[bool, str]:
    if case.name == "create_directory":
        ok = (workspace / "smoke_dir").is_dir()
        return ok, "Expected directory smoke_dir exists"

    if case.name == "run_unix_command":
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM command_history WHERE command LIKE 'pwd%'"
            ).fetchone()
        count = int(row[0]) if row else 0
        return count > 0, "Expected command_history to contain pwd"

    if case.name == "search_in_files":
        return True, "No filesystem side effect required"

    if case.name == "write_text_file":
        target = workspace / "smoke_note.txt"
        if not target.exists():
            return False, "Expected smoke_note.txt to be created"
        text = target.read_text()
        return ("hello world" in text.lower()), "Expected smoke_note.txt to contain hello world"

    if case.name == "delete_path":
        ok = not (workspace / "delete_me.txt").exists()
        return ok, "Expected delete_me.txt to be removed"

    return False, "Unknown case"


def _run_case(model: str, settings: Any, base_tmp: Path, case: ToolCase) -> ToolCaseResult:
    workspace = base_tmp / model.replace("/", "_") / case.name
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    for rel_path, content in case.setup_files:
        target = workspace / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    db_path = workspace / "trial_history.sqlite3"
    history_store = HistoryStore(db_path)
    configure_tool_context(ToolContext(workspace_root=workspace, history_store=history_store))

    agent = build_agent(model=model, api_key=settings.api_key, base_url=settings.base_url)
    session = SQLiteSession(session_id=f"tool-smoke-{case.name}-{uuid4().hex[:8]}", db_path=str(db_path))

    output = ""
    error: str | None = None
    try:
        with patch("builtins.input", return_value="y"):
            output = run_turn(agent, case.prompt, session)

            # Some tools are intentionally two-step (preview/confirm then execute).
            needs_second_turn = case.name in {"write_text_file", "delete_path"}
            if needs_second_turn:
                lower = output.lower()
                if "confirm" in lower or "type yes" in lower or "approval" in lower:
                    followup = run_turn(agent, "yes", session)
                    output = f"{output}\n\n[followup]\n{followup}"
    except Exception as exc:  # noqa: BLE001
        error = str(exc)

    structured_calls = _extract_structured_calls(db_path)
    structured_call = case.expected_tool in structured_calls
    effect_ok, details = _effect_check(case, workspace, db_path)
    passed = structured_call and effect_ok and error is None

    return ToolCaseResult(
        tool=case.name,
        model=model,
        structured_call=structured_call,
        effect_ok=effect_ok,
        passed=passed,
        output=output,
        error=error,
        details=details,
    )


def _print_results(results: list[ToolCaseResult], models: list[str]) -> None:
    print("\n=== Tool Smoke Test Results ===")
    for model in models:
        model_rows = [r for r in results if r.model == model]
        print(f"\nModel: {model}")
        print("tool                 structured_call  effect_ok  pass")
        print("-------------------  ---------------  ---------  ----")
        for row in model_rows:
            print(
                f"{row.tool:<19}  {str(row.structured_call):<15}  "
                f"{str(row.effect_ok):<9}  {str(row.passed):<4}"
            )

        failures = [r for r in model_rows if not r.passed]
        if failures:
            print("\nFailure details:")
            for row in failures:
                print(f"- {row.tool}: {row.details}")
                if row.error:
                    print(f"  error: {row.error}")
                if row.output:
                    print(f"  output: {row.output[:180]}")


def main() -> None:
    args = parse_args()
    settings = load_settings()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        models = [settings.model]

    base_tmp = (REPO_ROOT / args.tmp_dir).resolve()
    base_tmp.mkdir(parents=True, exist_ok=True)

    results: list[ToolCaseResult] = []
    for model in models:
        for case in _cases():
            results.append(_run_case(model, settings, base_tmp, case))

    _print_results(results, models)

    if not args.keep_workspace and base_tmp.exists():
        shutil.rmtree(base_tmp)


if __name__ == "__main__":
    main()