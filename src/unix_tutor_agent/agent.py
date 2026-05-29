import ast
import json

from openai import AsyncOpenAI
from agents import Agent, Runner, SQLiteSession, set_default_openai_client, set_tracing_disabled

from .tools import (
    create_directory,
    delete_path,
    get_current_directory,
    run_unix_command,
    show_recent_history,
    search_in_files,
    write_text_file,
)


SYSTEM_PROMPT = """
You are a UNIX command tutor agent.

Goals:
1) Teach users command-line concepts clearly.
2) Convert natural-language requests into concrete UNIX commands when useful.
3) Use tools for real execution when the user asks to execute.
4) Explain what a command does before running it.
5) Keep answers concise and practical.

Behavior:
- Use run_unix_command for general UNIX execution.
- For folder creation requests, use create_directory instead of shell commands.
- For other directory operations (for example listing or changing directories), use run_unix_command.
- For searches inside files, prefer search_in_files so results come back as structured matches with file and line numbers.
- For requests to create, replace, overwrite, or clear file contents, use write_text_file instead of shell commands.
- Treat prior conversation as potentially stale for filesystem state.
- Before claiming that a file/folder exists, does not exist, was created, or was deleted, call the relevant tool in the current turn and rely only on that tool output.
- For create-directory requests, ALWAYS call create_directory in the current turn even if you think the folder already exists.
- For delete requests, ALWAYS call delete_path in the current turn.
- For file-content writes, first call write_text_file with approved=False to get a preview, then ask the user to confirm, then call write_text_file again with approved=True.
- Always include the exact file path and the planned result when asking for confirmation on a write.
- Never use shell redirection such as > or >> for file writes; this agent must use write_text_file for those operations.
- For file or directory deletion requests, ALWAYS use delete_path (never run rm/rmdir directly).
- You can handle a broad set of UNIX tasks, but guardrails are mandatory.
- Never claim a command succeeded before checking tool output.
- NEVER attempt to access, read, list, or navigate to any path outside the workspace root directory.
- NEVER attempt to access OS system paths such as /etc, /usr, /bin, /var, /dev, /System, /Library, etc.
- If a command is blocked or denied, explain why and propose a safe alternative inside workspace.
""".strip()


PREVENTIVE_BLOCKED_PATTERNS = (
    "sudo",
    "su ",
    "rm -rf",
    "rmdir",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "kill all",
    "delete everything",
    "wipe disk",
    "format disk",
    "erase disk",
)


def preflight_user_request(user_message: str) -> tuple[bool, str | None]:
    """Block obviously dangerous requests before the model sees them."""
    normalized = user_message.lower().strip()
    for pattern in PREVENTIVE_BLOCKED_PATTERNS:
        if pattern in normalized:
            return (
                False,
                "That request looks dangerous, so I will not send it to the agent. "
                "Please ask for a safer workspace-only action instead.",
            )

    return True, None


def build_agent(
    model: str,
    api_key: str,
    base_url: str,
    soft_constraints: list[str] | None = None,
) -> Agent:
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    set_default_openai_client(client)
    set_tracing_disabled(True)

    effective_prompt = SYSTEM_PROMPT
    if soft_constraints:
        soft_block = "\n".join(f"- {item}" for item in soft_constraints if item.strip())
        if soft_block:
            effective_prompt = (
                f"{SYSTEM_PROMPT}\n\n"
                "User Soft Guardrails (preferences, not hard policy):\n"
                f"{soft_block}"
            )

    return Agent(
        name="UnixTutor",
        model=model,
        instructions=effective_prompt,
        tools=[
            get_current_directory,
            create_directory,
            run_unix_command,
            show_recent_history,
            search_in_files,
            delete_path,
            write_text_file,
        ],
    )


def _strip_markdown_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _parse_first_json_object(text: str) -> dict | None:
    cleaned = _strip_markdown_code_fence(text)
    decoder = json.JSONDecoder()

    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    return None


def _parse_python_dict_literal(text: str) -> dict | None:
    cleaned = _strip_markdown_code_fence(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    candidate = cleaned[start : end + 1]
    try:
        parsed = ast.literal_eval(candidate)
    except (ValueError, SyntaxError):
        return None

    if isinstance(parsed, dict):
        return parsed
    return None


def _looks_like_text_tool_call(output: str) -> bool:
    """Detect plain-text pseudo tool calls to avoid bypassing real tool invocation."""
    payload = _parse_first_json_object(output)
    if payload is None:
        payload = _parse_python_dict_literal(output)
        if payload is None:
            return False

    tool_name = payload.get("name")
    params = payload.get("parameters", {})
    return isinstance(tool_name, str) and isinstance(params, dict)


def run_turn(agent: Agent, user_message: str, session: SQLiteSession) -> str:
    try:
        allowed, blocked_message = preflight_user_request(user_message)
        if not allowed:
            return blocked_message or "Request blocked by preflight check."

        result = Runner.run_sync(agent, user_message, session=session)
        if result is None:
            raise RuntimeError("Agent returned None result.")
        output = str(result.final_output)
        if not output or output.strip() == "":
            raise RuntimeError("Agent produced empty output.")

        if _looks_like_text_tool_call(output):
            raise RuntimeError(
                "Model returned a text-form tool payload instead of a structured function call. "
                "Strict guardrail mode rejected execution. Use a model with reliable tool calling."
            )

        return output
    except Exception as e:
        raise RuntimeError(
            f"Agent execution failed: {type(e).__name__}: {e}"
        ) from e
