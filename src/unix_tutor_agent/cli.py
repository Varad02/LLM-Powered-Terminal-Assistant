import atexit
import logging
import os
import readline
import shlex
import subprocess
import sys
from pathlib import Path

from openai import OpenAI

from .config import load_settings
from .guardrails import GuardrailStore
from .tools import HARD_BLOCKED_COMMANDS, DESTRUCTIVE_COMMANDS

log_level_name = os.getenv("UNIX_AGENT_LOG_LEVEL", "WARNING").upper()
log_level = getattr(logging, log_level_name, logging.WARNING)
logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

LLM_EXEC_PREFIX = "llm-exec"


def _translate_nl_to_command(natural_language: str, model: str, api_key: str, base_url: str) -> tuple[str, str]:
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Convert the user's natural language description into a single executable "
                    "Unix/shell command. Respond in exactly two lines:\n"
                    "COMMAND: <the raw command, no backticks>\n"
                    "EXPLANATION: <one sentence describing what the command does>"
                ),
            },
            {"role": "user", "content": natural_language},
        ],
        temperature=0,
    )
    raw = resp.choices[0].message.content.strip()
    command = ""
    explanation = ""
    for line in raw.splitlines():
        if line.startswith("COMMAND:"):
            command = line[len("COMMAND:"):].strip().strip("`")
        elif line.startswith("EXPLANATION:"):
            explanation = line[len("EXPLANATION:"):].strip()
    if not command:
        command = raw.strip().strip("`")
        if command.startswith("```"):
            inner = command.splitlines()
            command = "\n".join(inner[1:-1]).strip()
    return command, explanation


def _paths_overlap(target: Path, blocked: Path) -> bool:
    a = str(target)
    b = str(blocked)
    if sys.platform == "darwin":
        a, b = a.lower(), b.lower()
    return a == b or a.startswith(b.rstrip("/") + "/")


def _check_blocked_paths(parts: list[str], cwd: Path, guardrail_store: GuardrailStore) -> str | None:
    blocked = guardrail_store.blocked_paths()
    if not blocked:
        return None

    for arg in parts[1:]:
        candidate = Path(arg).expanduser()
        resolved = (cwd / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        for blocked_path in blocked:
            if _paths_overlap(resolved, blocked_path):
                return f"'{arg}' is inside a blocked path: {blocked_path}"

    return None


def _run_command(command: str, cwd: Path, guardrail_store: GuardrailStore | None = None) -> None:
    stripped = command.strip()
    if not stripped:
        return

    try:
        parts = shlex.split(stripped)
    except ValueError:
        print(f"[ERROR] Could not parse command: {command}")
        return

    if not parts:
        return

    cmd_name = parts[0]

    if cmd_name in HARD_BLOCKED_COMMANDS:
        print(f"[BLOCKED] '{cmd_name}' is not allowed by guardrails.")
        return

    if cmd_name in DESTRUCTIVE_COMMANDS:
        confirm = input(f"[CONFIRM] Run destructive '{command}'? [y/N] ").strip().lower()
        if confirm != "y":
            print("Cancelled.")
            return

    if guardrail_store is not None:
        err = _check_blocked_paths(parts, cwd, guardrail_store)
        if err:
            print(f"[BLOCKED] {err}")
            return

    subprocess.run(stripped, shell=True, cwd=str(cwd))


def run_cli() -> None:
    try:
        settings = load_settings()
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)

    workspace_root = Path.cwd().resolve()
    guardrail_store = GuardrailStore(settings.app_support_dir, workspace_root)

    history_file = settings.app_support_dir / ".unix_tutor_history"
    try:
        readline.read_history_file(history_file)
    except FileNotFoundError:
        pass
    readline.set_history_length(1000)
    atexit.register(readline.write_history_file, history_file)

    print("Unix Agent (type 'exit' to quit)")
    print("  llm-exec <description>  — translate natural language to a command and run it")
    print("  update-constraints      — add or remove blocked paths and soft constraint rules")
    print("  anything else           — runs directly as a shell command")
    print(f"Workspace: {workspace_root}")

    while True:
        user_input = input("\nYou> ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not user_input:
            continue

        if user_input == "update-constraints":
            print("\nWhat would you like to do?")
            print("  1. Add blocked path    — prevent access to a specific file or directory")
            print("  2. Add soft constraint — a rule added to the agent's behavior")
            print("  3. Remove a constraint — delete an existing blocked path or soft constraint")
            choice = input("Enter 1, 2, or 3: ").strip()

            if choice == "1":
                path = input("Enter the path to block: ").strip()
                ok, msg = guardrail_store.add_blocked_path(path)
                print(f"{'[OK]' if ok else '[ERROR]'} {msg}")

            elif choice == "2":
                rule = input("Enter the constraint rule: ").strip()
                if rule:
                    existing = guardrail_store.soft_constraints()
                    guardrail_store.save_soft_constraints_from_text(
                        "\n".join(existing + [rule])
                    )
                    print(f"[OK] Soft constraint added: {rule}")
                else:
                    print("[ERROR] Empty rule, nothing saved.")

            elif choice == "3":
                blocked = guardrail_store.blocked_paths_as_strings()
                soft = guardrail_store.soft_constraints()
                all_items: list[tuple[str, str]] = []

                print("\nCurrent constraints:")
                if blocked:
                    print("  Blocked paths:")
                    for p in blocked:
                        all_items.append(("blocked", p))
                        print(f"    {len(all_items)}. {p}")
                if soft:
                    print("  Soft constraints:")
                    for s in soft:
                        all_items.append(("soft", s))
                        print(f"    {len(all_items)}. {s}")

                if not all_items:
                    print("  No constraints to remove.")
                else:
                    sel = input("Enter number to remove (or blank to cancel): ").strip()
                    if sel:
                        try:
                            idx = int(sel) - 1
                            kind, value = all_items[idx]
                            if kind == "blocked":
                                ok, msg = guardrail_store.remove_blocked_path(value)
                                print(f"{'[OK]' if ok else '[ERROR]'} {msg}")
                            else:
                                remaining = [s for s in soft if s != value]
                                guardrail_store.save_soft_constraints_from_text(
                                    "\n".join(remaining)
                                )
                                print(f"[OK] Removed soft constraint: {value}")
                        except (ValueError, IndexError):
                            print("[ERROR] Invalid selection.")

            else:
                print("[ERROR] Invalid choice. Enter 1, 2, or 3.")

        elif user_input.startswith(LLM_EXEC_PREFIX + " "):
            natural_language = user_input[len(LLM_EXEC_PREFIX) + 1:].strip()
            if not natural_language:
                print("[ERROR] No input after 'llm-exec'.")
                continue
            try:
                print("Translating...")
                command, explanation = _translate_nl_to_command(
                    natural_language, settings.model, settings.api_key, settings.base_url
                )
                print(f"\n  Command:     {command}")
                if explanation:
                    print(f"  What it does: {explanation}")
                confirm = input("Run this? [y/N] ").strip().lower()
                if confirm == "y":
                    _run_command(command, workspace_root, guardrail_store)
                else:
                    print("Cancelled.")
            except Exception as exc:
                print(f"[ERROR] Translation failed: {exc}")
        else:
            _run_command(user_input, workspace_root, guardrail_store)


if __name__ == "__main__":
    run_cli()
