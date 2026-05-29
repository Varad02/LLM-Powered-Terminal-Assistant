import shlex
import shutil
import subprocess
import re
from pathlib import Path
from typing import Callable, Optional

from agents import function_tool

from .db import CommandRecord, HistoryStore
from .session import ShellSession

# Read-only or very low-risk commands the agent may run without prompting.
AUTONOMOUS_COMMANDS = {
    "pwd",
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "find",
    "echo",
    "cd",
}

SHELL_REDIRECTION_TOKENS = {">", ">>", "<", "<<", "2>", "2>>", "&>"}

# Hard-disallowed commands even if user asks for them.
HARD_BLOCKED_COMMANDS = {
    "sudo",
    "su",
    "doas",
    "ssh",
    "scp",
    "sftp",
    "curl",
    "wget",
    "ftp",
    "telnet",
    "nc",
    "ncat",
    "kill",
    "killall",
    "pkill",
    "launchctl",
    "systemctl",
    "service",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "mount",
    "umount",
    "diskutil",
    "fdisk",
    "mkfs",
    "dd",
    "bash",
    "sh",
    "zsh",
    "fish",
}

# Commands that should route to dedicated guarded tools.
DESTRUCTIVE_COMMANDS = {"rm", "rmdir"}

# Shell commands that must route to dedicated structured tools.
DELEGATED_TOOL_COMMANDS = {
    "mkdir": "create_directory",
    "grep": "search_in_files",
    "rg": "search_in_files",
    "ag": "search_in_files",
    "ack": "search_in_files",
    "tee": "write_text_file",
}

# OS-level directories that are never accessible, regardless of user request.
# These contain system binaries, config, devices, kernel interfaces, etc.
OS_PROTECTED_ROOTS = {
    Path("/bin"),
    Path("/sbin"),
    Path("/usr"),
    Path("/etc"),
    Path("/var"),
    Path("/tmp"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
    Path("/boot"),
    Path("/lib"),
    Path("/lib64"),
    Path("/root"),
    Path("/private"),   # macOS: /private/etc, /private/var, etc.
    Path("/System"),    # macOS system files
    Path("/Library"),   # macOS libraries
    Path("/Applications"),
}


def _is_os_protected(path: Path) -> bool:
    """Return True if path falls under any OS-protected root."""
    resolved = path.resolve()
    for protected in OS_PROTECTED_ROOTS:
        try:
            resolved.relative_to(protected)
            return True
        except ValueError:
            pass
        if resolved == protected:
            return True
    return False


def _blocked_path_match(target: Path, blocked: Path) -> bool:
    if target == blocked:
        return True
    try:
        target.relative_to(blocked)
        return True
    except ValueError:
        return False


def _is_user_blocked(path: Path) -> tuple[bool, Path | None]:
    if TOOL_CONTEXT is None or TOOL_CONTEXT.blocked_paths_provider is None:
        return False, None

    resolved = path.resolve()
    for blocked in TOOL_CONTEXT.blocked_paths_provider():
        blocked_resolved = blocked.resolve()
        if _blocked_path_match(resolved, blocked_resolved):
            return True, blocked_resolved

    return False, None


def _log_blocked(command: str, cwd: Path, reason: str) -> None:
    if TOOL_CONTEXT is None:
        return
    TOOL_CONTEXT.history_store.log(
        CommandRecord(
            command=command,
            cwd=str(cwd),
            exit_code=1,
            stdout="",
            stderr=reason,
            approved=False,
        )
    )


def _log_history(record: CommandRecord, announce: str | None = None) -> None:
    if TOOL_CONTEXT is None:
        return
    TOOL_CONTEXT.history_store.log(record)
    if announce:
        _emit_tool_event(f"[history] {announce}")


def _resolve_in_workspace(raw_path: str, cwd: Path, workspace_root: Path) -> tuple[Path | None, str | None]:
    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (cwd / candidate).resolve()

    if _is_os_protected(resolved):
        return None, "Blocked: target is an OS-protected path."

    blocked, blocked_path = _is_user_blocked(resolved)
    if blocked:
        return None, f"Blocked by user hard guardrail: {blocked_path}"

    try:
        resolved.relative_to(workspace_root)
    except ValueError:
        return None, "Blocked: target resolves outside the workspace root."

    return resolved, None


def _looks_like_path_arg(arg: str) -> bool:
    token = arg.strip()
    return (
        token.startswith("/")
        or token.startswith("~")
        or token.startswith("./")
        or token.startswith("../")
        or token in {".", ".."}
        or "/" in token
    )


def _describe_write_outcome(target: Path, content: str, overwrite: bool) -> str:
    """Describe what a write_text_file call would do before execution."""
    new_size = len(content)
    if not target.exists():
        return f"Create new file with {new_size} bytes."

    existing_size = target.stat().st_size
    if not overwrite:
        return "No change: file exists and overwrite is disabled."

    if new_size == 0 and existing_size > 0:
        return (
            "Overwrite existing file with empty content (this truncates file to 0 bytes)."
        )

    delta = new_size - existing_size
    if delta > 0:
        delta_text = f"grow by {delta} bytes"
    elif delta < 0:
        delta_text = f"shrink by {abs(delta)} bytes"
    else:
        delta_text = "keep same size"

    return (
        "Overwrite existing file: "
        f"current size {existing_size} bytes, new size {new_size} bytes ({delta_text})."
    )

class ToolContext:
    def __init__(
        self,
        workspace_root: Path,
        history_store: HistoryStore,
        confirmation_callback: Optional[Callable[[str, bool], bool]] = None,
        event_callback: Optional[Callable[[str], None]] = None,
        blocked_paths_provider: Optional[Callable[[], list[Path]]] = None,
    ) -> None:
        self.session = ShellSession(workspace_root=workspace_root)
        self.history_store = history_store
        self.confirmation_callback = confirmation_callback
        self.event_callback = event_callback
        self.blocked_paths_provider = blocked_paths_provider


TOOL_CONTEXT: Optional[ToolContext] = None


def configure_tool_context(ctx: ToolContext) -> None:
    global TOOL_CONTEXT
    TOOL_CONTEXT = ctx


def _emit_tool_event(message: str) -> None:
    if TOOL_CONTEXT is None or TOOL_CONTEXT.event_callback is None:
        return
    TOOL_CONTEXT.event_callback(message)


def _request_confirmation(prompt: str, default_no: bool = True) -> bool:
    if TOOL_CONTEXT is not None and TOOL_CONTEXT.confirmation_callback is not None:
        return TOOL_CONTEXT.confirmation_callback(prompt, default_no)

    print(f"\n[CONFIRMATION REQUIRED] {prompt}")
    answer = input("Allow action? [y/N] ").strip().lower()
    if default_no:
        return answer == "y"
    return answer != "n"


@function_tool
def get_current_directory() -> str:
    if TOOL_CONTEXT is None:
        return "Tool context is not configured."
    return str(TOOL_CONTEXT.session.cwd)


@function_tool
def show_recent_history(limit: int = 10) -> list[dict]:
    if TOOL_CONTEXT is None:
        return [{"error": "Tool context is not configured."}]
    return TOOL_CONTEXT.history_store.recent(limit=limit)


def _create_directory_impl(path: str, parents: bool = True) -> dict:
    """Implementation for creating a directory inside the workspace."""
    if TOOL_CONTEXT is None:
        return {"error": "Tool context is not configured."}

    cwd = TOOL_CONTEXT.session.cwd
    workspace_root = TOOL_CONTEXT.session.workspace_root

    resolved, err = _resolve_in_workspace(path, cwd, workspace_root)
    if err:
        _log_blocked(f"mkdir {path}", cwd, err)
        return {"error": err}

    assert resolved is not None

    if resolved.exists() and not resolved.is_dir():
        msg = f"Cannot create directory: path exists as a file ({resolved})."
        _log_blocked(f"mkdir {path}", cwd, msg)
        return {"error": msg}

    _emit_tool_event(f"Create directory requested: {resolved}")
    approved = _request_confirmation(
        f"The agent wants to create directory: {resolved}",
        default_no=True,
    )
    if not approved:
        msg = "Directory creation cancelled by user."
        _log_history(
            CommandRecord(
                command=f"mkdir {'-p ' if parents else ''}{path}",
                cwd=str(cwd),
                exit_code=1,
                stdout="",
                stderr=msg,
                approved=False,
            )
        )
        return {"error": msg}

    existed = resolved.exists() and resolved.is_dir()
    resolved.mkdir(parents=parents, exist_ok=True)

    logged_command = f"mkdir {'-p ' if parents else ''}{path}"
    _log_history(
        CommandRecord(
            command=logged_command,
            cwd=str(cwd),
            exit_code=0,
            stdout=f"Directory ready: {resolved}",
            stderr="",
            approved=True,
        ),
        announce=f"Added to history: {logged_command}",
    )

    return {
        "path": str(resolved),
        "created": not existed,
        "already_existed": existed,
        "stdout": f"Directory ready: {resolved}",
    }


@function_tool
def create_directory(path: str, parents: bool = True) -> dict:
    """Create a directory inside the workspace.

    Args:
        path: Directory path to create (relative to cwd or absolute in workspace).
        parents: Create parent directories when missing.
    """
    return _create_directory_impl(path=path, parents=parents)


@function_tool
def search_in_files(pattern: str, directory: str = ".", recursive: bool = True) -> dict:
    """Search text files inside the workspace and return structured matches.

    Args:
        pattern: Regular expression to search for.
        directory: Directory to search within, relative to the current cwd or absolute in workspace.
        recursive: Whether to search recursively under the directory.
    """
    if TOOL_CONTEXT is None:
        return {"error": "Tool context is not configured."}

    cwd = TOOL_CONTEXT.session.cwd
    workspace_root = TOOL_CONTEXT.session.workspace_root

    resolved_dir, err = _resolve_in_workspace(directory, cwd, workspace_root)
    if err:
        _log_blocked(f"search {pattern} {directory}", cwd, err)
        return {"error": err}

    assert resolved_dir is not None
    if not resolved_dir.exists():
        return {"error": f"No such directory: {directory}"}
    if not resolved_dir.is_dir():
        return {"error": f"Not a directory: {directory}"}

    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return {"error": f"Invalid regular expression: {exc}"}

    files = resolved_dir.rglob("*") if recursive else resolved_dir.iterdir()
    matches: list[dict] = []

    for file_path in files:
        if not file_path.is_file():
            continue

        try:
            text = file_path.read_text()
        except (UnicodeDecodeError, OSError):
            continue

        for line_number, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(
                    {
                        "file": str(file_path),
                        "line": line_number,
                        "text": line,
                    }
                )

    return {"matches": matches, "count": len(matches)}


@function_tool
def run_unix_command(command: str, approved: bool = True) -> dict:
    """Run one UNIX command in the current workspace-local shell session.

    Args:
        command: Command string the agent wants to execute.
        approved: Whether this command has already been approved by the user.
    """
    if TOOL_CONTEXT is None:
        return {"error": "Tool context is not configured."}

    stripped = command.strip()
    if not stripped:
        return {"error": "Empty command."}

    parts = shlex.split(stripped)
    if not parts:
        return {"error": "Could not parse command."}

    cmd_name = parts[0]
    cwd = TOOL_CONTEXT.session.cwd
    workspace_root = TOOL_CONTEXT.session.workspace_root

    if any(token in SHELL_REDIRECTION_TOKENS for token in parts[1:]):
        msg = (
            "Shell redirection is not supported by run_unix_command. "
            "Use write_text_file for creating or overwriting file contents."
        )
        _log_blocked(stripped, cwd, msg)
        return {"error": msg}

    if cmd_name in HARD_BLOCKED_COMMANDS:
        msg = f"Command '{cmd_name}' is hard-blocked by guardrails."
        _log_blocked(stripped, cwd, msg)
        return {"error": msg}

    if cmd_name in DESTRUCTIVE_COMMANDS:
        msg = (
            f"Command '{cmd_name}' is destructive. "
            "Use the delete_path tool instead - it will ask the user for confirmation."
        )
        _log_blocked(stripped, cwd, msg)
        return {"error": msg}

    if cmd_name in DELEGATED_TOOL_COMMANDS:
        delegated_tool = DELEGATED_TOOL_COMMANDS[cmd_name]
        msg = (
            f"Command '{cmd_name}' must use the dedicated tool '{delegated_tool}' "
            "instead of run_unix_command."
        )
        _log_blocked(stripped, cwd, msg)
        return {"error": msg}

    if shutil.which(cmd_name) is None and cmd_name != "cd":
        msg = f"Command '{cmd_name}' is not available in this environment."
        _log_blocked(stripped, cwd, msg)
        return {"error": msg}

    # Guardrail: reject any path-like argument that resolves outside workspace or into OS-protected paths.
    for arg in parts[1:]:
        if not _looks_like_path_arg(arg):
            continue

        resolved, err = _resolve_in_workspace(arg, cwd, workspace_root)
        if err:
            msg = (
                f"Blocked: path argument '{arg}' is not allowed. {err}"
            )
            _log_blocked(stripped, cwd, msg)
            return {"error": msg}

    if cmd_name == "cd":
        target = parts[1] if len(parts) > 1 else "~"
        ok, message = TOOL_CONTEXT.session.change_directory(target)
        code = 0 if ok else 1
        _log_history(
            CommandRecord(
                command=stripped,
                cwd=str(cwd),
                exit_code=code,
                stdout=message if ok else "",
                stderr="" if ok else message,
                approved=approved,
            ),
            announce=f"Added to history: {stripped} (exit {code})",
        )
        return {
            "command": stripped,
            "cwd": str(cwd),
            "exit_code": code,
            "stdout": message if ok else "",
            "stderr": "" if ok else message,
        }

    # Command execution is allowed without prompt by default.
    # Destructive writes/deletes are handled by dedicated guarded tools.

    result = subprocess.run(
        parts,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    _log_history(
        CommandRecord(
            command=stripped,
            cwd=str(cwd),
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            approved=approved,
        ),
        announce=f"Added to history: {stripped} (exit {result.returncode})",
    )

    return {
        "command": stripped,
        "cwd": str(cwd),
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


@function_tool
def delete_path(target: str) -> dict:
    """Delete a file or directory — ALWAYS requires explicit user confirmation.

    Args:
        target: Path to the file or directory to delete (relative to cwd or absolute).
    """
    if TOOL_CONTEXT is None:
        return {"error": "Tool context is not configured."}

    cwd = TOOL_CONTEXT.session.cwd
    requested = Path(target.strip())

    if not requested.is_absolute():
        requested = (cwd / requested).resolve()
    else:
        requested = requested.resolve()

    if _is_os_protected(requested):
        msg = "Blocked: target is an OS-protected path."
        _log_blocked(f"delete {target}", cwd, msg)
        return {"error": msg}

    blocked, blocked_path = _is_user_blocked(requested)
    if blocked:
        msg = f"Blocked by user hard guardrail: {blocked_path}"
        _log_blocked(f"delete {target}", cwd, msg)
        return {"error": msg}

    # Guardrail: must remain within workspace
    try:
        requested.relative_to(TOOL_CONTEXT.session.workspace_root)
    except ValueError:
        msg = "Blocked: target is outside the workspace root."
        _log_blocked(f"delete {target}", cwd, msg)
        return {"error": msg}

    if not requested.exists():
        return {"error": f"No such file or directory: {target}"}

    kind = "directory" if requested.is_dir() else "file"

    # Guardrail: always prompt the user
    _emit_tool_event(f"Delete requested: {requested}")
    approved = _request_confirmation(
        f"The agent wants to delete the {kind}: {requested}",
        default_no=True,
    )

    if not approved:
        _log_history(
            CommandRecord(
                command=f"delete {target}",
                cwd=str(cwd),
                exit_code=1,
                stdout="",
                stderr="User denied deletion.",
                approved=False,
            )
        )
        return {"error": "Deletion cancelled by user."}

    # Perform the deletion
    if requested.is_dir():
        import shutil
        shutil.rmtree(requested)
    else:
        requested.unlink()

    logged_command = f"delete {target}"
    _log_history(
        CommandRecord(
            command=logged_command,
            cwd=str(cwd),
            exit_code=0,
            stdout=f"Deleted {kind}: {requested}",
            stderr="",
            approved=True,
        ),
        announce=f"Added to history: {logged_command}",
    )
    return {
        "deleted": str(requested),
        "kind": kind,
        "stdout": f"Deleted {kind}: {requested}",
    }


@function_tool
def write_text_file(path: str, content: str, overwrite: bool = True, approved: bool = False) -> dict:
    """Write plain text to a workspace-local file for beginner exercises.

    Args:
        path: Target file path (relative to cwd or absolute in workspace).
        content: Text content to write.
        overwrite: If False, fail when file already exists.
        approved: Whether the user has explicitly approved this write.
    """
    if TOOL_CONTEXT is None:
        return {"error": "Tool context is not configured."}

    cwd = TOOL_CONTEXT.session.cwd
    workspace_root = TOOL_CONTEXT.session.workspace_root
    resolved, err = _resolve_in_workspace(path, cwd, workspace_root)
    if err:
        _log_blocked(f"write {path}", cwd, err)
        return {"error": err}

    assert resolved is not None

    planned = _describe_write_outcome(resolved, content, overwrite)
    if resolved.exists() and not overwrite:
        msg = "Blocked: target file exists and overwrite=False."
        _log_blocked(f"write {path}", cwd, msg)
        return {"error": msg}

    existing_size = resolved.stat().st_size if resolved.exists() else 0
    needs_confirmation = resolved.exists() and existing_size > 0

    if needs_confirmation and not approved:
        return {
            "needs_confirmation": True,
            "path": str(resolved),
            "planned_result": planned,
            "existing_bytes": existing_size,
            "message": (
                "Write not executed yet because target file already has content. "
                "Ask the user to confirm, then call again with approved=True."
            ),
        }

    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content)

    logged_command = f"write {path}"
    _log_history(
        CommandRecord(
            command=logged_command,
            cwd=str(cwd),
            exit_code=0,
            stdout=f"Wrote {len(content)} bytes to {resolved}",
            stderr="",
            approved=True,
        ),
        announce=f"Added to history: {logged_command}",
    )
    return {
        "path": str(resolved),
        "bytes_written": len(content),
        "stdout": f"Wrote {len(content)} bytes to {resolved}",
        "planned_result": planned,
        "approved": approved,
    }
