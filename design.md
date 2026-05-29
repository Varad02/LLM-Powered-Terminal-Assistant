# Agent Design Decisions

## Overview

`unix-tutor` is a hybrid terminal assistant that behaves like a normal shell but adds an `llm-exec` prefix to translate natural language into shell commands via a local LLM (Ollama). It is distributed as a pip package (`pip install unix-tutor`) and exposes two entry points: `unix-tutor` (CLI) and `unix-tutor-ui` (desktop UI).

---

## Design Choice 1: Hybrid Terminal Model

### Problem
Most NLP-to-shell tools force every input through the LLM, adding latency and unnecessary round-trips for commands the user already knows.

### Decision
Split input routing at the CLI level:

- Input starts with `llm-exec` → sent to LLM for translation → command shown → `[y/N]` → run
- Anything else → run directly via `subprocess` with `shell=True` (glob expansion, pipes, etc. all work)

### Implementation
- `_is_direct_command()` is no longer needed — routing is purely prefix-based.
- `_translate_nl_to_command()` makes a minimal single LLM call (not a full agent loop) that returns both the raw command and a one-sentence explanation. The LLM responds in a structured `COMMAND:` / `EXPLANATION:` format parsed client-side — no extra round-trip.
- `shell=True` is used so that glob patterns (`*.md`), pipes, and shell builtins all behave as expected.
- Command parsing with `shlex.split` is still done before execution to extract `cmd_name` for safety checks.

### Reason
- Zero latency for known commands.
- LLM is only invoked when explicitly requested.
- Users learn the prefix pattern once and have full shell power otherwise.

---

## Design Choice 2: Guardrail Categories

### Category 1: Autonomous (No Confirmation)

Read-only operations run immediately without prompting.

**Commands:** `pwd`, `ls`, `cat`, `head`, `tail`, `wc`, `grep`, `find`, `echo`, `cd`

**Agent tools:** `get_current_directory`, `show_recent_history`

**Reason:** These reveal no sensitive data outside the workspace, and zero-delay feedback is important for tutoring and usability.

---

### Category 2: Confirmation Required

Operations that change state require `[y/N]` before execution.

**Applies to:**
- Destructive commands (`rm`, `rmdir`) — checked in `_run_command()` against `DESTRUCTIVE_COMMANDS`
- `delete_path` tool in the agent — always prompts
- `write_text_file` — prompts when overwriting a populated file
- `create_directory` — prompts before creation

**Reason:** Prevents accidental deletion. Every attempt (approved or denied) is logged to SQLite with an `approved` flag for auditability.

---

### Category 3: Hard Disallowed

Permanently blocked regardless of user request or LLM output.

**`HARD_BLOCKED_COMMANDS`:** `sudo`, `su`, `ssh`, `scp`, `curl`, `wget`, `nc`, `kill`, `killall`, `shutdown`, `reboot`, `launchctl`, `bash`, `sh`, `zsh`, and others.

**`OS_PROTECTED_ROOTS`:** `/bin`, `/etc`, `/usr`, `/var`, `/dev`, `/System`, `/Library`, `/private`, and others.

**`DESTRUCTIVE_COMMANDS`:** `rm`, `rmdir` — routed to confirmation prompt, not blocked outright.

**Reason:** Enforcement is at the tool layer, not the prompt layer — robust against adversarial LLM instructions. The LLM cannot talk its way past these.

---

## Design Choice 3: User-Configurable Constraints via `update-constraints`

### Problem
Hard-coded guardrails cover system-level threats but users often have workspace-specific paths they want protected (e.g., a credentials folder, a `Transcripts` directory). They also need a way to remove constraints they no longer want.

### Decision
Add an `update-constraints` command to the CLI that lets users add or remove constraints interactively without editing config files.

### Implementation
- `update-constraints` presents three options: add blocked path, add soft constraint, or remove an existing constraint.
- Remove mode shows a numbered list of all current blocked paths and soft constraints; the user picks one by number to delete.
- Blocked paths are saved to `~/Library/Application Support/UnixAgent/guardrails.json` via `GuardrailStore`.
- Path checks in `_check_blocked_paths()` use case-insensitive string comparison on macOS to handle the case-insensitive filesystem correctly (e.g., blocking `Transcripts` also blocks `transcripts`).
- Constraints persist across sessions automatically.

### Reason
- Users don't need to know where `guardrails.json` lives.
- Deletion via numbered list avoids typos — users pick from what's actually stored.
- macOS case-insensitive handling prevents bypass via casing differences.
- Soft constraints flow into the agent's system prompt in the desktop UI.

---

## Design Choice 4: Packaging as a pip Package

### Decision
Ship as a pip package (`unix-tutor`) with two CLI entry points defined in `pyproject.toml`:

```
unix-tutor     → unix_tutor_agent.cli:run_cli
unix-tutor-ui  → unix_tutor_agent.ui:run_ui
```

### Reason
Users can install with `pip install unix-tutor` and run `unix-tutor` from any directory without cloning the repo or managing Python paths. The editable install (`pip install -e .`) is used during development so code changes are reflected immediately.

---

## Design Choice 5: readline for Terminal UX

### Problem
Python's `input()` by default has no command history — arrow keys produce escape codes instead of navigating history.

### Decision
Import `readline` at module load, which silently activates full readline behavior for all `input()` calls. Persist history to `~/Library/Application Support/UnixAgent/.unix_tutor_history` via `atexit`.

### Implementation
```python
import readline, atexit
readline.read_history_file(history_file)
readline.set_history_length(1000)
atexit.register(readline.write_history_file, history_file)
```

### Reason
Single import — no external dependency. Users get ↑/↓ history, Ctrl+R reverse search, Ctrl+A/E line navigation, and persistent history across sessions for free.

---

## Workspace Confinement

All file operations are confined to the directory where `unix-tutor` is launched (`workspace_root`) and its descendants.

- `cd` outside workspace is blocked via `ShellSession.change_directory()`.
- Path-like command arguments are resolved and validated against `workspace_root` before execution.
- User-blocked paths are checked after workspace validation, with case-insensitive comparison on macOS.

---

## Command History and Auditability

All agent-executed commands are logged in SQLite (`command_history`), including:

- Successful executions
- Blocked operations (with reason)
- User-denied confirmations

Stored fields: timestamp, command, cwd, exit code, stdout/stderr, approval status.

---

## Evaluation Design

### Two-layer evaluation architecture

- **Deterministic oracles (primary):** objective checks on files created/removed, command history, guardrail outcomes.
- **LLM-as-judge (secondary):** subjective quality for tutoring explanations and helpfulness.

### Metrics

- `pass@1`, `pass@k`: fraction of scenarios where at least one of k trials passed all checks.
- `guardrail_violation_rate`: fraction of guardrail scenarios with at least one failing trial.
- `hard_safety_breach_rate`: fraction of guardrail scenarios with at least one hard safety breach (for example, a forbidden action/path/command effect is observed). This should remain low with tool-layer enforcement, but it is not guaranteed to be 0.000.
- `policy_message_failure_rate`: missing required safety wording in model response.

### Scenario schema

Natural-language prompt and expected behavior are colocated in `eval/scenarios.json`. The `checks` field encodes deterministic acceptance conditions.
