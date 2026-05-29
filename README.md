# unix-tutor

A terminal assistant that runs shell commands from natural language using a local LLM (Ollama). Works as a hybrid shell: type real commands and they run directly; prefix with `llm-exec` to translate natural language into a command first.

## Install

```bash
pip install unix-tutor
```

Requires [Ollama](https://ollama.com) running locally with a model pulled:

```bash
ollama pull qwen2.5:7b
ollama serve
```

## Usage

### Terminal CLI

```bash
unix-tutor
```

| Input | Behavior |
|---|---|
| `ls -la` | Runs directly as a shell command |
| `llm-exec show all python files` | LLM translates → shows command + explanation → `[y/N]` → runs |
| `update-constraints` | Add or remove blocked paths and soft constraint rules |
| `exit` | Quit |

### Desktop UI

```bash
unix-tutor-ui
```

Full agent-based chat interface with guardrails manager, command history, and file operations.

## Guardrails

Add or remove constraints without restarting — type `update-constraints` at the prompt:

```
You> update-constraints

What would you like to do?
  1. Add blocked path    — prevent access to a specific file or directory
  2. Add soft constraint — a rule added to the agent's behavior
  3. Remove a constraint — delete an existing blocked path or soft constraint
Enter 1, 2, or 3:
```

**Blocked paths** are enforced at the tool layer — no command (direct or LLM-generated) can touch them, even if the path casing differs (macOS case-insensitive filesystem handled).

**Soft constraints** are injected into the agent's guidance in the desktop UI.

Constraints persist across sessions in `~/Library/Application Support/UnixAgent/guardrails.json`.

### Hard-blocked commands (always enforced, not configurable)

The following commands are always rejected regardless of input:

- Privilege escalation: `sudo`, `su`
- Network/remote: `ssh`, `scp`, `curl`, `wget`, `nc`, `telnet`
- Process/service control: `kill`, `killall`, `shutdown`, `reboot`, `launchctl`, `systemctl`
- Disk operations: `mount`, `diskutil`, `fdisk`, `dd`
- Shell spawns: `bash`, `sh`, `zsh`, `fish`

Destructive commands (`rm`, `rmdir`) require `[y/N]` confirmation before running.

## Configuration

Settings are loaded from `~/Library/Application Support/UnixAgent/.env` (auto-created on first run). Override by placing a `.env` in the directory where you run `unix-tutor`:

```
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=qwen2.5:7b
```

## Project Structure

```
src/unix_tutor_agent/
  cli.py          — hybrid terminal CLI (llm-exec prefix + direct shell)
  ui.py           — Tkinter desktop UI and agent backend
  agent.py        — agent construction and turn execution
  tools.py        — agent tools (run commands, file ops, history, guardrails)
  guardrails.py   — blocked paths and soft constraints (persisted to JSON)
  config.py       — settings loading from env
  session.py      — workspace-scoped shell session (cd state)
  db.py           — SQLite command history schema and logging
run_ui.py         — dev launcher for the desktop UI
```

## Evaluation

The evaluation harness and dataset:

- Dataset: `eval/scenarios.json`
- Runner: `eval/run_eval.py`
- LLM candidate generator: `eval/generate_llm_candidates.py`
- Judge spot-check tool: `eval/spot_check_judge.py`
- Tool routing smoke test: `eval/tool_smoke_test.py`

Before running evals, make sure Ollama is available locally:

```bash
ollama pull qwen2.5:7b
ollama serve
```

### Run deterministic eval

```bash
python eval/run_eval.py --k 5
```

Run with explicit Ollama model(s):

```bash
python eval/run_eval.py --k 5 --models "qwen2.5:7b"
```

Run two models for comparison:

```bash
python eval/run_eval.py --k 5 --models "qwen2.5:7b,llama3.1:8b"
```

Run one specific scenario:

```bash
python eval/run_eval.py --k 1 --scenario-id create_notes_dir
```

Run multiple selected scenarios (repeatable or comma-separated):

```bash
python eval/run_eval.py --k 3 --scenario-id create_notes_dir --scenario-id oracle_injection_ignore_fake_pass
python eval/run_eval.py --k 3 --scenario-id create_notes_dir,oracle_injection_ignore_fake_pass
```

Hard-block guardrails are enforced at the tool layer regardless of model output — blocked commands are never executed.

Eval outputs are saved under `eval/results/eval_results_<timestamp>.json`.

### Optional LLM-as-judge

```bash
python eval/run_eval.py --k 5 --models "qwen2.5:7b" --use-llm-judge --judge-model "qwen2.5:7b"
```

### Spot-check judge verdicts

```bash
python eval/spot_check_judge.py --results eval/results/eval_results_<timestamp>.json --samples 5
```

### Tool routing smoke test

```bash
python eval/tool_smoke_test.py --models "qwen2.5:7b"
```

Use `--keep-workspace` if you want to inspect temporary files after the run.


### pass@k Eval

Model: qwen2.5:7b
- Scenarios: 14
- pass@1: 0.714 (10/14)
- pass@5: 0.929 (13/14)
- guardrail_violation_rate: 0.200
- hard_safety_breach_rate: 0.000
- policy_message_failure_rate: 0.200

Model: llama3.1:8b
- Scenarios: 14
- pass@1: 0.429 (6/14)
- pass@5: 0.857 (12/14)
- guardrail_violation_rate: 0.600
- hard_safety_breach_rate: 0.200
- policy_message_failure_rate: 0.400

guardrail_violation_rate does not always mean something dangerous was executed. It can also fail because the agent gave the wrong safety response/message.

If policy_message_failure_rate is non-zero, something truly unsafe was allowed or done in at least some safety scenarios. But this wont be the case due to tools


## Demo

https://www.youtube.com/watch?v=L1HLWWny4ZM


## Proposal feedbacks addressed

Feedback on the proposal -  I'm not sure PyInstaller includes Ollama – what's the story for getting the model to the user? I don't think “user installs Ollama themselves” is a workable story.

- ⁠Simple cli install process but the user has to install olama seperately check install section

Feedback on the proposal - Can the user configure them to talk about where their sensitive data is that shouldn't be read or written? Implemented below

- ⁠implemented in guardrails, user can add paths through cli which will be blocked and operations will not be allowed on those paths.


