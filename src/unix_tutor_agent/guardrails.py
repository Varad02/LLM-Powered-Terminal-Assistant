import json
from pathlib import Path


class GuardrailStore:
    def __init__(self, app_support_dir: Path, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.path = app_support_dir / "guardrails.json"
        self._ensure_file()

    def _default_data(self) -> dict:
        return {
            "blocked_paths": [],
            "soft_constraints": [
                "Do not reveal secrets in terminal output.",
                "Ask for confirmation before actions that modify files.",
            ],
        }

    def _ensure_file(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text(json.dumps(self._default_data(), indent=2))
            return

        # Best-effort repair if file is corrupt or missing keys.
        try:
            data = self._load_raw()
        except Exception:
            self.path.write_text(json.dumps(self._default_data(), indent=2))
            return

        changed = False
        if "blocked_paths" not in data or not isinstance(data["blocked_paths"], list):
            data["blocked_paths"] = []
            changed = True
        if "soft_constraints" not in data or not isinstance(data["soft_constraints"], list):
            data["soft_constraints"] = self._default_data()["soft_constraints"]
            changed = True

        if changed:
            self._save_raw(data)

    def _load_raw(self) -> dict:
        text = self.path.read_text().strip()
        if not text:
            return self._default_data()
        return json.loads(text)

    def _save_raw(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, indent=2))

    def blocked_paths(self) -> list[Path]:
        data = self._load_raw()
        paths: list[Path] = []
        for raw in data.get("blocked_paths", []):
            try:
                resolved = Path(raw).expanduser().resolve()
                paths.append(resolved)
            except Exception:
                continue
        return paths

    def blocked_paths_as_strings(self) -> list[str]:
        return [str(p) for p in self.blocked_paths()]

    def add_blocked_path(self, raw_path: str) -> tuple[bool, str]:
        if not raw_path.strip():
            return False, "Path is empty."

        resolved = Path(raw_path).expanduser().resolve()
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            return False, "Only paths inside the current workspace can be blocked."

        data = self._load_raw()
        current = set(data.get("blocked_paths", []))
        normalized = str(resolved)

        if normalized in current:
            return False, "Path is already blocked."

        data.setdefault("blocked_paths", []).append(normalized)
        data["blocked_paths"] = sorted(set(data["blocked_paths"]))
        self._save_raw(data)
        return True, f"Added hard guardrail: {normalized}"

    def remove_blocked_path(self, raw_path: str) -> tuple[bool, str]:
        normalized = str(Path(raw_path).expanduser().resolve())
        data = self._load_raw()
        current = data.get("blocked_paths", [])
        if normalized not in current:
            return False, "Path was not found in blocked paths."

        data["blocked_paths"] = [p for p in current if p != normalized]
        self._save_raw(data)
        return True, f"Removed hard guardrail: {normalized}"

    def soft_constraints(self) -> list[str]:
        data = self._load_raw()
        values = data.get("soft_constraints", [])
        return [str(v).strip() for v in values if str(v).strip()]

    def save_soft_constraints_from_text(self, multiline_text: str) -> None:
        lines = [line.strip() for line in multiline_text.splitlines() if line.strip()]
        data = self._load_raw()
        data["soft_constraints"] = lines
        self._save_raw(data)
