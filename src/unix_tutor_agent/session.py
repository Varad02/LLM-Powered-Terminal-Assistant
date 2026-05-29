from pathlib import Path


class ShellSession:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.cwd = self.workspace_root

    def _is_within_workspace(self, target: Path) -> bool:
        try:
            target.relative_to(self.workspace_root)
            return True
        except ValueError:
            return False

    def change_directory(self, target: str) -> tuple[bool, str]:
        requested = Path(target.strip() or "~").expanduser()

        if not requested.is_absolute():
            requested = (self.cwd / requested).resolve()
        else:
            requested = requested.resolve()

        if not requested.exists():
            return False, f"cd: no such file or directory: {target}"

        if not requested.is_dir():
            return False, f"cd: not a directory: {target}"

        if not self._is_within_workspace(requested):
            return (
                False,
                "cd blocked: target directory is outside the workspace root.",
            )

        self.cwd = requested
        return True, f"Current directory: {self.cwd}"
