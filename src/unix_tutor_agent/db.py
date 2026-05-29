import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class CommandRecord:
    command: str
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    approved: bool


class HistoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS command_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    command TEXT NOT NULL,
                    cwd TEXT NOT NULL,
                    exit_code INTEGER NOT NULL,
                    stdout TEXT NOT NULL,
                    stderr TEXT NOT NULL,
                    approved INTEGER NOT NULL
                )
                """
            )

    def log(self, record: CommandRecord) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO command_history (
                    timestamp_utc,
                    command,
                    cwd,
                    exit_code,
                    stdout,
                    stderr,
                    approved
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    record.command,
                    record.cwd,
                    record.exit_code,
                    record.stdout,
                    record.stderr,
                    1 if record.approved else 0,
                ),
            )

    def recent(self, limit: int = 10) -> list[dict]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT timestamp_utc, command, cwd, exit_code, approved
                FROM command_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()

        results: list[dict] = []
        for ts, command, cwd, exit_code, approved in rows:
            results.append(
                {
                    "timestamp_utc": ts,
                    "command": command,
                    "cwd": cwd,
                    "exit_code": exit_code,
                    "approved": bool(approved),
                }
            )
        return results
