import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    history_db_path: Path
    env_path: Path
    app_support_dir: Path


APP_NAME = "UnixAgent"


def _app_support_dir() -> Path:
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / APP_NAME
    return home / ".config" / APP_NAME


def _default_env_text(default_db_path: Path) -> str:
    return "\n".join(
        [
            "# UnixAgent local configuration",
            "# Uses Ollama local OpenAI-compatible endpoint by default.",
            "LLM_API_KEY=ollama",
            "LLM_BASE_URL=http://localhost:11434",
            "LLM_MODEL=qwen2.5:7b",
            "",
            f"HISTORY_DB_PATH={default_db_path}",
            "",
        ]
    )


def _migrate_legacy_default_model(env_path: Path, default_db_path: Path) -> None:
    if not env_path.exists():
        return

    text = env_path.read_text()
    legacy_models = {"LLM_MODEL=llama3.1:8b", "LLM_MODEL=codellama:7b"}
    if not any(line in text for line in legacy_models):
        return

    updated = text.replace("LLM_MODEL=llama3.1:8b", "LLM_MODEL=qwen2.5:7b")
    updated = updated.replace("LLM_MODEL=codellama:7b", "LLM_MODEL=qwen2.5:7b")

    if updated != text:
        env_path.write_text(updated)


def _ensure_app_support_env(app_support_dir: Path) -> Path:
    app_support_dir.mkdir(parents=True, exist_ok=True)
    env_path = app_support_dir / ".env"
    if not env_path.exists():
        default_db_path = app_support_dir / "agent_history.sqlite3"
        env_path.write_text(_default_env_text(default_db_path))
    else:
        default_db_path = app_support_dir / "agent_history.sqlite3"
        _migrate_legacy_default_model(env_path, default_db_path)
    return env_path


def _normalize_openai_base_url(raw_base_url: str) -> str:
    parsed = urlsplit(raw_base_url.rstrip("/"))
    path = parsed.path or ""

    if not path or path == "/":
        path = "/v1"
    elif not path.endswith("/v1"):
        path = path.rstrip("/") + "/v1"

    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def load_settings() -> Settings:
    app_support_dir = _app_support_dir()
    app_env_path = _ensure_app_support_env(app_support_dir)
    cwd_env_path = Path.cwd() / ".env"

    # App Support env is the packaged-app baseline. Local project .env can override during development.
    load_dotenv(dotenv_path=app_env_path, override=False)
    if cwd_env_path.exists():
        load_dotenv(dotenv_path=cwd_env_path, override=True)

    api_key = (
        os.getenv("LLM_API_KEY", "").strip()
        or os.getenv("TRITON_API_KEY", "").strip()
        or "ollama"
    )
    base_url = (
        os.getenv("LLM_BASE_URL", "").strip()
        or os.getenv("TRITON_BASE_URL", "").strip()
        or "http://localhost:11434"
    )
    model = (
        os.getenv("LLM_MODEL", "").strip()
        or os.getenv("TRITON_MODEL", "").strip()
        or "qwen2.5:7b"
    )
    db_default = str(app_support_dir / "agent_history.sqlite3")
    db_path = Path(os.getenv("HISTORY_DB_PATH", db_default)).expanduser().resolve()

    if not api_key:
        raise ValueError("Missing LLM_API_KEY or TRITON_API_KEY in environment.")

    if not base_url:
        raise ValueError("Missing LLM_BASE_URL or TRITON_BASE_URL in environment.")

    base_url = _normalize_openai_base_url(base_url)

    return Settings(
        api_key=api_key,
        base_url=base_url,
        model=model,
        history_db_path=db_path,
        env_path=cwd_env_path if cwd_env_path.exists() else app_env_path,
        app_support_dir=app_support_dir,
    )
