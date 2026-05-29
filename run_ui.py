from pathlib import Path
import sys

sys.path.insert(0, str((Path(__file__).parent / "src").resolve()))

from unix_tutor_agent.ui import run_ui


if __name__ == "__main__":
    run_ui()
