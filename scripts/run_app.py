"""Launch the Streamlit dashboard."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from skin_lesion.config.env import load_env_file

    load_env_file(root / ".env")
    app = root / "src" / "skin_lesion" / "app" / "streamlit_app.py"
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),
            "--client.showSidebarNavigation",
            "false",
        ]
    )


if __name__ == "__main__":
    main()
