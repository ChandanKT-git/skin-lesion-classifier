"""Launch the Streamlit dashboard."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    app = Path(__file__).resolve().parents[1] / "src" / "skin_lesion" / "app" / "streamlit_app.py"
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
