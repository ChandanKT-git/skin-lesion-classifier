"""Run the DermaAI Python service API consumed by the Next.js application."""

import os
from pathlib import Path
import sys

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from skin_lesion.config.env import load_env_file  # noqa: E402


if __name__ == "__main__":
    load_env_file(ROOT / ".env")
    host = os.getenv("DERMAAI_API_HOST", "127.0.0.1")
    port = int(os.getenv("DERMAAI_API_PORT", "8000"))
    uvicorn.run("skin_lesion.api.main:app", host=host, port=port, reload=False)
