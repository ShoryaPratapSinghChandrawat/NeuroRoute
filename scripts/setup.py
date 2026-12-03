"""Cross-platform setup script for NeuroRoute.

Creates a virtual environment, installs pinned dependencies from requirements.txt,
and copies .env.example to .env if .env does not exist.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_DIR = ROOT / ".venv"
REQ_FILE = ROOT / "requirements.txt"
ENV_EXAMPLE = ROOT / ".env.example"
ENV_FILE = ROOT / ".env"


def venv_python() -> Path:
    """Return the path to the Python executable inside .venv."""
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def main() -> int:
    """Create .venv, install requirements.txt, and initialize .env."""
    if not VENV_DIR.exists():
        print(f"Creating virtual environment at {VENV_DIR}...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    else:
        print(f"Virtual environment already exists at {VENV_DIR}.")

    py = venv_python()
    print("Upgrading pip...")
    subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"], check=True)

    print(f"Installing dependencies from {REQ_FILE}...")
    subprocess.run([str(py), "-m", "pip", "install", "-r", str(REQ_FILE)], check=True)

    if not ENV_FILE.exists() and ENV_EXAMPLE.exists():
        shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
        print(f"Created {ENV_FILE} from {ENV_EXAMPLE}.")
    elif ENV_FILE.exists():
        print(f"{ENV_FILE} already exists; leaving untouched.")

    print("NeuroRoute setup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
