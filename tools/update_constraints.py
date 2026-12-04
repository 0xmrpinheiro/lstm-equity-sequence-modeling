"""Write constraints.txt: the exact package versions that requirements.txt installs today.

Run it with the Python version you want to pin for, then run the tests with
    python -m pip install -r requirements.txt -c constraints.txt
on every supported Python version before you commit the new file:
    python tools/update_constraints.py
"""

import platform
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = """\
# Exact versions that passed the tests, so that every install gets the same packages.
# Use: python -m pip install -r requirements.txt -c constraints.txt
# Made by tools/update_constraints.py with Python {python} on {system}. Do not edit by hand.
"""


def main():
    with tempfile.TemporaryDirectory() as folder:
        venv.create(folder, with_pip=True)
        windows = sys.platform == "win32"
        python = str(Path(folder) / ("Scripts/python.exe" if windows else "bin/python"))
        pip = [python, "-m", "pip", "--disable-pip-version-check"]
        subprocess.run([*pip, "install", "--quiet", "-r", str(ROOT / "requirements.txt")], check=True)
        frozen = subprocess.run([*pip, "freeze"], check=True, capture_output=True, text=True).stdout
    lines = sorted((line for line in frozen.splitlines() if line.strip()), key=str.lower)
    header = HEADER.format(python=platform.python_version(), system=platform.system())
    (ROOT / "constraints.txt").write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} pinned packages to constraints.txt")


if __name__ == "__main__":
    main()
