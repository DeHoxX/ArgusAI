"""Convenience wrapper invoking repo argus_cli from inside the Argus Skill bundle."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
CLI_SCRIPT = REPO_ROOT / "scripts" / "argus_cli.py"

if __name__ == "__main__":
    if not CLI_SCRIPT.exists():
        raise SystemExit(f"Argus repository CLI not found at {CLI_SCRIPT}; run inside the Argus workspace.")
    sys.argv[0] = str(CLI_SCRIPT)
    runpy.run_path(str(CLI_SCRIPT), run_name="__main__")
