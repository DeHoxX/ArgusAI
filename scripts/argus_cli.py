"""CLI wrapper for `argus` contributor scaffolding and contribution validation commands."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.contrib_cli import main

if __name__ == "__main__":
    main()
