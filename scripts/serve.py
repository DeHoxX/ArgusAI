"""Start Project Argus local video analysis & relationship graph server (analysis-only default)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.config import ArgusSettings, validate_bind_host_and_auth
from services.gateway.app import build_runtime, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Project Argus UI + API locally (analysis-only default).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = ArgusSettings(ARGUS_GATEWAY_HOST=args.host, ARGUS_GATEWAY_PORT=args.port, ARGUS_LEGACY_AGENT_MODE=False)
    validate_bind_host_and_auth(args.host, settings)
    rt = build_runtime(repo_root=REPO_ROOT, data_dir=args.data_dir, settings=settings)
    app = create_app(rt)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
