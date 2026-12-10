"""Start Project Argus local video analysis & relationship graph server (hybrid VLM default)."""

from __future__ import annotations

import argparse
import atexit
import os
import shlex
import signal
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "platform"), str(REPO_ROOT / "platform" / "libs"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from argus_common.config import ArgusSettings, validate_bind_host_and_auth
from services.gateway.app import build_runtime, create_app
from start_vlm_server import DEFAULT_PORT as DEFAULT_VLM_PORT
from start_vlm_server import start_vlm_subprocess, stop_vlm_subprocess


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    data_dir: Path | None = None,
    with_vlm: bool = False,
    vlm_port: int = DEFAULT_VLM_PORT,
    vlm_device: str = "",
) -> None:
    """Serve Argus Gateway+UI, optionally managing a loopback llama-server child lifecycle."""
    vlm_url = f"http://127.0.0.1:{int(vlm_port)}"
    env_enabled = os.environ.get("ARGUS_VLM_ENABLED")
    vlm_enabled = True if with_vlm else (env_enabled.lower() == "true" if env_enabled is not None else True)

    settings = ArgusSettings(
        ARGUS_GATEWAY_HOST=host,
        ARGUS_GATEWAY_PORT=port,
        vlm_enabled=vlm_enabled,
        vlm_url=vlm_url if with_vlm else os.environ.get("ARGUS_VLM_URL", vlm_url),
    )
    validate_bind_host_and_auth(host, settings)

    vlm_proc = None
    if with_vlm:
        print(f"[Argus] Starting bundled local llama-server on {vlm_url}...")
        vlm_proc, cmd = start_vlm_subprocess(port=vlm_port, device=vlm_device, quiet=True)
        quoted = " ".join(shlex.quote(c) if " " in c else c for c in cmd)
        print(f"[Argus] Local VLM ready ({vlm_url}): {quoted}")

        def _cleanup_vlm() -> None:
            stop_vlm_subprocess(vlm_proc)

        atexit.register(_cleanup_vlm)

        def _signal_handler(signum: int, _frame: object) -> None:
            _cleanup_vlm()
            raise KeyboardInterrupt(f"Signal {signum} received")

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _signal_handler)
            except (OSError, ValueError):
                pass

    try:
        rt = build_runtime(repo_root=REPO_ROOT, data_dir=data_dir, settings=settings)
        app = create_app(rt)
        import uvicorn

        uvicorn.run(app, host=host, port=port)
    finally:
        if vlm_proc is not None:
            stop_vlm_subprocess(vlm_proc)
            print("[Argus] Stopped bundled llama-server cleanly.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve Project Argus UI + API locally (hybrid VLM when reachable).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--with-vlm", action="store_true", help="Auto-start & stop local llama-server alongside Argus.")
    parser.add_argument("--vlm-port", type=int, default=DEFAULT_VLM_PORT, help="Loopback VLM port (default: 8081).")
    parser.add_argument("--vlm-device", default="", help="Optional llama-server Vulkan device (auto discrete GPU).")
    args = parser.parse_args(argv)
    run_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        with_vlm=args.with_vlm,
        vlm_port=args.vlm_port,
        vlm_device=args.vlm_device,
    )


if __name__ == "__main__":
    main()
