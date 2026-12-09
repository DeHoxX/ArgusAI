"""User-invoked helper to locate llama-server and launch SmolVLM2-500M locally on loopback."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_HF_REPO = "ggml-org/SmolVLM2-500M-Video-Instruct-GGUF"
DEFAULT_PORT = 8081


def find_llama_server_exe(env_override: str | None = None) -> Path | None:
    """Locate llama-server executable cleanly across env var, PATH, and Windows WinGet Packages."""
    cand = (env_override or os.environ.get("ARGUS_LLAMA_SERVER_EXE", "")).strip()
    if cand:
        p = Path(cand).expanduser()
        if p.is_file():
            return p.resolve()

    for name in ("llama-server.exe", "llama-server"):
        hit = shutil.which(name)
        if hit:
            return Path(hit).resolve()

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_root.exists():
            # Prefer ggml.llamacpp folder explicitly before broader scan
            direct = winget_root.glob("ggml.llamacpp*/**/llama-server.exe")
            for m in direct:
                if m.is_file():
                    return m.resolve()
            for m in winget_root.rglob("llama-server.exe"):
                if m.is_file():
                    return m.resolve()
    return None


def build_launch_command(
    exe_path: Path,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    port: int = DEFAULT_PORT,
    gpu_layers: int = 99,
    device: str = "",
    ctx_size: int = 2048,
) -> list[str]:
    """Build exact loopback llama-server CLI command without auto-starting inside Argus."""
    cmd = [
        str(exe_path),
        "-hf",
        hf_repo,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(gpu_layers),
        "--ctx-size",
        str(ctx_size),
    ]
    if device.strip():
        cmd.extend(["--device", device.strip()])
    return cmd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start optional local SmolVLM2-500M llama-server on loopback.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Loopback TCP port (default: 8081)")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HuggingFace GGUF repo ID")
    parser.add_argument("--ngl", type=int, default=99, help="GPU offload layers (-ngl 99 uses Vulkan GPU if available)")
    parser.add_argument("--device", default="", help="Optional explicit backend device (e.g. Vulkan1 or none)")
    parser.add_argument("--ctx-size", type=int, default=2048, help="Context size (default: 2048)")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved executable and command without launching")
    args = parser.parse_args(argv)

    exe = find_llama_server_exe()
    if exe is None:
        print(
            "ERROR: Could not locate llama-server.exe.\n"
            "Install via winget (`winget install ggml.llamacpp`) or set ARGUS_LLAMA_SERVER_EXE.",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = build_launch_command(
        exe,
        hf_repo=args.hf_repo,
        port=args.port,
        gpu_layers=args.ngl,
        device=args.device,
        ctx_size=args.ctx_size,
    )
    quoted = " ".join(shlex.quote(c) if " " in c else c for c in cmd)
    print(f"Resolved executable: {exe}")
    print(f"Launch command:      {quoted}")
    if args.dry_run:
        return

    print(f"Starting llama-server on http://127.0.0.1:{args.port} (press Ctrl+C to stop)...")
    try:
        proc = subprocess.run(cmd, check=False)
        sys.exit(proc.returncode)
    except KeyboardInterrupt:
        print("\nStopped llama-server.")


if __name__ == "__main__":
    main()
