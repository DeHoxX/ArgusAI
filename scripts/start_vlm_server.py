"""Helper to locate, configure, and run local SmolVLM2-500M llama-server on loopback."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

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
            direct = winget_root.glob("ggml.llamacpp*/**/llama-server.exe")
            for m in direct:
                if m.is_file():
                    return m.resolve()
            for m in winget_root.rglob("llama-server.exe"):
                if m.is_file():
                    return m.resolve()
    return None


def find_cached_smolvlm_files() -> tuple[Path | None, Path | None]:
    """Return cached local (model_gguf, mmproj_gguf) paths if already in HuggingFace cache."""
    hub_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--ggml-org--SmolVLM2-500M-Video-Instruct-GGUF"
        / "snapshots"
    )
    if not hub_dir.exists():
        return None, None
    for snap in sorted(hub_dir.iterdir(), reverse=True):
        if not snap.is_dir():
            continue
        model = snap / "SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
        mmproj = snap / "mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
        if model.is_file() and mmproj.is_file():
            return model, mmproj
    return None, None


def select_preferred_vulkan_device(exe_path: Path) -> str:
    """Prefer discrete GPU (NVIDIA/AMD) over Intel integrated graphics via --list-devices."""
    try:
        res = subprocess.run(
            [str(exe_path), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = f"{res.stdout}\n{res.stderr}"
    except (OSError, subprocess.SubprocessError):
        return ""

    vulkan_devs: list[tuple[str, str]] = []
    for raw in out.splitlines():
        line = raw.strip()
        if ":" not in line or not line.lower().startswith("vulkan"):
            continue
        dev_id, desc = line.split(":", 1)
        vulkan_devs.append((dev_id.strip(), desc.strip()))

    for dev_id, desc in vulkan_devs:
        low = desc.lower()
        if any(tok in low for tok in ("nvidia", "geforce", "gtx", "rtx", "radeon", "amd")):
            return dev_id
    return vulkan_devs[0][0] if vulkan_devs else ""


def build_launch_command(
    exe_path: Path,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    port: int = DEFAULT_PORT,
    gpu_layers: int = 99,
    device: str = "",
    ctx_size: int = 2048,
    prefer_cached: bool = True,
) -> list[str]:
    """Build loopback llama-server CLI command, preferring cached local GGUF+mmproj when present."""
    model_path, mmproj_path = find_cached_smolvlm_files() if prefer_cached else (None, None)
    cmd = [str(exe_path)]
    if model_path and mmproj_path:
        cmd.extend(["-m", str(model_path), "--mmproj", str(mmproj_path)])
    else:
        cmd.extend(["-hf", hf_repo])

    cmd.extend([
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(gpu_layers),
        "--ctx-size",
        str(ctx_size),
    ])
    chosen_dev = device.strip() or select_preferred_vulkan_device(exe_path)
    if chosen_dev:
        cmd.extend(["--device", chosen_dev])
    return cmd


def start_vlm_subprocess(
    *,
    port: int = DEFAULT_PORT,
    hf_repo: str = DEFAULT_HF_REPO,
    gpu_layers: int = 99,
    device: str = "",
    ctx_size: int = 2048,
    wait_ready_sec: float = 60.0,
    quiet: bool = True,
) -> tuple[subprocess.Popen[Any], list[str]]:
    """Launch llama-server on loopback, wait until /health returns 200, and return (Popen, cmd)."""
    exe = find_llama_server_exe()
    if exe is None:
        raise FileNotFoundError(
            "Could not locate llama-server.exe. Install via winget (`winget install ggml.llamacpp`) "
            "or set ARGUS_LLAMA_SERVER_EXE."
        )
    cmd = build_launch_command(
        exe,
        hf_repo=hf_repo,
        port=port,
        gpu_layers=gpu_layers,
        device=device,
        ctx_size=ctx_size,
    )
    stdio_target = subprocess.DEVNULL if quiet else None
    proc = subprocess.Popen(cmd, stdout=stdio_target, stderr=stdio_target)
    health_url = f"http://127.0.0.1:{int(port)}/health"
    deadline = time.perf_counter() + float(wait_ready_sec)
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            resp = httpx.get(health_url, timeout=1.5)
            if resp.status_code == 200:
                return proc, cmd
        except (httpx.HTTPError, OSError):
            pass
        time.sleep(0.4)

    stop_vlm_subprocess(proc)
    raise TimeoutError(f"llama-server did not pass /health within {wait_ready_sec:.0f}s")


def stop_vlm_subprocess(proc: subprocess.Popen[Any] | None) -> None:
    """Cleanly terminate an owned llama-server child process without hanging."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
            proc.wait(timeout=3)
        except (OSError, subprocess.SubprocessError):
            pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start local SmolVLM2-500M llama-server on loopback.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Loopback TCP port (default: 8081)")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HuggingFace GGUF repo ID")
    parser.add_argument("--ngl", type=int, default=99, help="GPU offload layers (-ngl 99 uses Vulkan GPU)")
    parser.add_argument("--device", default="", help="Optional backend device (auto-prefers discrete GPU)")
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
