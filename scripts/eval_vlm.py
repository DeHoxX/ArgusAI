"""Honest local VLM evaluation across control images and tune / held_out real clips.

Uses real llama-server (SmolVLM2-500M-Video-Instruct Q8_0) via loopback HTTP only.
Respects evals/real_clips_split.yaml (never tunes prompts/thresholds on held_out).
All reported agreement numbers are INDICATIVE only on a small convenience set.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import ctypes.wintypes
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for rel in ("platform/libs", "platform", "scripts"):
    p = str(REPO_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from argus_common.schemas import FeedConfig, SiteConfig
from argus_common.storage import LocalObjectStore
from services.inference_worker.crop_relabeler import _blur_faces_in_crop
from services.inference_worker.vlm_client import (
    DEFAULT_VLM_PROMPTS_PATH,
    LocalLlamaVlmClient,
    load_vlm_prompts,
    sanitize_and_guard_vlm_output,
)
from services.inference_worker.worker import InferencePipelineWorker
from services.ingest.pipeline import ClipRingBuffer, read_video_samples
from start_vlm_server import DEFAULT_HF_REPO, build_launch_command, find_llama_server_exe

SPLIT_YAML = REPO_ROOT / "evals" / "real_clips_split.yaml"
REAL_CLIPS_DIR = REPO_ROOT / "evals" / "real_clips"
DEFAULT_JSON_OUT = REPO_ROOT / "evals" / "vlm_eval_report.json"
DEFAULT_HTML_OUT = REPO_ROOT / "evals" / "vlm_review_sheet.html"
VIDEO_EXTS = {".mp4", ".avi", ".webm", ".mkv", ".mov"}

# Documented synonym sets defined upfront before reading held_out outputs.
AGREEMENT_SYNONYMS: dict[str, set[str]] = {
    "person": {
        "person", "people", "man", "woman", "pedestrian", "worker",
        "player", "student", "human", "individual", "figure", "boy", "girl", "someone",
    },
    "car": {"car", "sedan", "suv", "vehicle", "automobile", "coupe", "hatchback", "van"},
    "truck": {"truck", "van", "lorry", "pickup", "semi", "vehicle", "delivery"},
    "bus": {"bus", "coach", "shuttle", "transit", "vehicle"},
    "motorcycle": {"motorcycle", "motorbike", "scooter", "bike"},
    "bicycle": {"bicycle", "bike", "cyclist"},
    "chair": {"chair", "seat", "armchair", "stool", "bench", "sofa", "couch"},
    "suitcase": {"suitcase", "luggage", "bag", "box", "package", "crate", "carton"},
    "cardboard box": {"box", "cardboard", "carton", "package", "crate", "container", "pallet"},
    "bottle": {"bottle", "flask", "container", "jar", "drink"},
    "laptop": {"laptop", "computer", "notebook", "screen", "monitor"},
    "sports ball": {"ball", "basketball", "soccer", "football", "volleyball"},
    "potted plant": {"plant", "tree", "bush", "foliage", "leaves"},
    "handbag": {"bag", "handbag", "purse", "backpack", "tote"},
    "backpack": {"backpack", "bag", "pack", "rucksack"},
}


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_process_rss_mb(pid: int) -> tuple[float, float]:
    """Return (working_set_mb, peak_working_set_mb) via Win32 GetProcessMemoryInfo."""
    if sys.platform != "win32" or pid <= 0:
        return 0.0, 0.0
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
    if not handle:
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return 0.0, 0.0
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return (
                round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1),
                round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 1),
            )
    finally:
        k32.CloseHandle(handle)
    return 0.0, 0.0


def _encode_thumb_b64(img_bgr: np.ndarray, max_dim: int = 160) -> str:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w, 1))
    resized = cv2.resize(img_bgr, (max(8, int(w * scale)), max(8, int(h * scale)))) if scale < 1.0 else img_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _crop_matches_label(detector_label: str, vlm_text: str) -> tuple[bool, list[str]]:
    """Transparent lexical agreement rule between system label and VLM short answer."""
    clean_lbl = re.sub(r"-\d+$", "", detector_label.strip().lower()).replace("_", " ")
    tokens = set(re.findall(r"[a-z]+", vlm_text.lower()))
    synonyms = AGREEMENT_SYNONYMS.get(clean_lbl, set(re.findall(r"[a-z]+", clean_lbl)))
    hits = sorted(tokens & synonyms)
    return bool(hits), hits


def _find_cached_smolvlm_files() -> tuple[Path | None, Path | None]:
    """Locate cached SmolVLM2 GGUF & mmproj files if already downloaded in HuggingFace cache."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--ggml-org--SmolVLM2-500M-Video-Instruct-GGUF" / "snapshots"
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


def _start_local_llama_server(port: int) -> subprocess.Popen[bytes]:
    exe = find_llama_server_exe()
    if exe is None:
        raise RuntimeError("llama-server.exe not found via env, PATH, or WinGet")
    model_path, mmproj_path = _find_cached_smolvlm_files()
    if model_path and mmproj_path:
        cmd = [
            str(exe),
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "99",
            "--device",
            "Vulkan1",
            "--ctx-size",
            "2048",
        ]
    else:
        cmd = build_launch_command(exe, hf_repo=DEFAULT_HF_REPO, port=port, gpu_layers=99, device="Vulkan1")

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = LocalLlamaVlmClient(f"http://127.0.0.1:{port}", health_timeout_sec=1.5)
    deadline = time.perf_counter() + 45.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out = (proc.stdout.read() or b"").decode("utf-8", errors="replace") if proc.stdout else ""
            raise RuntimeError(f"llama-server exited early ({proc.returncode}): {out[-600:]}")
        h = client.probe_health(enabled=True)
        if h.reachable:
            return proc
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("llama-server did not pass /health within 45s")


def _load_splits() -> list[dict[str, Any]]:
    doc = yaml.safe_load(SPLIT_YAML.read_text(encoding="utf-8")) or {}
    tune = doc.get("clips", {}).get("tune", [])
    held = doc.get("clips", {}).get("held_out", [])
    by_name = {p.name: p for p in REAL_CLIPS_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for split_name, names in (("tune", tune), ("held_out", held)):
        for n in names:
            if n in by_name and n not in seen:
                rows.append({"filename": n, "split": split_name, "path": by_name[n]})
                seen.add(n)
    for n in sorted(by_name):
        if n not in seen:
            rows.append({"filename": n, "split": "held_out", "path": by_name[n]})
    return rows


def _sample_budgeted(clip_path: Path, target_fps: float = 10.0, feed_id: str = "eval-vlm") -> list[Any]:
    cap = cv2.VideoCapture(str(clip_path))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0) if cap.isOpened() else 10.0
    native_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
    if cap.isOpened():
        cap.release()
    eff_fps = max(float(target_fps), 1.0)
    if native_fps > 0 and native_frames > 0:
        dur = native_frames / native_fps
        if dur > 0 and dur * eff_fps > 180:
            eff_fps = max(1.0, round(180.0 / dur, 2))
    return read_video_samples(
        video_path=clip_path,
        site_id="eval-site",
        feed_id=feed_id,
        target_fps=eff_fps,
        use_motion_gate=False,
    )


def _write_review_html(out_path: Path, report: dict[str, Any]) -> None:
    controls_html = ""
    for c in report.get("controls", []):
        img_tag = f'<img src="data:image/jpeg;base64,{c["thumb_b64"]}" width="120" />' if c.get("thumb_b64") else ""
        controls_html += (
            f"<tr><td>{html.escape(c['name'])}</td><td>{img_tag}</td>"
            f"<td>{html.escape(c['prompt_id'])}</td>"
            f"<td><code>{html.escape(c['raw_text'])}</code></td>"
            f"<td><strong>{html.escape(c['sanitized_text'] or ('[REJECTED: ' + c['reject_reason'] + ']'))}</strong></td>"
            f"<td>{c['latency_ms']} ms</td></tr>"
        )

    crops_html = ""
    for r in report.get("crop_reviews", []):
        cls_badge = "#15803d" if r["agreed"] else "#b91c1c"
        img_tag = f'<img src="data:image/jpeg;base64,{r["thumb_b64"]}" width="96" />' if r.get("thumb_b64") else ""
        crops_html += (
            f"<tr><td>{html.escape(r['split'])}</td><td>{html.escape(r['clip'])}</td><td>{img_tag}</td>"
            f"<td><code>{html.escape(r['detector_label'])}</code><br/><small>{html.escape(r['detector_class'])}</small></td>"
            f"<td>{html.escape(r['sanitized_text'] or '[REJECTED]')}</td>"
            f"<td style='color:{cls_badge};font-weight:bold'>{'AGREE' if r['agreed'] else 'DISAGREE'} ({html.escape(', '.join(r['hits']) or 'none')})</td>"
            f"<td>{r['latency_ms']} ms</td></tr>"
        )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Argus v0.8.0 Local VLM Evaluation Sheet</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;background:#f8fafc;color:#0f172a}}
table{{border-collapse:collapse;width:100%;background:#fff;margin-bottom:24px}}
th,td{{border:1px solid #cbd5e1;padding:8px;text-align:left;vertical-align:top;font-size:13px}}
th{{background:#e2e8f0}}</style></head>
<body>
<h1>Argus v0.8.0 Honest VLM Review Sheet (Indicative Only)</h1>
<p>Generated: {html.escape(report['generated_at'])} · Model: SmolVLM2-500M-Video-Instruct (GGUF Q8_0) via local llama-server</p>
<h2>Control Tests (Blank Gray &amp; Heavily Blurred Crop)</h2>
<table><tr><th>Control</th><th>Image</th><th>Prompt</th><th>Raw Text</th><th>Guarded Text</th><th>Latency</th></tr>{controls_html}</table>
<h2>Crop Agreement vs Detector/SigLIP Label (Tune + Held-Out)</h2>
<table><tr><th>Split</th><th>Clip</th><th>Face-Blurred Crop</th><th>System Label</th><th>VLM Answer (&lt;=8 words)</th><th>Agreement</th><th>Latency</th></tr>{crops_html}</table>
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--html-out", type=Path, default=DEFAULT_HTML_OUT)
    args = parser.parse_args()

    splits = _load_splits()
    if not splits:
        raise RuntimeError(f"No real clips found under {REAL_CLIPS_DIR}")

    prompts = load_vlm_prompts(DEFAULT_VLM_PROMPTS_PATH)
    proc = _start_local_llama_server(args.port)
    vlm_url = f"http://127.0.0.1:{args.port}"
    client = LocalLlamaVlmClient(vlm_url, request_timeout_sec=30.0)
    argus_pid = os.getpid()
    peak_llama_rss = 0.0
    peak_argus_rss = 0.0

    def _sample_rss() -> None:
        nonlocal peak_llama_rss, peak_argus_rss
        _, l_peak = _get_process_rss_mb(proc.pid)
        _, a_peak = _get_process_rss_mb(argus_pid)
        peak_llama_rss = max(peak_llama_rss, l_peak)
        peak_argus_rss = max(peak_argus_rss, a_peak)

    controls_out: list[dict[str, Any]] = []
    clip_summaries: list[dict[str, Any]] = []
    crop_reviews: list[dict[str, Any]] = []
    keyframe_latencies: list[float] = []
    crop_latencies: list[float] = []
    cold_latency_ms: float | None = None

    try:
        # Control (a): Plain uniform gray frame
        gray_img = np.full((240, 320, 3), 128, dtype=np.uint8)
        gray_thumb = _encode_thumb_b64(gray_img)
        for pid, mode, max_tok, max_words in (
            ("keyframe_scene_caption", "keyframe", 60, 45),
            ("entity_crop_brief", "crop", 16, 8),
        ):
            spec = prompts[pid]
            res = client.complete_image(gray_img, prompt_text=spec["text"], max_tokens=max_tok)
            if cold_latency_ms is None:
                cold_latency_ms = res["latency_ms"]
            g = sanitize_and_guard_vlm_output(
                res["raw_text"],
                mode=mode,
                max_words=max_words,
                max_sentences=2,
            )
            controls_out.append({
                "name": f"Control (a): Uniform gray 320x240 ({pid})",
                "prompt_id": pid,
                "raw_text": g["raw_text"],
                "sanitized_text": g["sanitized_text"],
                "reject_reason": g["reject_reason"],
                "latency_ms": res["latency_ms"],
                "thumb_b64": gray_thumb,
            })

        # Control (b): Heavily blurred crop from real Dahua frame
        dahua_path = REAL_CLIPS_DIR / "8MP-4K-Dahua-SnapYT.App.mp4"
        blur_source_path = dahua_path if dahua_path.exists() else splits[0]["path"]
        cap = cv2.VideoCapture(str(blur_source_path))
        ok_f, frame0 = cap.read() if cap.isOpened() else (False, None)
        if cap.isOpened():
            cap.release()
        if ok_f and frame0 is not None:
            fh, fw = frame0.shape[:2]
            raw_crop = frame0[int(fh * 0.2):int(fh * 0.8), int(fw * 0.2):int(fw * 0.7)]
            heavy_blur = cv2.GaussianBlur(raw_crop, (65, 65), 25)
        else:
            heavy_blur = cv2.GaussianBlur(gray_img, (65, 65), 25)
        blur_res = client.complete_image(heavy_blur, prompt_text=prompts["entity_crop_brief"]["text"], max_tokens=16)
        blur_g = sanitize_and_guard_vlm_output(blur_res["raw_text"], mode="crop", max_words=8)
        controls_out.append({
            "name": "Control (b): Heavily blurred real crop (sigma=25)",
            "prompt_id": "entity_crop_brief",
            "raw_text": blur_g["raw_text"],
            "sanitized_text": blur_g["sanitized_text"],
            "reject_reason": blur_g["reject_reason"],
            "latency_ms": blur_res["latency_ms"],
            "thumb_b64": _encode_thumb_b64(heavy_blur),
        })
        _sample_rss()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            worker = InferencePipelineWorker(object_store=LocalObjectStore(tmp_path / "obj"), tmp_dir=tmp_path)
            site = SiteConfig(site_id="eval-site", name="Eval Site", timezone="UTC")

            try:
                for idx, item in enumerate(splits, start=1):
                    clip_path: Path = item["path"]
                    feed = FeedConfig(
                        feed_id=f"eval-{idx}",
                        site_id="eval-site",
                        name=clip_path.name,
                        source_type="file",
                        source_uri=str(clip_path),
                        target_fps=10.0,
                    )
                    samples = _sample_budgeted(clip_path, target_fps=10.0, feed_id=feed.feed_id)

                    t0_on = time.perf_counter()
                    res_on = worker.run_video_analysis(
                        run_id=f"eval-on-{idx}",
                        site=site,
                        feed=feed,
                        sampled_frames=samples,
                        ring_buffer=ClipRingBuffer(max_frames=0),
                        vlm_enabled=True,
                        vlm_url=vlm_url,
                    )
                    dt_on = round(time.perf_counter() - t0_on, 3)
                    _sample_rss()

                    vlm_rep = res_on.get("vlm_report", {})
                    dt_added = round(float(vlm_rep.get("total_latency_ms", 0.0)) / 1000.0, 3)
                    dt_off = round(max(0.0, dt_on - dt_added), 3)
                    nodes_by_id = {n.node_id: n for n in res_on.get("nodes", [])}
                    frames_by_idx = {sf.frame_index: sf.image_bgr for sf in samples}

                    for kf in vlm_rep.get("keyframes", []):
                        keyframe_latencies.append(float(kf.get("latency_ms", 0.0)))

                    agreed_clip = 0
                    total_clip_crops = 0
                    for tid, ent in (vlm_rep.get("entities") or {}).items():
                        crop_latencies.append(float(ent.get("latency_ms", 0.0)))
                        node = nodes_by_id.get(tid)
                        nprops = dict(node.properties) if node else {}
                        det_class = str(nprops.get("detector_class") or nprops.get("class") or ent.get("detector_label", ""))
                        det_label = str(ent.get("detector_label") or (node.label if node else tid))
                        v_text = str(ent.get("sanitized_text") or "")
                        agreed, hits = _crop_matches_label(det_label, v_text)
                        total_clip_crops += 1
                        if agreed:
                            agreed_clip += 1

                        # Reconstruct thumbnail crop from best frame (blurred heads if person)
                        thumb_b64 = ""
                        best_fidx = nprops.get("best_frame_index")
                        best_box = nprops.get("best_bbox_norm")
                        if isinstance(best_fidx, int) and best_fidx in frames_by_idx and isinstance(best_box, list) and len(best_box) == 4:
                            img = frames_by_idx[best_fidx]
                            fh, fw = img.shape[:2]
                            x1 = max(0, min(fw - 1, int(best_box[0] * fw)))
                            y1 = max(0, min(fh - 1, int(best_box[1] * fh)))
                            x2 = max(x1 + 1, min(fw, int(best_box[2] * fw)))
                            y2 = max(y1 + 1, min(fh, int(best_box[3] * fh)))
                            crop_img = img[y1:y2, x1:x2]
                            if crop_img.size > 0:
                                thumb_b64 = _encode_thumb_b64(_blur_faces_in_crop(crop_img, det_class))

                        crop_reviews.append({
                            "split": item["split"],
                            "clip": clip_path.name,
                            "track_id": tid,
                            "detector_label": det_label,
                            "detector_class": det_class,
                            "raw_text": ent.get("raw_text", ""),
                            "sanitized_text": v_text,
                            "reject_reason": ent.get("reject_reason", ""),
                            "agreed": agreed,
                            "hits": hits,
                            "latency_ms": ent.get("latency_ms", 0.0),
                            "thumb_b64": thumb_b64,
                        })

                    clip_summaries.append({
                        "clip": clip_path.name,
                        "split": item["split"],
                        "frames": len(samples),
                        "entity_count": len(res_on.get("nodes", [])),
                        "t_off_est_sec": dt_off,
                        "t_on_sec": dt_on,
                        "added_sec": dt_added,
                        "keyframes": vlm_rep.get("keyframes", []),
                        "crops_evaluated": total_clip_crops,
                        "crops_agreed": agreed_clip,
                    })
                    print(
                        f"[{item['split']:8s}] {clip_path.name[:42]:42s} | on={dt_on:5.2f}s (+{dt_added:4.2f}s VLM) | crops={agreed_clip}/{total_clip_crops}",
                        flush=True,
                    )
            finally:
                worker.clip_encoder.shutdown()

        # Aggregate indicative per-split & per-class agreement rates
        split_stats: dict[str, dict[str, Any]] = {}
        for sp in ("tune", "held_out"):
            sub = [r for r in crop_reviews if r["split"] == sp]
            by_cls: dict[str, dict[str, int]] = defaultdict(lambda: {"agreed": 0, "total": 0})
            for r in sub:
                c = r["detector_class"] or "unknown"
                by_cls[c]["total"] += 1
                if r["agreed"]:
                    by_cls[c]["agreed"] += 1
            split_stats[sp] = {
                "indicative_label": "INDICATIVE ONLY (small clip sample, no ground truth)",
                "clips": sum(1 for cs in clip_summaries if cs["split"] == sp),
                "crops_total": len(sub),
                "crops_agreed": sum(1 for r in sub if r["agreed"]),
                "agreement_rate": round(sum(1 for r in sub if r["agreed"]) / len(sub), 3) if sub else 0.0,
                "per_class": {
                    k: {
                        "agreed": v["agreed"],
                        "total": v["total"],
                        "agreement_rate": round(v["agreed"] / v["total"], 3) if v["total"] else 0.0,
                    }
                    for k, v in sorted(by_cls.items())
                },
            }

        warm_kf = keyframe_latencies[1:] if len(keyframe_latencies) > 1 else keyframe_latencies
        report = {
            "generated_at": datetime.now(UTC).isoformat(),
            "model_name": "SmolVLM2-500M-Video-Instruct (GGUF Q8_0)",
            "note": "All agreement figures are INDICATIVE only on a small convenience set without ground truth.",
            "controls": [{k: v for k, v in c.items() if k != "thumb_b64"} for c in controls_out],
            "latency_summary_ms": {
                "cold_first_request_ms": cold_latency_ms,
                "keyframe_mean_ms": round(sum(warm_kf) / len(warm_kf), 1) if warm_kf else 0.0,
                "crop_mean_ms": round(sum(crop_latencies) / len(crop_latencies), 1) if crop_latencies else 0.0,
                "mean_added_sec_per_clip": round(
                    sum(c["added_sec"] for c in clip_summaries) / len(clip_summaries), 3
                ) if clip_summaries else 0.0,
            },
            "peak_memory_mb": {
                "llama_server_peak_rss_mb": peak_llama_rss,
                "argus_worker_peak_rss_mb": peak_argus_rss,
            },
            "split_agreement_indicative": split_stats,
            "disagreement_examples": [
                {k: v for k, v in r.items() if k != "thumb_b64"}
                for r in crop_reviews if not r["agreed"]
            ][:15],
            "clips": clip_summaries,
            "crop_reviews": [{k: v for k, v in r.items() if k != "thumb_b64"} for r in crop_reviews],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

        html_report = {**report, "controls": controls_out, "crop_reviews": crop_reviews}
        _write_review_html(args.html_out, html_report)
        print(f"Saved JSON report to {args.json_out} and review HTML to {args.html_out}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
